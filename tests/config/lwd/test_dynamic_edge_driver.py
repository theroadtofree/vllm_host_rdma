# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Thread ownership and readiness of real dynamic edge connections."""

from __future__ import annotations

import ast
import threading
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError

import pytest
from lwd_dynamic_membership_under_test import lwd_edge_driver
from lwd_dynamic_membership_under_test.lwd_sessions import (
    LwdEdgeView,
    LwdLocalCloud,
    LwdSessionVerdict,
)
from test_dynamic_membership import descriptor, prepare, scoped_descriptor


class _Runtime:
    def __init__(self, *, build_result: bool = True, wait_result: bool = True) -> None:
        self.build_result = build_result
        self.wait_result = wait_result
        self.wait_timeouts: list[float] = []
        self.idle = True
        self.host_opened: list[Any] = []
        self.control_started: list[Any] = []
        self.routes: list[Any] = []
        self.begun: list[Any] = []
        self.released: list[Any] = []
        self.draining: set[Any] = set()
        self.prefix_configures = 0

    def build_connection(self, command: Any) -> Any:
        endpoint = next(
            endpoint
            for endpoint in command.descriptor.dp
            if endpoint.dp_idx == command.key.dp_idx
        )
        return SimpleNamespace(
            connection_id=command.key,
            edge=SimpleNamespace(dp_idx=0, addr="10.10.0.31"),
            cloud=endpoint,
        )

    def open_host(self, connection: Any) -> None:
        if not self.build_result:
            raise RuntimeError("Host build refused")
        self.host_opened.append(connection)

    def wait_host(self, connection: Any, timeout_s: float) -> bool:
        self.wait_timeouts.append(timeout_s)
        return self.wait_result

    def start_control(self, connection: Any, request: Any, cloud_dp_size: int) -> None:
        self.control_started.append((connection, request, cloud_dp_size))

    def open_route(self, connection_id: Any) -> None:
        self.routes.append(connection_id)

    def configure_prefix(self) -> None:
        self.prefix_configures += 1

    def begin_release(self, connection_id: Any, *, abort_requests: bool = True) -> None:
        self.begun.append((connection_id, abort_requests))
        self.draining.add(connection_id)

    def abort_release(self, connection_id: Any) -> None:
        self.idle = True

    def connection_idle(self, connection_id: Any) -> bool:
        return self.idle

    def finish_release(self, connection_id: Any) -> None:
        self.released.append(connection_id)
        self.draining.discard(connection_id)


def _command(desc: Any, request: Any, dp_idx: int = 0) -> Any:
    key = lwd_edge_driver.LwdConnectionKey("edge-a", "cloud-a", dp_idx)
    return lwd_edge_driver.LwdEdgeCommand("connect", desc, request, key)


def _driver(runtime: Any) -> Any:
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)
    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        connector.handle,
        post_json=lambda *args: {"status": "PRECONNECTING", "session": "session-a"},
        timeout_s=1,
    )
    return connector, driver


def _wait_pending(connector: Any, count: int = 1) -> None:
    event = threading.Event()
    for _ in range(1000):
        if len(connector.pending) >= count:
            return
        event.wait(0.001)
    raise AssertionError("connections were not submitted")


def test_worker_failure_does_not_start_control_or_report_ready() -> None:
    runtime = _Runtime(build_result=False)
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)
    command = _command(descriptor(), prepare(descriptor()))
    with pytest.raises(RuntimeError, match="build refused"):
        connector.handle(command)
    assert runtime.control_started == []
    with pytest.raises(RuntimeError, match="build refused"):
        command.future.result(timeout=0)


def test_params_open_route_and_settle_the_discovery_waiter() -> None:
    runtime = _Runtime()
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)
    desc = descriptor()
    request = prepare(desc)
    commands = [_command(desc, request, dp_idx) for dp_idx in (0, 1)]
    for command in commands:
        connector.handle(command)
    assert all(not command.future.done() for command in commands)
    assert runtime.routes == []
    connector.note_cloud_params(commands[0].key)
    assert all(not command.future.done() for command in commands)
    assert runtime.routes == []
    connector.note_cloud_params(commands[1].key)
    assert all(command.future.result(timeout=0) is None for command in commands)
    assert runtime.routes == [command.key for command in commands]
    assert connector.note_cloud_params(commands[0].key) is False


def test_cloud_params_before_ucx_ready_cannot_open_a_route() -> None:
    runtime = _Runtime(wait_result=False)
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)
    desc = descriptor()
    command = _command(desc, prepare(desc))
    connector.handle(command)
    assert connector.note_cloud_params(command.key) is False
    assert runtime.control_started == []
    assert runtime.routes == []
    assert not command.future.done()


def test_prepare_checks_session_before_submitting_engine_work() -> None:
    submitted: list[Any] = []
    calls = []

    def post_json(*args: Any) -> dict[str, str]:
        calls.append(args)
        return {"status": "PRECONNECTING", "session": "another-session"}

    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        submitted.append, post_json=post_json, timeout_s=1
    )
    desc = descriptor()
    with pytest.raises(ValueError, match="session"):
        driver.prepare(desc, prepare(desc))
    assert len(calls) == 1
    assert submitted == []


def test_driver_waits_for_engine_readiness_off_the_callers_stack() -> None:
    desc = descriptor()
    request = prepare(desc)
    runtime = _Runtime()
    connector, driver = _driver(runtime)
    driver.prepare(desc, request)
    keys = desc.connection_keys("edge-a")
    with ThreadPoolExecutor(max_workers=len(keys)) as executor:
        connected = [executor.submit(driver.connect, key, request) for key in keys]
        _wait_pending(connector, len(keys))
        assert all(not future.done() for future in connected)
        for key in keys:
            connector.note_cloud_params(key)
        assert all(future.result(timeout=1) is None for future in connected)
    assert len(runtime.host_opened) == len(keys)
    assert len(runtime.control_started) == len(keys)


def test_failed_engine_connection_is_retried_not_replayed() -> None:
    desc = descriptor()
    request = prepare(desc)
    runtime = _Runtime(build_result=False)
    connector, driver = _driver(runtime)
    driver.prepare(desc, request)
    keys = desc.connection_keys("edge-a")
    with pytest.raises(RuntimeError, match="build refused"):
        driver.connect(keys[0], request)
    runtime.build_result = True
    with ThreadPoolExecutor(max_workers=len(keys)) as executor:
        connected = [executor.submit(driver.connect, key, request) for key in keys]
        _wait_pending(connector, len(keys))
        for key in keys:
            connector.note_cloud_params(key)
        assert all(future.result(timeout=1) is None for future in connected)
    assert len(runtime.host_opened) == len(keys)
    assert len(runtime.control_started) == len(keys)
    assert runtime.routes == list(keys)


def test_activate_configures_prefix_once_after_all_dps_are_ready() -> None:
    desc = descriptor()
    request = prepare(desc)
    runtime = _Runtime()
    _, driver = _driver(runtime)
    driver.prepare(desc, request)
    view = lwd_edge_driver.LwdEdgeView(desc, request.session)
    driver.on_ready(view)
    driver.on_ready(view)
    assert runtime.prefix_configures == 1


def test_scoped_release_preserves_the_same_clouds_other_dp_session() -> None:
    first = scoped_descriptor(0)
    second = scoped_descriptor(1)
    first_request = prepare(first, dp_indices=[0], session="session-dp0")
    second_request = prepare(second, dp_indices=[1], session="session-dp1")

    def post_json(addr: str, port: int, path: str, payload: Any, timeout: float) -> Any:
        session = payload["session"]
        if path == "/v1/lwd/connections/prepare":
            return {"status": "PRECONNECTING", "session": session}
        if path == "/v1/lwd/connections/release":
            return {"status": "DOWN", "session": session}
        return {
            "status": "READY" if session == second_request.session else "DOWN",
            "session": session,
        }

    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        lambda command: command.future.set_result(None),
        post_json=post_json,
        timeout_s=1,
    )
    driver.prepare(first, first_request)
    driver.prepare(second, second_request)

    driver.release(LwdEdgeView(first, first_request.session))

    verdict = driver.check_session(LwdEdgeView(second, second_request.session))
    assert verdict is LwdSessionVerdict.LIVE


def test_scoped_connection_uses_the_global_cloud_dp_size() -> None:
    desc = scoped_descriptor(1)
    request = prepare(desc, dp_indices=[1])
    runtime = _Runtime()
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)

    connector.handle(_command(desc, request, dp_idx=1))

    connection, started_request, cloud_dp_size = runtime.control_started[0]
    assert started_request == request
    assert connection.cloud.dp_idx == 1
    assert cloud_dp_size == 4


def test_graceful_release_only_aborts_after_its_drain_deadline() -> None:
    desc = scoped_descriptor(1)
    request = prepare(desc, dp_indices=[1])
    key = desc.connection_keys("edge-a")[0]
    runtime = _Runtime()
    runtime.idle = False
    now = [0.0]
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(
        runtime, timeout_s=1, monotonic=lambda: now[0]
    )
    release = lwd_edge_driver.LwdEdgeCommand(
        "release", desc, request, key, drain_timeout_s=5.0
    )

    connector.handle(release)
    assert runtime.begun == [(key, False)]
    assert not release.future.done()
    now[0] = 4.9
    connector.poll()
    assert not release.future.done()
    now[0] = 5.0
    connector.poll()

    assert release.future.result(timeout=0) is None
    assert runtime.released == [key]


def test_first_runtime_route_grows_a_zero_cloud_seat_pool() -> None:
    path = (
        Path(__file__).resolve().parents[3]
        / "vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    scheduler = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LwdEdgeScheduler"
    )
    names = {"lwd_add_runtime_route", "_lwd_resize_seat_pool"}
    methods = [
        node
        for node in scheduler.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    module = ast.Module(
        body=[
            ast.ClassDef(
                name="LwdSchedulerUnderTest",
                bases=[],
                keywords=[],
                body=methods,
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    scope: dict[str, Any] = {}
    exec(compile(module, str(path), "exec"), scope)
    scheduler = scope["LwdSchedulerUnderTest"]()
    scheduler._lwd_connections = ()
    scheduler._lwd_seat_cap = 4
    scheduler.max_num_running_reqs = 0
    key = lwd_edge_driver.LwdConnectionKey("edge-a", "cloud-a", 0)
    scheduler.lwd_add_runtime_route(key)
    assert scheduler._lwd_connections == (key,)
    assert scheduler.max_num_running_reqs == 4


def test_release_fences_pending_params_before_tearing_down_the_connection() -> None:
    runtime = _Runtime()
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)
    desc = descriptor()
    request = prepare(desc)
    command = _command(desc, request)
    connector.handle(command)
    release = lwd_edge_driver.LwdEdgeCommand("release", desc, request, command.key)
    connector.handle(release)
    assert release.future.result(timeout=0) is None
    with pytest.raises(RuntimeError, match="release"):
        command.future.result(timeout=0)
    assert runtime.released == [command.key]
    assert connector.note_cloud_params(command.key) is False
    assert runtime.routes == []


def test_driver_release_cleans_every_dp_before_waiting_for_cloud_down() -> None:
    desc = descriptor()
    request = prepare(desc)
    runtime = _Runtime()
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)
    operations: list[str] = []

    def post_json(addr: str, port: int, path: str, payload: Any, timeout: float) -> Any:
        operations.append(path)
        if path == "/v1/lwd/connections/prepare":
            return {"status": "PRECONNECTING", "session": request.session}
        assert runtime.released == list(desc.connection_keys("edge-a"))
        return {"status": "DOWN", "session": request.session}

    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        connector.handle, post_json=post_json, timeout_s=1
    )
    driver.prepare(desc, request)
    view = lwd_edge_driver.LwdEdgeView(desc, request.session)
    driver.release(view)
    assert runtime.released == list(desc.connection_keys("edge-a"))
    assert operations == [
        "/v1/lwd/connections/prepare",
        "/v1/lwd/connections/release",
        "/v1/lwd/connections/status",
    ]


def test_release_waits_for_engine_quiescence_before_completing() -> None:
    runtime = _Runtime()
    runtime.idle = False
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)
    desc = descriptor()
    request = prepare(desc)
    release = lwd_edge_driver.LwdEdgeCommand(
        "release", desc, request, desc.connection_keys("edge-a")[0]
    )
    connector.handle(release)
    connector.poll()
    assert not release.future.done()
    assert runtime.released == []
    runtime.idle = True
    connector.poll()
    assert release.future.result(timeout=0) is None
    assert runtime.released == [desc.connection_keys("edge-a")[0]]


def test_duplicate_release_waiters_share_the_same_completion() -> None:
    runtime = _Runtime()
    runtime.idle = False
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)
    desc = descriptor()
    request = prepare(desc)
    key = desc.connection_keys("edge-a")[0]
    first = lwd_edge_driver.LwdEdgeCommand("release", desc, request, key)
    second = lwd_edge_driver.LwdEdgeCommand("release", desc, request, key)
    connector.handle(first)
    connector.handle(second)
    assert connector.releasing
    runtime.idle = True
    connector.poll()

    assert not connector.releasing
    assert first.future.result(timeout=0) is None
    assert second.future.result(timeout=0) is None
    assert runtime.released == [key]


def test_failed_local_release_is_retried_before_cloud_down() -> None:
    class RetryRuntime(_Runtime):
        def finish_release(self, connection_id: Any) -> None:
            if not self.released:
                self.released.append(connection_id)
                raise RuntimeError("Host teardown failed")
            self.released.append(connection_id)

    runtime = RetryRuntime()
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)
    desc = descriptor()
    request = prepare(desc)
    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        connector.handle,
        post_json=lambda *args: {
            "status": "PRECONNECTING" if args[2].endswith("prepare") else "DOWN",
            "session": request.session,
        },
        timeout_s=1,
    )
    driver.prepare(desc, request)
    view = lwd_edge_driver.LwdEdgeView(desc, request.session)

    with pytest.raises(RuntimeError, match="Host teardown failed"):
        driver.release(view)
    driver.release(view)

    first = desc.connection_keys("edge-a")[0]
    assert runtime.released == [first, *desc.connection_keys("edge-a")]


def test_scheduler_release_preserves_sibling_routes_and_seats() -> None:
    path = (
        Path(__file__).resolve().parents[3]
        / "vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    scheduler_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LwdEdgeScheduler"
    )
    names = {
        "lwd_add_runtime_route",
        "lwd_begin_connection_release",
        "lwd_connection_idle",
        "lwd_finish_connection_release",
        "update_from_output",
        "_lwd_resize_seat_pool",
    }
    module = ast.Module(
        body=[
            ast.ClassDef(
                name="LwdSchedulerUnderTest",
                bases=[],
                keywords=[],
                body=[
                    node
                    for node in scheduler_class.body
                    if isinstance(node, ast.FunctionDef) and node.name in names
                ],
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    scope: dict[str, Any] = {"deque": __import__("collections").deque}
    exec(compile(module, str(path), "exec"), scope)
    scheduler = scope["LwdSchedulerUnderTest"]()
    scheduler._lwd_connections = ()
    scheduler._lwd_seat_cap = 4
    scheduler.max_num_running_reqs = 0
    scheduler._lwd_release_expired_admission_metadata = lambda: None
    target = lwd_edge_driver.LwdConnectionKey("edge-a", "cloud-a", 0)
    sibling = lwd_edge_driver.LwdConnectionKey("edge-a", "cloud-b", 0)

    class Account:
        def __init__(self) -> None:
            self.pending_batches: dict[int, set[str]] = {}
            self.watermarks: list[int] = []

        def note_send_watermark(self, watermark: int) -> None:
            self.watermarks.append(watermark)

    scheduler._lwd_accounts = {key: Account() for key in (target, sibling)}
    scheduler._lwd_aborted_req_ids = {target: [], sibling: []}
    scheduler._lwd_route = {"victim": target, "survivor": sibling}
    scheduler._lwd_announced_refills = set()
    scheduler.unembed_notify_queue = scope["deque"]()
    scheduler._lwd_pending_refills = scope["deque"]()
    for key in (target, sibling):
        scheduler.lwd_add_runtime_route(key)

    assert scheduler.lwd_begin_connection_release(target) == ("victim",)
    assert scheduler._lwd_connections == (sibling,)
    assert scheduler.max_num_running_reqs == 4
    assert not scheduler.lwd_connection_idle(target)
    scheduler._lwd_route.clear()
    assert scheduler.lwd_connection_idle(target)
    scheduler.lwd_finish_connection_release(target)

    assert set(scheduler._lwd_accounts) == {sibling}
    assert scheduler._lwd_route == {}
    assert scheduler.lwd_connection_idle(target)

    late_output = SimpleNamespace(
        lwd_up_send_watermarks={target: 3, sibling: 4},
    )
    assert (
        scheduler.update_from_output(SimpleNamespace(lwd_batch=None), late_output) == {}
    )
    assert scheduler._lwd_accounts[sibling].watermarks == [4]


def test_named_edge_route_log_uses_string_formatting() -> None:
    path = (
        Path(__file__).resolve().parents[3]
        / "vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    scheduler_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LwdEdgeScheduler"
    )
    method = next(
        node
        for node in scheduler_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "_lwd_route_request"
    )
    helpers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_lwd_first_connection", "_lwd_route_order"}
    ]
    module = ast.Module(
        body=[
            *helpers,
            ast.ClassDef(
                name="LwdSchedulerUnderTest",
                bases=[],
                keywords=[],
                body=[method],
                decorator_list=[],
            ),
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    rendered = []
    health = run_path(str(path.with_name("lwd_cloud_health.py")))
    scope: dict[str, Any] = {
        "bisect_right": bisect_right,
        "lwd_rotate_targets": health["lwd_rotate_targets"],
        "lwd_logger": SimpleNamespace(
            info=lambda fmt, *args: rendered.append(fmt % args)
        ),
    }
    exec(compile(module, str(path), "exec"), scope)
    scheduler = scope["LwdSchedulerUnderTest"]()
    from lwd_config_under_test import LwdConnectionId

    key = LwdConnectionId("edge-a", "cloud-a", 0)
    scheduler._lwd_accounts = {key: SimpleNamespace(connection_id=key)}
    scheduler._lwd_connections = (key,)
    scheduler._lwd_silent_routes = frozenset()
    scheduler._lwd_route = {}
    scheduler._lwd_last_engine = -1
    scheduler._lwd_last_routed = {}

    assert scheduler._lwd_route_request("request-1", "edge-a") is key
    assert rendered[0].startswith("[edge-route] req=request-1 edge=edge-a -> ")


def test_connect_uses_handshake_timeout_without_rebuilding() -> None:
    desc = descriptor()
    request = prepare(desc)
    runtime = _Runtime()
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=100)
    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        connector.handle,
        post_json=lambda *args: {"status": "PRECONNECTING", "session": "session-a"},
        timeout_s=100,
        command_timeout_s=0.01,
    )
    driver.prepare(desc, request)
    keys = desc.connection_keys("edge-a")

    with pytest.raises(TimeoutError):
        driver.connect(keys[0], request)
    with ThreadPoolExecutor(max_workers=len(keys)) as executor:
        connected = [executor.submit(driver.connect, key, request) for key in keys]
        _wait_pending(connector, len(keys))
        for key in keys:
            connector.note_cloud_params(key)
        assert all(future.result(timeout=1) is None for future in connected)

    assert len(runtime.host_opened) == len(keys)
    assert len(runtime.control_started) == len(keys)
    assert runtime.routes == list(keys)


def test_prepare_is_idempotent_for_an_accepted_descriptor_and_session() -> None:
    calls: list[Any] = []
    desc = descriptor()
    request = prepare(desc)

    def post_json(*args: Any) -> dict[str, str]:
        calls.append(args)
        return {"status": "PRECONNECTING", "session": request.session}

    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        lambda command: None, post_json=post_json, timeout_s=1
    )

    driver.prepare(desc, request)
    driver.prepare(desc, request)

    assert len(calls) == 1


def test_remote_release_failure_does_not_keep_local_resources_or_ready_state() -> None:
    desc = descriptor()
    request = prepare(desc)
    runtime = _Runtime()
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=100)

    def post_json(addr: str, port: int, path: str, payload: Any, timeout: float) -> Any:
        if path.endswith("/prepare"):
            return {"status": "PRECONNECTING", "session": request.session}
        raise OSError("cloud is unreachable")

    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        connector.handle,
        post_json=post_json,
        timeout_s=100,
        command_timeout_s=1800,
    )
    driver.prepare(desc, request)

    with pytest.raises(lwd_edge_driver.LwdRemoteReleaseError) as error:
        driver.release(lwd_edge_driver.LwdEdgeView(desc, request.session))

    assert error.value.local_released
    assert runtime.released == list(desc.connection_keys("edge-a"))
    assert driver._requests == {}
    assert driver._commands == {}


def test_engine_release_wait_is_bounded_independently_of_handshake() -> None:
    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        lambda command: None,
        post_json=lambda *args: {},
        timeout_s=0.5,
        command_timeout_s=1800,
    )

    assert 0 < driver._release_timeout_s <= 10


def test_previous_session_draining_is_retryable_without_engine_work() -> None:
    desc = descriptor()
    restarted = prepare(desc, edge_boot_id="edge-boot-new", session="session-new")
    submitted: list[Any] = []
    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        submitted.append,
        post_json=lambda *args: {"status": "DRAINING", "session": "session-a"},
        timeout_s=1,
    )

    with pytest.raises(lwd_edge_driver.LwdCloudDrainingError) as error:
        driver.prepare(desc, restarted)

    assert error.value.previous_session == "session-a"
    assert error.value.requested_session == "session-new"
    assert submitted == []
    assert driver._requests == {}


def test_driver_accepts_repeated_edge_restarts_after_each_old_session_down() -> None:
    desc = descriptor()
    cloud = LwdLocalCloud(desc)
    cloud.set_self_ready()

    def post_json(addr: str, port: int, path: str, payload: Any, timeout: float) -> Any:
        request = lwd_edge_driver.LwdPrepareRequest.from_dict(payload)
        assert path == "/v1/lwd/connections/prepare"
        accepted = cloud.prepare(request)
        return {"status": accepted.status.value, "session": accepted.session}

    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        lambda command: None, post_json=post_json, timeout_s=1
    )
    current = prepare(desc)
    driver.prepare(desc, current)

    for restart in range(2):
        replacement = prepare(
            desc,
            edge_boot_id=f"edge-boot-{restart}",
            session=f"session-{restart}",
        )
        with pytest.raises(lwd_edge_driver.LwdCloudDrainingError):
            driver.prepare(desc, replacement)
        for dp_idx in current.dp_indices:
            cloud.report_dp_released(current, dp_idx)
        driver.prepare(desc, replacement)
        assert driver._requests[desc.cloud_name] == replacement
        current = replacement


def test_release_closes_every_dp_route_before_waiting_for_one_dp() -> None:
    runtime = _Runtime()
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)
    desc = descriptor()
    request = prepare(desc)
    first = desc.connection_keys("edge-a")[0]

    connector.handle(lwd_edge_driver.LwdEdgeCommand("release", desc, request, first))

    assert runtime.begun == [(key, True) for key in desc.connection_keys("edge-a")]
    assert runtime.released == [first]


def test_release_leaves_no_dp_draining_once_every_dp_is_released() -> None:
    """Only a DP's own release clears its draining mark, so a DP drained
    again by a sibling's release command would keep dropping the params of
    the next session of its cloud."""
    runtime = _Runtime()
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)
    desc = descriptor()
    request = prepare(desc)
    for key in desc.connection_keys("edge-a"):
        connector.handle(lwd_edge_driver.LwdEdgeCommand("release", desc, request, key))

    assert runtime.released == list(desc.connection_keys("edge-a"))
    assert runtime.draining == set()


def test_host_not_ready_is_polled_without_blocking_engine_commands() -> None:
    runtime = _Runtime(wait_result=False)
    now = [0.0]
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(
        runtime, timeout_s=1, monotonic=lambda: now[0]
    )
    command = _command(descriptor(), prepare(descriptor()))

    connector.handle(command)
    connector.poll()

    assert runtime.control_started == []
    assert runtime.wait_timeouts == [0.0, 0.0]
    assert connector.has_work
    assert not command.future.done()
    now[0] = 1.1
    with pytest.raises(TimeoutError, match="Host"):
        connector.poll()
    with pytest.raises(TimeoutError, match="Host"):
        command.future.result(timeout=0)
    assert not connector.has_work


def test_params_wait_for_every_dp_before_opening_cloud_routes() -> None:
    runtime = _Runtime()
    connector = lwd_edge_driver.LwdEdgeRuntimeConnector(runtime, timeout_s=1)
    desc = descriptor()
    request = prepare(desc)
    commands = [_command(desc, request, dp_idx) for dp_idx in (0, 1)]
    for command in commands:
        connector.handle(command)

    connector.note_cloud_params(commands[0].key)

    assert runtime.routes == []
    assert all(not command.future.done() for command in commands)
    connector.note_cloud_params(commands[1].key)
    assert runtime.routes == [command.key for command in commands]
    assert all(command.future.result(timeout=0) is None for command in commands)


def _http_error(code: int) -> HTTPError:
    return HTTPError("http://cloud-a.test", code, "status error", None, None)


def _prepared_session_driver(
    *,
    status_name: str | None = None,
    response: Any = None,
    error: Exception | None = None,
) -> tuple[Any, Any, Any]:
    desc = descriptor()
    request = prepare(desc)

    def post_json(addr: str, port: int, path: str, payload: Any, timeout: float) -> Any:
        if path.endswith("/prepare"):
            return {"status": "PRECONNECTING", "session": request.session}
        assert path.endswith("/connections/status")
        if error is not None:
            raise error
        if status_name is not None:
            return {"status": status_name, "session": request.session}
        return response

    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        lambda command: None, post_json=post_json, timeout_s=1
    )
    driver.prepare(desc, request)
    return driver, desc, request


@pytest.mark.parametrize(
    ("status_name", "expected"),
    [
        ("READY", LwdSessionVerdict.LIVE),
        ("DOWN", LwdSessionVerdict.GONE),
        ("DRAINING", LwdSessionVerdict.GONE),
        ("PRECONNECTING", LwdSessionVerdict.UNKNOWN),
        ("UNSUPPORTED", LwdSessionVerdict.UNKNOWN),
    ],
)
def test_session_status_maps_cloud_session_state(
    status_name: str, expected: LwdSessionVerdict
) -> None:
    driver, desc, request = _prepared_session_driver(status_name=status_name)

    assert driver.check_session(LwdEdgeView(desc, request.session)) is expected


def test_session_status_conflict_is_gone() -> None:
    driver, desc, request = _prepared_session_driver(error=_http_error(409))

    assert (
        driver.check_session(LwdEdgeView(desc, request.session))
        is LwdSessionVerdict.GONE
    )


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("status timed out"),
        OSError("cloud unreachable"),
        ValueError("invalid status body"),
        _http_error(500),
    ],
)
def test_session_status_failures_are_unknown(error: Exception) -> None:
    driver, desc, request = _prepared_session_driver(error=error)

    assert (
        driver.check_session(LwdEdgeView(desc, request.session))
        is LwdSessionVerdict.UNKNOWN
    )


def test_session_status_session_mismatch_is_unknown() -> None:
    driver, desc, request = _prepared_session_driver(
        response={"status": "DOWN", "session": "another-session"}
    )

    assert (
        driver.check_session(LwdEdgeView(desc, request.session))
        is LwdSessionVerdict.UNKNOWN
    )


def test_session_status_without_prepared_session_is_unknown() -> None:
    desc = descriptor()
    request = prepare(desc)
    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        lambda command: None,
        post_json=lambda *args: {"status": "READY", "session": request.session},
        timeout_s=1,
    )

    assert (
        driver.check_session(LwdEdgeView(desc, request.session))
        is LwdSessionVerdict.UNKNOWN
    )
