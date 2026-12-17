# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine adapter tests for named dynamic edge connections."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from lwd_config_under_test import LwdConfig, LwdConnectionId, LwdTopology
from lwd_dynamic_membership_under_test import lwd_edge_runtime
from test_dynamic_membership import descriptor, local_payload, prepare


class _Executor:
    def __init__(self, build: list[Any], wait: list[Any]) -> None:
        self.build = build
        self.wait = wait
        self.remove = [None, None]
        self.calls: list[tuple[str, Any]] = []

    def collective_rpc(self, method: str, args: tuple[Any, ...]) -> list[Any]:
        self.calls.append((method, args))
        if method == "lwd_build_runtime_connection":
            return self.build
        if method == "lwd_remove_runtime_connection":
            return self.remove
        assert method == "lwd_wait_runtime_connection"
        return self.wait


class _Plane:
    def __init__(self) -> None:
        self.links: list[Any] = []
        self.removed: list[Any] = []

    def add_link(self, *args: Any, **kwargs: Any) -> None:
        self.links.append((args, kwargs))

    def remove_link(self, connection_id: Any, *, done: Any) -> None:
        self.removed.append(connection_id)
        done.set()


class _Scheduler:
    def __init__(self) -> None:
        self.accounts: list[Any] = []
        self.routes: list[Any] = []
        self.finished: list[Any] = []

    def lwd_add_runtime_connection(self, connection_id: Any) -> None:
        self.accounts.append(connection_id)

    def lwd_add_runtime_route(self, connection_id: Any) -> None:
        self.routes.append(connection_id)

    def lwd_begin_connection_release(self, connection_id: Any) -> tuple[str, ...]:
        return ("victim",)

    def lwd_connection_idle(self, connection_id: Any) -> bool:
        return True

    def lwd_finish_connection_release(self, connection_id: Any) -> None:
        self.finished.append(connection_id)


def _engine(build: list[Any] | None = None, wait: list[Any] | None = None) -> Any:
    return SimpleNamespace(
        lwd_config=SimpleNamespace(
            instance=SimpleNamespace(name="edge-a", dp=[SimpleNamespace(dp_idx=0)])
        ),
        _lwd_runtime_connections={},
        _lwd_serviceable_connections=set(),
        _lwd_cloud_params={},
        _lwd_prefix_enabled=True,
        _lwd_control_plane=_Plane(),
        model_executor=_Executor(build or [None, True], wait or [True, None]),
        scheduler=_Scheduler(),
        _lwd_register_probe_cloud=lambda connection: None,
        _lwd_check_cloud_params=lambda connection, params: None,
    )


def _command() -> Any:
    desc = descriptor()
    return lwd_edge_runtime.LwdEdgeCommand(
        "connect", desc, prepare(desc), desc.connection_keys("edge-a")[0]
    )


def test_engine_adapter_requires_exactly_one_endpoint_worker() -> None:
    engine = _engine(build=[None, None])
    runtime = lwd_edge_runtime.LwdEdgeRuntimeAdapter(
        engine, connection_factory=lambda command: SimpleNamespace()
    )

    connection = SimpleNamespace(connection_id=LwdConnectionId("edge-a", "cloud-a", 0))
    with pytest.raises(RuntimeError, match="exactly one Worker"):
        runtime.open_host(connection)

    engine.model_executor.build = [None, True]
    runtime.open_host(connection)


def test_route_waits_for_params_and_matching_prefix_capability() -> None:
    engine = _engine()
    runtime = lwd_edge_runtime.LwdEdgeRuntimeAdapter(
        engine, connection_factory=lambda command: SimpleNamespace()
    )
    command = _command()
    connection = SimpleNamespace(connection_id=LwdConnectionId("edge-a", "cloud-a", 0))
    engine._lwd_runtime_connections[("cloud-a", 0)] = connection

    with pytest.raises(RuntimeError, match="scheduling limits"):
        runtime.open_route(command.key)

    params = SimpleNamespace(
        prefix_caching=False,
        hash_block_size=16,
        prefix_alignment_tokens=0,
        prefix_alignment_required=False,
        prefix_use_eagle=False,
    )
    engine._lwd_cloud_params[connection.connection_id] = params
    with pytest.raises(RuntimeError, match="prefix caching mismatch"):
        runtime.open_route(command.key)

    params.prefix_caching = True
    runtime.open_route(command.key)

    assert engine.scheduler.routes == [connection.connection_id]
    assert engine._lwd_serviceable_connections == {("cloud-a", 0)}


def test_adapter_waits_for_engine_idle_then_removes_host_control_and_probes() -> None:
    engine = _engine()
    runtime = lwd_edge_runtime.LwdEdgeRuntimeAdapter(engine)
    command = _command()
    real_id = LwdConnectionId("edge-a", "cloud-a", 0)
    connection = SimpleNamespace(connection_id=real_id)
    engine._lwd_runtime_connections[("cloud-a", 0)] = connection
    engine._lwd_serviceable_connections.add(("cloud-a", 0))
    engine._lwd_draining_connections = set()
    engine._lwd_clouds = {real_id: object()}
    engine._lwd_coord_clients = {}
    engine._lwd_probe_manager = SimpleNamespace(unregistered=[])
    engine._lwd_probe_manager.unregister_connection = (
        engine._lwd_probe_manager.unregistered.append
    )
    engine._lwd_heartbeat = SimpleNamespace(forgotten=[])
    engine._lwd_heartbeat.forget = engine._lwd_heartbeat.forgotten.append
    engine.aborted = []
    engine._lwd_abort_dynamic_requests = lambda connection_id, request_ids: (
        engine.aborted.append((connection_id, request_ids))
    )
    engine.batch_queue = [object()]
    engine._lwd_connection_batches_empty = lambda connection_id: not engine.batch_queue

    runtime.begin_release(command.key)
    assert engine.aborted == [(real_id, ("victim",))]
    assert not runtime.connection_idle(command.key)
    engine.batch_queue.clear()
    assert runtime.connection_idle(command.key)
    runtime.finish_release(command.key)

    assert engine.model_executor.calls == [
        ("lwd_remove_runtime_connection", (real_id,))
    ]
    assert engine._lwd_control_plane.removed == [real_id]
    assert engine.scheduler.finished == [real_id]
    assert engine._lwd_probe_manager.unregistered == [real_id]
    assert engine._lwd_heartbeat.forgotten == [real_id]
    assert engine._lwd_runtime_connections == {}
    assert engine._lwd_draining_connections == set()


def _engine_methods(
    *names: str,
    base: type | None = None,
    symbols: dict[str, Any] | None = None,
) -> Any:
    path = (
        Path(__file__).resolve().parents[3]
        / "vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    engine_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LwdEdgeEngineCore"
    )
    module = ast.Module(
        body=[
            ast.ClassDef(
                name="LwdEngineUnderTest",
                bases=(
                    [ast.Name(id=base.__name__, ctx=ast.Load())]
                    if base is not None
                    else []
                ),
                keywords=[],
                body=[
                    node
                    for node in engine_class.body
                    if isinstance(node, ast.FunctionDef) and node.name in names
                ],
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    scope: dict[str, Any] = dict(symbols or {})
    if base is not None:
        scope[base.__name__] = base
    exec(compile(module, str(path), "exec"), scope)
    return scope["LwdEngineUnderTest"]()


def _rejection_symbols() -> dict[str, Any]:
    return {
        "FinishReason": SimpleNamespace(ERROR="error"),
        "RequestError": lambda code, message, retryable: SimpleNamespace(
            code=code, message=message, retryable=retryable
        ),
        "lwd_logger": SimpleNamespace(
            error=lambda *args: None, info=lambda *args: None
        ),
    }


def test_entry_gate_returns_retryable_error_with_the_actual_reason() -> None:
    engine = _engine_methods(
        "add_request", "_lwd_send_rejection", symbols=_rejection_symbols()
    )
    reason = "cloud unavailable (silent routes [cloud-a])"
    request = SimpleNamespace(request_id="req", client_index=3, num_prompt_tokens=4)
    engine.scheduler = SimpleNamespace(lwd_edge_request_active=lambda request_id: False)
    engine._lwd_gate_reason = lambda request: reason
    engine.outputs = []
    engine._send_finish_outputs_to_client = lambda *args: engine.outputs.append(args)
    engine._send_error_outputs_to_client = lambda *args: pytest.fail(
        "a generic error hides the admission rejection reason"
    )

    engine.add_request(request)

    assert len(engine.outputs) == 1
    request_ids, client_index, finish_reason, error = engine.outputs[0]
    assert (request_ids, client_index, finish_reason) == (["req"], 3, "error")
    assert (error.code, error.message, error.retryable) == (
        "cloud_unavailable",
        reason,
        True,
    )


class _AbortBase:
    def abort_requests(self, request_ids: list[str]) -> None:
        self.native_aborts.append(request_ids)


def _post_probe_rejection_engine() -> Any:
    engine = _engine_methods(
        "_lwd_admit_and_notify",
        "_lwd_reject_after_enqueue",
        "_lwd_send_rejection",
        "abort_requests",
        base=_AbortBase,
        symbols=_rejection_symbols(),
    )
    engine.aborts = []
    engine.aborts_queue = SimpleNamespace(put_nowait=engine.aborts.append)
    engine.outputs = []
    engine.native_aborts = []
    engine._send_finish_outputs_to_client = lambda *args: engine.outputs.append(args)
    engine._lwd_prefix_control = None
    engine._lwd_probe_manager = SimpleNamespace(abort=lambda request_id: None)
    engine._lwd_probe_chains = {}
    engine._lwd_rejection_reasons = {}
    engine.scheduler = SimpleNamespace(lwd_edge_abort=lambda request_ids: [])
    return engine


def test_post_probe_rejection_keeps_abort_timing_and_reports_reason_once() -> None:
    engine = _post_probe_rejection_engine()
    reason = "cloud unavailable (silent routes [cloud-a])"
    request = SimpleNamespace(request_id="req", client_index=3)
    engine._lwd_gate_reason = lambda request: reason

    engine._lwd_admit_and_notify(request)

    assert engine.aborts == [["req"]]
    assert engine.outputs == []
    assert engine._lwd_rejection_reasons == {"req": (3, reason)}

    engine.abort_requests(["req"])
    engine.abort_requests(["req"])

    assert engine.native_aborts == [["req"], ["req"]]
    assert len(engine.outputs) == 1
    request_ids, client_index, finish_reason, error = engine.outputs[0]
    assert (request_ids, client_index, finish_reason) == (["req"], 3, "error")
    assert (error.code, error.message, error.retryable) == (
        "cloud_unavailable",
        reason,
        True,
    )


def test_unadopted_route_rejection_preserves_the_connection_reason() -> None:
    engine = _post_probe_rejection_engine()
    target = LwdConnectionId("edge-a", "cloud-b", 0)
    engine._lwd_gate_reason = lambda request: None
    engine._lwd_clouds = {}
    cancelled = []
    engine.scheduler = SimpleNamespace(
        lwd_admit_request=lambda request, preferred: target,
        lwd_edge_cancel_admission=cancelled.append,
    )
    request = SimpleNamespace(request_id="req", client_index=3)

    engine._lwd_admit_and_notify(request)

    reason = f"cloud unavailable ({target} not adopted yet)"
    assert cancelled == ["req"]
    assert engine.aborts == [["req"]]
    assert engine._lwd_rejection_reasons == {"req": (3, reason)}


def test_engine_release_aborts_only_owned_requests_and_returns_their_outputs() -> None:
    engine = _engine_methods(
        "_lwd_abort_dynamic_requests", "_lwd_connection_batches_empty"
    )
    target = LwdConnectionId("edge-a", "cloud-a", 0)
    engine.scheduler = SimpleNamespace(
        requests={
            "victim": SimpleNamespace(client_index=2),
            "survivor": SimpleNamespace(client_index=3),
        }
    )
    engine.aborted = []
    engine.abort_requests = engine.aborted.append
    engine.outputs = []
    engine._send_abort_outputs_to_client = lambda request_ids, client_index: (
        engine.outputs.append((request_ids, client_index))
    )
    engine._lwd_abort_dynamic_requests(target, ("victim", "unknown"))

    assert engine.aborted == [["victim", "unknown"]]
    assert engine.outputs == [(["victim"], 2)]
    batch = SimpleNamespace(
        lwd_batch=SimpleNamespace(batch_meta=SimpleNamespace(connection_id=target))
    )
    engine.batch_queue = [(object(), batch, object())]
    assert not engine._lwd_connection_batches_empty(target)
    engine.batch_queue.clear()
    assert engine._lwd_connection_batches_empty(target)


def test_zero_cloud_prefix_reconfiguration_is_a_no_op() -> None:
    engine = _engine_methods("_lwd_configure_prefix_cache")
    engine._lwd_cloud_params = {}
    engine._lwd_prefix_enabled = True
    engine._lwd_prefix_control = SimpleNamespace(configure=lambda params: None)
    engine.scheduler = SimpleNamespace(_lwd_prefix_hash_block_size=0)

    engine._lwd_configure_prefix_cache()

    assert engine.scheduler._lwd_prefix_hash_block_size == 0


def test_draining_connection_drops_late_frames_before_re_adoption() -> None:
    engine = _engine_methods("_lwd_dispatch_message")
    target = LwdConnectionId("edge-a", "cloud-a", 0)
    engine._lwd_connection_of = lambda peer: target
    engine._lwd_draining_connections = {("cloud-a", 0)}
    engine._lwd_heartbeat = SimpleNamespace(
        note_activity=lambda *args, **kwargs: pytest.fail(
            "a draining connection must not become live again"
        )
    )

    assert engine._lwd_dispatch_message(
        SimpleNamespace(instance_id="cloud-a", dp_rank=0), object(), object()
    )


def test_dynamic_connection_polling_keeps_an_idle_engine_awake() -> None:
    engine = _engine_methods("_lwd_poll_dynamic_connections", "has_work")
    engine.polled = []
    engine._lwd_dynamic_connector = SimpleNamespace(
        has_work=True, poll=lambda: engine.polled.append(True)
    )

    engine._lwd_poll_dynamic_connections()

    assert engine.polled == [True]
    assert engine.has_work()


def test_one_draining_dp_rejects_its_whole_cloud_before_heartbeat_timeout() -> None:
    engine = _engine_methods("_lwd_gate_reason")
    target0 = LwdConnectionId("edge-a", "cloud-a", 0)
    target1 = LwdConnectionId("edge-a", "cloud-a", 1)
    engine.scheduler = SimpleNamespace(_lwd_edge_id_of=lambda request: "edge-a")
    engine._lwd_clouds = {target0: object(), target1: object()}
    engine._lwd_runtime_connections = {
        ("cloud-a", 0): object(),
        ("cloud-a", 1): object(),
    }
    engine._lwd_serviceable_connections = {("cloud-a", 1)}
    engine._lwd_heartbeat = SimpleNamespace(silent_routes=lambda: frozenset())

    reason = engine._lwd_gate_reason(SimpleNamespace(request_id="request"))

    assert reason is not None
    assert "cloud unavailable" in reason


@pytest.mark.parametrize(
    ("handshake_timeout_s", "command_timeout_s"),
    [(1800.0, 60.0), (30.0, 30.0)],
)
def test_discovery_command_timeout_is_independent_of_host_handshake(
    monkeypatch: pytest.MonkeyPatch,
    handshake_timeout_s: float,
    command_timeout_s: float,
) -> None:
    raw = local_payload("edge")
    raw["control_plane"] = {"handshake_timeout_s": handshake_timeout_s}
    topology = LwdTopology.from_dict(raw)
    config = LwdConfig.from_topology("node.yaml", "edge", 0, topology)
    engine = SimpleNamespace(lwd_config=config, input_queue=object())
    real_driver = lwd_edge_runtime.LwdEdgeConnectionDriver
    drivers = []

    def capture_driver(*args: Any, **kwargs: Any) -> Any:
        driver = real_driver(*args, **kwargs)
        drivers.append(driver)
        return driver

    monkeypatch.setattr(lwd_edge_runtime, "LwdEdgeConnectionDriver", capture_driver)
    monkeypatch.setattr(
        lwd_edge_runtime.LwdEdgeDiscoveryService, "start", lambda self: None
    )

    _, service = lwd_edge_runtime.lwd_start_edge_discovery(engine)
    service.stop()

    assert len(drivers) == 1
    assert drivers[0]._command_timeout_s == command_timeout_s


def test_wait_host_preserves_single_endpoint_ownership() -> None:
    engine = _engine(wait=[False, None])
    runtime = lwd_edge_runtime.LwdEdgeRuntimeAdapter(engine)
    connection = engine._lwd_runtime_connections[("cloud-a", 0)] = SimpleNamespace(
        connection_id=LwdConnectionId("edge-a", "cloud-a", 0)
    )

    assert runtime.wait_host(connection, 0.0) is False
    assert engine.model_executor.calls[-1] == (
        "lwd_wait_runtime_connection",
        (connection.connection_id, 0.0),
    )
    engine.model_executor.wait = [True, None]
    assert runtime.wait_host(connection, 0.0) is True
    engine.model_executor.wait = [False, False]
    with pytest.raises(RuntimeError, match="exactly one Worker"):
        runtime.wait_host(connection, 0.0)
