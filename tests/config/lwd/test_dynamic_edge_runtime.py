# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine adapter tests for named dynamic edge connections."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from lwd_config_under_test import LwdConfig, LwdConnectionId, LwdDP, LwdTopology
from test_dynamic_membership import descriptor, local_payload, membership, prepare


def _load_edge_runtime() -> Any:
    packages = (
        "vllm",
        "vllm.v1",
        "vllm.v1.lwd_control",
        "vllm.v1.lwd_control.lwd_comm",
    )
    source_name = "vllm.v1.lwd_control.lwd_comm.lwd_source_addr"
    previous = {name: sys.modules.get(name) for name in (*packages, source_name)}
    for name in packages:
        package = ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package
    source_addr: Any = ModuleType(source_name)
    source_addr.lwd_ctrl_dp_source = lambda addr: addr
    source_addr.lwd_ctrl_http_source = lambda config: None
    sys.modules[source_name] = source_addr
    try:
        from lwd_dynamic_membership_under_test import lwd_edge_runtime

        return lwd_edge_runtime
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


lwd_edge_runtime = _load_edge_runtime()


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
        _lwd_mixed=None,
        _lwd_connection_epochs={},
        _lwd_range_metadata={},
        _lwd_down_recovery=SimpleNamespace(forget=lambda connection: None),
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


def test_connection_takes_addr_and_coord_port_from_the_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("vllm", "vllm.config"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(
        sys.modules, "vllm.config.lwd", sys.modules["lwd_config_under_test"]
    )
    desc = descriptor()
    command = lwd_edge_runtime.LwdEdgeCommand(
        "connect", desc, prepare(desc), desc.connection_keys("edge-a")[0]
    )
    command.edge = LwdDP(dp_idx=0, addr="10.10.0.31")

    connection = lwd_edge_runtime._lwd_make_connection(command)

    assert connection.cloud.addr == "10.30.0.23"
    assert connection.cloud.ctrl_port == 18100
    assert connection.cloud.data_port == 18200
    assert connection.cloud.coord_port == 18000


def test_connection_uses_each_cloud_dp_coord_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("vllm", "vllm.config"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(
        sys.modules, "vllm.config.lwd", sys.modules["lwd_config_under_test"]
    )
    desc = descriptor()
    command = lwd_edge_runtime.LwdEdgeCommand(
        "connect", desc, prepare(desc), desc.connection_keys("edge-a")[1]
    )
    command.edge = LwdDP(dp_idx=0, addr="10.10.0.31")

    connection = lwd_edge_runtime._lwd_make_connection(command)

    assert connection.cloud.dp_idx == 1
    assert connection.cloud.addr == "10.30.0.24"
    assert connection.cloud.coord_port == 18001


def test_connection_falls_back_to_top_level_coord_port_for_legacy_dp_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("vllm", "vllm.config"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(
        sys.modules, "vllm.config.lwd", sys.modules["lwd_config_under_test"]
    )
    desc = descriptor()
    legacy_dp = tuple(
        membership.LwdDPEndpoint(
            endpoint.dp_idx,
            endpoint.addr,
            endpoint.ctrl_port,
            endpoint.data_port,
        )
        for endpoint in desc.dp
    )
    legacy = membership.LwdCloudDescriptor(
        protocol_version=desc.protocol_version,
        cloud_name=desc.cloud_name,
        boot_id=desc.boot_id,
        config_revision=desc.config_revision,
        coord_addr=desc.coord_addr,
        coord_port=desc.coord_port,
        capability_digest=desc.capability_digest,
        dp=legacy_dp,
    )
    keys = legacy.connection_keys("edge-a")
    first = lwd_edge_runtime.LwdEdgeCommand("connect", legacy, prepare(legacy), keys[0])
    first.edge = LwdDP(dp_idx=0, addr="10.10.0.31")
    second = lwd_edge_runtime.LwdEdgeCommand(
        "connect", legacy, prepare(legacy), keys[1]
    )
    second.edge = LwdDP(dp_idx=0, addr="10.10.0.31")

    assert lwd_edge_runtime._lwd_make_connection(first).cloud.coord_port == 18000
    assert lwd_edge_runtime._lwd_make_connection(second).cloud.coord_port is None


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


def test_start_control_reports_revocation_for_the_owning_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "vllm",
        "vllm.v1",
        "vllm.v1.lwd_control",
        "vllm.v1.lwd_control.lwd_comm",
    ):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    control_plane = ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_control_plane")
    control_plane.LwdEdgeControlPlane = _Plane
    monkeypatch.setitem(sys.modules, control_plane.__name__, control_plane)
    link_protocol = ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_link_protocol")
    link_protocol.LwdLinkRegistration = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, link_protocol.__name__, link_protocol)
    source_addr = ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_source_addr")
    source_addr.lwd_ctrl_dp_source = lambda addr: addr
    monkeypatch.setitem(sys.modules, source_addr.__name__, source_addr)
    engine = _engine()
    runtime = lwd_edge_runtime.LwdEdgeRuntimeAdapter(
        engine, zmq_path=lambda addr, port, source_addr: f"tcp://{addr}:{port}"
    )
    command = _command()
    invalidated = []
    runtime.bind_connection_pool(
        SimpleNamespace(
            invalidate=lambda key, session_id: invalidated.append((key, session_id))
        )
    )
    real_id = LwdConnectionId("edge-a", "cloud-a", 0)
    connection = SimpleNamespace(
        connection_id=real_id,
        cloud=SimpleNamespace(addr="10.30.0.23", ctrl_port=18001),
        edge=SimpleNamespace(addr="10.10.0.31"),
    )

    runtime.start_control(connection, command.request, 1)
    kwargs = engine._lwd_control_plane.links[0][1]
    kwargs["on_session_revoked"]()

    assert invalidated == [(command.key, command.request.session)]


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
        "deque": __import__("collections", fromlist=["deque"]).deque,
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
    native_aborts: list[list[str]]

    def abort_requests(self, request_ids: list[str]) -> None:
        self.native_aborts.append(request_ids)


def _post_probe_rejection_engine() -> Any:
    engine = _engine_methods(
        "_lwd_admit_and_notify",
        "_lwd_drain_probe_completions",
        "_lwd_reject_after_enqueue",
        "_lwd_send_rejection",
        "_lwd_discard_aborted_down_notifications",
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
    engine._lwd_mixed = None
    engine._lwd_mm_budget_reason = lambda request: None
    engine._lwd_probe_manager = SimpleNamespace(abort=lambda request_id: None)
    engine._lwd_probe_chains = {}
    engine._lwd_rejection_reasons = {}
    engine.scheduler = SimpleNamespace(
        lwd_edge_abort=lambda request_ids: [], unembed_notify_queue=(), requests={}
    )
    return engine


def test_post_probe_rejection_keeps_abort_timing_and_reports_reason_once() -> None:
    engine = _post_probe_rejection_engine()
    reason = "cloud unavailable (silent routes [cloud-a])"
    request = SimpleNamespace(request_id="req", client_index=3)
    engine._lwd_gate_reason = lambda request: reason

    engine._lwd_admit_and_notify(request)

    assert engine.aborts == [["req"]]
    assert engine.outputs == []
    assert engine._lwd_rejection_reasons == {"req": (3, reason, "cloud_unavailable")}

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


def test_activation_failure_returns_retryable_error_instead_of_empty_abort() -> None:
    engine = _post_probe_rejection_engine()
    reason = "gateway unavailable: connection refused"
    request = SimpleNamespace(request_id="req", client_index=3)
    completion = SimpleNamespace(
        request=request,
        activated=True,
        activation_error=reason,
        connection_id=None,
    )
    engine._lwd_probe_manager = SimpleNamespace(
        abort=lambda request_id: None, drain=lambda: [completion]
    )
    engine._lwd_abort_internally = lambda request: pytest.fail(
        "an activation failure must not become an empty successful abort"
    )
    engine._lwd_add_request_after_probe = lambda *args: pytest.fail(
        "a failed activation cannot be admitted"
    )

    engine._lwd_drain_probe_completions()

    assert engine.aborts == [["req"]]
    assert engine.outputs == []
    assert engine._lwd_rejection_reasons == {"req": (3, reason, "cloud_unavailable")}

    engine.abort_requests(["req"])
    engine.abort_requests(["req"])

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
    cancelled: list[str] = []
    engine.scheduler = SimpleNamespace(
        lwd_admit_request=lambda request, preferred, candidate_filter=None: target,
        lwd_edge_cancel_admission=cancelled.append,
    )
    request = SimpleNamespace(request_id="req", client_index=3)

    engine._lwd_admit_and_notify(request)

    reason = f"cloud unavailable ({target} not adopted yet)"
    assert cancelled == ["req"]
    assert engine.aborts == [["req"]]
    assert engine._lwd_rejection_reasons == {"req": (3, reason, "cloud_unavailable")}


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


def test_on_demand_silent_route_still_reaches_gateway_activation() -> None:
    engine = _engine_methods("_lwd_gate_reason")
    raw = local_payload("edge")
    raw.pop("discovery")
    raw.pop("dp")
    engine.lwd_config = LwdConfig.from_topology(
        "node.yaml", "edge", 0, LwdTopology.from_dict(raw)
    )
    target = LwdConnectionId("edge-a", "cloud-a", 0)
    engine.scheduler = SimpleNamespace(_lwd_edge_id_of=lambda request: "edge-a")
    engine._lwd_clouds = {target: object()}
    engine._lwd_runtime_connections = {("cloud-a", 0): object()}
    engine._lwd_serviceable_connections = {("cloud-a", 0)}
    engine._lwd_heartbeat = SimpleNamespace(silent_routes=lambda: frozenset({target}))

    assert engine._lwd_gate_reason(SimpleNamespace(request_id="request")) is None


def test_one_draining_dp_rejects_its_whole_cloud_before_heartbeat_timeout() -> None:
    engine = _engine_methods("_lwd_gate_reason")
    engine.lwd_config = LwdConfig.from_topology(
        "node.yaml", "edge", 0, LwdTopology.from_dict(local_payload("edge"))
    )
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
    source_name = "vllm.v1.lwd_control.lwd_comm.lwd_source_addr"
    for name in (
        "vllm",
        "vllm.v1",
        "vllm.v1.lwd_control",
        "vllm.v1.lwd_control.lwd_comm",
    ):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    source_addr = ModuleType(source_name)
    source_addr.lwd_ctrl_http_source = lambda config: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, source_name, source_addr)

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
