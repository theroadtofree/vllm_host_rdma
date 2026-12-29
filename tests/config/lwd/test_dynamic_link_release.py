# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-link control-plane teardown without a device runtime."""

from __future__ import annotations

import importlib.util
import sys
import threading
import types
from collections import deque
from pathlib import Path
from typing import Any

import pytest
import zmq
from lwd_config_under_test.topology import LwdConnectionId

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "vllm/v1/lwd_control/lwd_comm"


class _Logger:
    def __getattr__(self, name: str) -> Any:
        return lambda *args, **kwargs: None


@pytest.fixture
def comm_modules(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any]:
    for name in (
        "vllm",
        "vllm.utils",
        "vllm.config",
        "vllm.config.lwd",
        "vllm.v1",
        "vllm.v1.lwd_control",
        "vllm.v1.lwd_control.lwd_comm",
    ):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    logger = types.ModuleType("vllm.lwd_logger")
    logger.init_lwd_logger = lambda name: _Logger()
    logger.lwd_logger = _Logger()
    monkeypatch.setitem(sys.modules, logger.__name__, logger)
    network = types.ModuleType("vllm.utils.network_utils")
    network.is_valid_ipv6_address = lambda host: ":" in host
    network.make_zmq_path = lambda scheme, host, port: f"{scheme}://{host}:{port}"
    network.split_zmq_path = lambda endpoint: ("tcp", endpoint, 0)
    monkeypatch.setitem(sys.modules, network.__name__, network)
    topology = importlib.import_module("lwd_config_under_test.topology")
    monkeypatch.setitem(sys.modules, "vllm.config.lwd.topology", topology)
    observability = types.ModuleType("vllm.v1.lwd_observability")
    observability.lwd_observability = types.SimpleNamespace(
        enabled=False, heartbeat=lambda **kwargs: None
    )
    monkeypatch.setitem(sys.modules, observability.__name__, observability)
    loaded = []
    for name in (
        "lwd_link_protocol",
        "lwd_handshake",
        "lwd_zmq_path",
        "lwd_transport",
        "lwd_control_plane",
    ):
        module_name = f"vllm.v1.lwd_control.lwd_comm.{name}"
        spec = importlib.util.spec_from_file_location(
            module_name, PACKAGE / f"{name}.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, module_name, module)
        spec.loader.exec_module(module)
        loaded.append(module)
    return loaded[0], loaded[3], loaded[4]


class _Socket:
    def __init__(self, frames: list[list[bytes]] | None = None) -> None:
        self.frames = deque(frames or [])
        self.closed = False
        self.sent: list[tuple[tuple[bytes, ...], int]] = []

    def close(self, linger: int) -> None:
        self.closed = True

    def recv_multipart(self, flags: int) -> list[bytes]:
        if not self.frames:
            raise zmq.Again()
        return self.frames.popleft()

    def send_multipart(self, frames: tuple[bytes, ...], flags: int) -> None:
        self.sent.append((frames, flags))


def test_transport_removes_one_slot_without_renumbering_siblings(
    comm_modules: Any,
) -> None:
    link, transport_module, _ = comm_modules
    transport = transport_module.LwdEdgeTransport((), ())
    first, second, third = (
        _Socket(),
        _Socket(),
        _Socket([[link.LwdFrameKind.PAYLOAD.value, b"sibling"]]),
    )
    transport._links = [first, second, third]

    assert transport.remove_link(1) is second
    assert second.closed
    assert transport.sockets == [first, third]
    assert transport.recv_all()[0].link == 2
    assert not transport.send(link.LwdFrameKind.PAYLOAD, b"removed", b"1")
    assert transport.send(link.LwdFrameKind.PAYLOAD, b"kept", b"2")
    assert third.sent[0][0][1] == b"kept"


def test_plane_log_label_separates_role_and_instance(comm_modules: Any) -> None:
    _, _, plane_module = comm_modules
    spec = plane_module.LwdEdgeControlPlaneSpec(
        instance_id="edge-135.2.0.2-r0",
        dp_rank=0,
        dp_size=1,
        cloud_endpoints=(),
        connection_ids=(),
        cloud_dp_sizes=(),
    )

    plane = plane_module.LwdEdgeControlPlane(spec)

    assert plane._label == "role=edge instance=edge-135.2.0.2-r0 dp0/1"


def test_plane_clears_only_the_removed_connection(comm_modules: Any) -> None:
    link, transport_module, plane_module = comm_modules
    target = LwdConnectionId("edge-a", "cloud-a", 0)
    sibling = LwdConnectionId("edge-a", "cloud-b", 0)
    spec = plane_module.LwdEdgeControlPlaneSpec(
        instance_id="edge-a",
        dp_rank=0,
        dp_size=1,
        cloud_endpoints=("tcp://10.0.0.1:1", "tcp://10.0.0.2:1"),
        connection_ids=(target, sibling),
        cloud_dp_sizes=(1, 1),
    )
    plane = plane_module.LwdEdgeControlPlane(spec)
    peer = link.LwdPeer("cloud-a", 0)
    plane._handshakes[target].cloud = peer
    plane._registered_peers.add(peer)
    plane._held[peer] = deque([b"stale"])
    removed = _Socket()
    transport = transport_module.LwdEdgeTransport((), ())
    transport._links = [removed, _Socket()]
    poller = types.SimpleNamespace(unregister=lambda socket: None)

    done = threading.Event()
    plane.remove_link(target, done=done)
    plane._drain_pending(transport, poller)

    assert done.is_set()
    assert plane._connection_ids == (None, sibling)
    assert plane._inbound_peer(b"0") is None
    assert plane._outbound_identity(peer) is None
    assert peer not in plane._registered_peers
    assert peer not in plane._held
    sibling_peer = link.LwdPeer("cloud-b", 0)
    plane._handshakes[sibling].cloud = sibling_peer
    assert plane._outbound_identity(sibling_peer) == b"1"

    duplicate = threading.Event()
    plane.remove_link(target, done=duplicate)
    plane._drain_pending(transport, poller)
    assert duplicate.is_set()


def test_revoked_dynamic_hello_stops_only_the_rejected_link(
    comm_modules: Any,
) -> None:
    link, _, plane_module = comm_modules
    sibling = LwdConnectionId("edge-a", "cloud-b", 0)
    target = LwdConnectionId("edge-a", "cloud-a", 0)
    spec = plane_module.LwdEdgeControlPlaneSpec(
        instance_id="edge-a",
        dp_rank=0,
        dp_size=1,
        cloud_endpoints=("tcp://10.0.0.2:1", "tcp://10.0.0.1:1"),
        connection_ids=(sibling, target),
        cloud_dp_sizes=(1, 1),
    )
    plane = plane_module.LwdEdgeControlPlane(spec)
    revoked = []
    plane._session_revoked_callbacks = {target: lambda: revoked.append(target)}
    plane._handshakes[sibling].cloud = link.LwdPeer("cloud-b", 0)
    plane._handshakes[target].cloud = link.LwdPeer("cloud-a", 0)
    sent = []
    rejected = types.SimpleNamespace(
        kind=link.LwdFrameKind.LINK,
        link=1,
        identity=None,
        body=link.lwd_encode_link_message(
            link.LwdLinkReject(
                "edge has no DP0-PREPARE session or its session was revoked"
            )
        ),
    )
    transport = types.SimpleNamespace(
        recv_all=lambda: [rejected, rejected],
        send=lambda kind, payload, identity: sent.append(identity) or True,
    )

    plane._drain_inbound(transport)

    assert revoked == [target]
    plane._handshakes[sibling].on_hello_sent(0.0)
    plane._handshakes[target].on_hello_sent(0.0)
    plane._on_tick(transport, 10.0)
    assert sent == [b"0"]


def _release_method(relative: str, class_name: str) -> Any:
    import ast

    path = ROOT / relative
    tree = ast.parse(path.read_text(encoding="utf-8"))
    owner = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    method = next(
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name == "unregister_connection"
    )
    module = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(module)
    scope = {"LwdConnectionId": LwdConnectionId}
    exec(compile(module, str(path), "exec"), scope)
    return scope["unregister_connection"]


def test_probe_and_gateway_forget_only_the_released_cloud() -> None:
    target = LwdConnectionId("edge-a", "cloud-a", 0)
    sibling = LwdConnectionId("edge-a", "cloud-b", 0)
    health_spec = importlib.util.spec_from_file_location(
        "lwd_health_release_test",
        ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_cloud_health.py",
    )
    assert health_spec is not None and health_spec.loader is not None
    health = importlib.util.module_from_spec(health_spec)
    health_spec.loader.exec_module(health)
    tracker = health.LwdCloudHealthTracker(
        (("cloud-a", 0), ("cloud-b", 0)), edge_id="edge-a"
    )
    stale_client = object()
    probe = types.SimpleNamespace(
        _targets={target: "http://cloud-a", sibling: "http://cloud-b"},
        _hash_sizes={("cloud-a", 0): 16, ("cloud-b", 0): 32},
        _clients={("cloud-a", 0, 16): stale_client, ("cloud-b", 0, 32): object()},
        _health=tracker,
    )
    probe_release = _release_method(
        "vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_probe.py",
        "LwdEdgeProbeManager",
    )
    probe_release(probe, target)

    assert set(probe._targets) == {sibling}
    assert probe._hash_sizes == {("cloud-b", 0): 32}
    assert set(probe._clients) == {("cloud-b", 0, 32)}
    assert tracker.targets == (("cloud-b", 0),)

    gateway = types.SimpleNamespace(
        _targets=(target, sibling),
        _hash_sizes={("cloud-a", 0): 16, ("cloud-b", 0): 32},
    )
    gateway_release = _release_method(
        "vllm/v1/lwd_control/control_edge_scheduler/lwd_gateway_activation.py",
        "LwdGatewayActivationManager",
    )
    gateway_release(gateway, target)
    assert gateway._targets == (sibling,)
    assert gateway._hash_sizes == {("cloud-b", 0): 32}


def test_heartbeat_forget_republishes_without_the_old_cloud(
    comm_modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks = types.ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_restart_hooks")
    hooks.notify_cloud_restarted = lambda *args: None
    monkeypatch.setitem(sys.modules, hooks.__name__, hooks)
    name = "vllm.v1.lwd_control.control_edge_scheduler.lwd_heartbeat"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_heartbeat.py"
    )
    assert spec is not None and spec.loader is not None
    heartbeat = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, heartbeat)
    spec.loader.exec_module(heartbeat)
    monkeypatch.setattr(heartbeat.time, "monotonic", lambda: 0.0)
    target = LwdConnectionId("edge-a", "cloud-a", 0)
    sibling = LwdConnectionId("edge-a", "cloud-b", 0)
    monitor = heartbeat.LwdHeartbeatMonitor(10)
    monitor.note_adopted(target)
    monitor.note_adopted(sibling)
    monitor.note_activity(target, heartbeat_boot_id="old-boot")
    verdicts = []
    monitor.subscribe(verdicts.append)
    monkeypatch.setattr(heartbeat.time, "monotonic", lambda: 1000.0)
    monitor.sweep()

    monitor.forget(target)

    assert monitor.silent_routes() == frozenset({sibling})
    assert monitor.silent_clouds() == frozenset({"cloud-b"})
    assert monitor.boot_id(target) is None
    assert monitor.last_activity(target) == 0.0
    assert verdicts[-1].silent_routes == frozenset({sibling})


@pytest.mark.parametrize(
    ("teardown_on_silent", "expected_calls"), [(False, 0), (True, 1)]
)
def test_heartbeat_silence_preserves_configured_teardown_policy(
    comm_modules: Any,
    monkeypatch: pytest.MonkeyPatch,
    teardown_on_silent: bool,
    expected_calls: int,
) -> None:
    hooks = types.ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_restart_hooks")
    calls = []
    hooks.notify_cloud_restarted = lambda *args: calls.append(args)
    monkeypatch.setitem(sys.modules, hooks.__name__, hooks)
    name = "vllm.v1.lwd_control.control_edge_scheduler.lwd_heartbeat"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_heartbeat.py"
    )
    assert spec is not None and spec.loader is not None
    heartbeat = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, heartbeat)
    spec.loader.exec_module(heartbeat)
    monkeypatch.setattr(heartbeat.time, "monotonic", lambda: 0.0)
    target = LwdConnectionId("edge-a", "cloud-a", 0)
    monitor = heartbeat.LwdHeartbeatMonitor(10, teardown_on_silent=teardown_on_silent)
    monitor.note_adopted(target)

    monkeypatch.setattr(heartbeat.time, "monotonic", lambda: 20.0)
    monitor.sweep()

    assert monitor.silent_routes() == frozenset({target})
    assert len(calls) == expected_calls
    monkeypatch.setattr(heartbeat.time, "monotonic", lambda: 21.0)
    monitor.note_activity(target)
    assert not monitor.silent_routes()
