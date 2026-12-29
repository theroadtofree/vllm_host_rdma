# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static edge_share plan membership adapter and cloud-session fencing."""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
from dataclasses import replace
from types import ModuleType

import httpx
import pytest
import yaml

try:
    import vllm.lwd_logger  # noqa: F401
except ImportError:
    vllm_package = ModuleType("vllm")
    vllm_package.__path__ = []  # type: ignore[attr-defined]
    lwd_logger_module = ModuleType("vllm.lwd_logger")
    lwd_logger_module.lwd_logger = logging.getLogger("test.lwd")
    vllm_package.lwd_logger = lwd_logger_module  # type: ignore[attr-defined]
    sys.modules.setdefault("vllm", vllm_package)
    sys.modules.setdefault("vllm.lwd_logger", lwd_logger_module)

from lwd_config_under_test import LwdConfig, LwdConnectionId, LwdTopology
from lwd_dynamic_membership_under_test import (
    create_lwd_dynamic_membership_app,
    lwd_edge_driver,
    lwd_protocol,
    lwd_sessions,
    lwd_static_edge_share_runtime,
    lwd_static_plan,
)
from sample_topologies import edge_share_attach_payload
from test_static_edge_share_plan import _payload


def _cloud_and_descriptor():
    topology = LwdTopology.from_dict(edge_share_attach_payload())
    cloud = topology.instance("cloud", 0)
    endpoint = lwd_static_plan.lwd_static_plan_coord_endpoint(cloud.dp[0])
    descriptor = lwd_protocol.LwdCloudDescriptor(
        protocol_version=1,
        cloud_name=lwd_static_plan.lwd_static_cloud_name(cloud.id),
        boot_id="cloud-boot-0",
        config_revision=topology.digest,
        coord_addr=endpoint[0],
        coord_port=endpoint[1],
        capability_digest="capability-0",
        dp=tuple(
            lwd_protocol.LwdDPEndpoint(
                dp.dp_idx, dp.addr, dp.ctrl_port, dp.data_port, dp.coord_port
            )
            for dp in cloud.dp
        ),
    )
    return cloud, descriptor


def _prepare(descriptor, *, edge_name: str = "edge-0"):
    return lwd_protocol.LwdPrepareRequest(
        protocol_version=1,
        edge_name=edge_name,
        edge_boot_id="edge-boot-0",
        cloud_name=descriptor.cloud_name,
        cloud_boot_id=descriptor.boot_id,
        descriptor_revision=descriptor.descriptor_revision,
        dp_indices=tuple(endpoint.dp_idx for endpoint in descriptor.dp),
        session="session-0",
        capability_digest=descriptor.capability_digest,
    )


def test_coord_endpoint_is_the_cloud_dp_addr_and_coord_port() -> None:
    raw = edge_share_attach_payload()
    topology = LwdTopology.from_dict(raw)
    cloud = topology.instance("cloud", 0)
    assert lwd_static_plan.lwd_static_plan_coord_endpoint(cloud.dp[0]) == (
        "10.1.0.1",
        8100,
    )


def test_plan_scanner_accepts_only_the_expected_cloud_and_dp_list() -> None:
    cloud, descriptor = _cloud_and_descriptor()
    requests: list[str] = []

    def get_json(addr: str, port: int, path: str, timeout: float) -> dict[str, object]:
        assert (addr, port) == (descriptor.coord_addr, descriptor.coord_port)
        requests.append(path)
        if path == "/v1/lwd/discovery":
            return descriptor.discovery_dict()
        return descriptor.to_dict()

    scanner = lwd_static_edge_share_runtime._LwdStaticPlanScanner(
        (descriptor.coord_addr, descriptor.coord_port),
        cloud,
        0.5,
        get_json=get_json,
    )
    assert scanner.scan_once() == (descriptor,)
    assert requests == ["/v1/lwd/discovery", "/v1/lwd/descriptor"]

    mismatched = replace(descriptor, cloud_name="cloud-99")
    mismatched_scanner = lwd_static_edge_share_runtime._LwdStaticPlanScanner(
        (mismatched.coord_addr, mismatched.coord_port),
        cloud,
        0.5,
        get_json=lambda addr, port, path, timeout: (
            mismatched.discovery_dict()
            if path == "/v1/lwd/discovery"
            else mismatched.to_dict()
        ),
    )
    assert mismatched_scanner.scan_once() == ()

    bad_dp = replace(
        descriptor,
        dp=(replace(descriptor.dp[0], ctrl_port=descriptor.dp[0].ctrl_port + 1),),
    )
    bad_dp_scanner = lwd_static_edge_share_runtime._LwdStaticPlanScanner(
        (bad_dp.coord_addr, bad_dp.coord_port),
        cloud,
        0.5,
        get_json=lambda addr, port, path, timeout: (
            bad_dp.discovery_dict() if path == "/v1/lwd/discovery" else bad_dp.to_dict()
        ),
    )
    with pytest.raises(ValueError, match="DP list mismatch"):
        bad_dp_scanner.scan_once()


def test_static_plan_cloud_fences_edge_alias_and_reports_session() -> None:
    _, descriptor = _cloud_and_descriptor()
    cloud = lwd_static_plan.LwdStaticPlanCloud(descriptor, {"edge-0"})
    cloud.set_self_ready()
    request = _prepare(descriptor)

    accepted = cloud.prepare(request)
    assert accepted.status is lwd_sessions.LwdSessionState.PRECONNECTING
    lwd_static_plan.lwd_static_plan_mark_ready(cloud, request)
    assert cloud.status(request).status is lwd_sessions.LwdSessionState.READY

    with pytest.raises(lwd_sessions.LwdMembershipError, match="not linked"):
        cloud.prepare(replace(request, edge_name="edge-9", session="session-9"))

    cloud.release(request)
    lwd_static_plan.lwd_static_plan_mark_released(cloud, request)
    assert cloud.status(request).status is lwd_sessions.LwdSessionState.DOWN


def test_static_plan_cloud_drains_after_one_dp_loses_its_peer() -> None:
    _, descriptor = _cloud_and_descriptor()
    endpoint = descriptor.dp[0]
    two_dp = replace(
        descriptor,
        dp=(endpoint, replace(endpoint, dp_idx=1)),
    )
    cloud = lwd_static_plan.LwdStaticPlanCloud(two_dp, {"edge-0"})
    cloud.set_self_ready()
    request = _prepare(two_dp)
    cloud.prepare(request)
    lwd_static_plan.lwd_static_plan_mark_ready(cloud, request)

    cloud.report_peer_lost("edge-0", 0)
    assert cloud.status(request).status is lwd_sessions.LwdSessionState.DRAINING
    cloud.report_peer_lost("edge-0", 1)
    assert cloud.status(request).status is lwd_sessions.LwdSessionState.DOWN


def test_fresh_static_plan_session_ignores_a_stale_peer_loss() -> None:
    _, descriptor = _cloud_and_descriptor()
    cloud = lwd_static_plan.LwdStaticPlanCloud(
        descriptor,
        {"edge-0"},
        peer_liveness_timeout_s=10.0,
    )
    cloud.set_self_ready()
    request = _prepare(descriptor)
    cloud.prepare(request)
    lwd_static_plan.lwd_static_plan_mark_ready(cloud, request)

    cloud.report_lost_edge_peer(0, 0)
    assert cloud.status(request).status is lwd_sessions.LwdSessionState.READY


def test_static_plan_http_prepare_and_release_callbacks_mark_all_dps() -> None:
    _, descriptor = _cloud_and_descriptor()
    cloud = lwd_static_plan.LwdStaticPlanCloud(descriptor, {"edge-0"})
    cloud.set_self_ready()
    request = _prepare(descriptor)
    prepared = threading.Event()
    released = threading.Event()

    def on_prepare(req) -> None:
        lwd_static_plan.lwd_static_plan_mark_ready(cloud, req)
        prepared.set()

    def on_release(req) -> None:
        lwd_static_plan.lwd_static_plan_mark_released(cloud, req)
        released.set()

    app = create_lwd_dynamic_membership_app(
        cloud, on_prepare=on_prepare, on_release=on_release
    )

    async def exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://cloud.test"
        ) as client:
            response = await client.post(
                "/v1/lwd/connections/prepare", json=request.to_dict()
            )
            assert response.status_code == 202
            assert prepared.wait(timeout=2)
            status = await client.post(
                "/v1/lwd/connections/status", json=request.to_dict()
            )
            assert status.json()["status"] == "READY"

            response = await client.post(
                "/v1/lwd/connections/release", json=request.to_dict()
            )
            assert response.status_code == 202
            assert released.wait(timeout=2)
            status = await client.post(
                "/v1/lwd/connections/status", json=request.to_dict()
            )
            assert status.json()["status"] == "DOWN"

    asyncio.run(exercise())


class _PlanEngine:
    def __init__(
        self,
        lwd_config,
        runtime_connections: dict[tuple[int, int], object] | None = None,
    ) -> None:
        self.lwd_config = lwd_config
        self._lwd_runtime_connections = runtime_connections or {}


def _alias_config_modules(monkeypatch) -> None:
    for name in ("vllm", "vllm.config", "vllm.config.lwd"):
        package = ModuleType(name)
        package.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(
        sys.modules,
        "vllm.config.lwd",
        sys.modules["lwd_config_under_test"],
    )


class _Scheduler:
    def __init__(self) -> None:
        self.connections = []

    def lwd_add_runtime_connection(self, connection_id) -> None:
        self.connections.append(connection_id)


class _AdapterEngine(_PlanEngine):
    def __init__(self, lwd_config) -> None:
        super().__init__(lwd_config)
        self.scheduler = _Scheduler()
        self.registered = []

    def _lwd_register_probe_cloud(self, connection) -> None:
        self.registered.append(connection)


def test_plan_reload_rejects_removal_while_a_numeric_pair_is_alive(
    tmp_path, monkeypatch
) -> None:
    _alias_config_modules(monkeypatch)
    monkeypatch.setitem(
        sys.modules,
        "vllm.config.lwd.topology",
        sys.modules["lwd_config_under_test"],
    )
    path = tmp_path / "plan.yaml"
    old_raw = _payload([(0, 0), (1, 1)])
    new_raw = _payload([(0, 0)])
    path.write_text(yaml.safe_dump(old_raw), encoding="utf-8")
    old = LwdTopology.from_dict(old_raw)
    from lwd_config_under_test import (
        LwdConfig,
        LwdConnectionId,
        LwdDPConnection,
    )

    edge = old.instance("edge", 1)
    cloud = old.instance("cloud", 1)
    connection = LwdDPConnection(LwdConnectionId(1, 1, 0), edge.dp[0], cloud.dp[0])
    config = LwdConfig.from_topology(str(path), "edge", 0, old)
    engine = _PlanEngine(config, {(1, 0): connection})
    runtime = lwd_static_edge_share_runtime.LwdStaticEdgeSharePlanRuntime(engine)

    path.write_text(yaml.safe_dump(new_raw), encoding="utf-8")
    runtime.handle_plan_reload()
    assert runtime.current_topology.digest == old.digest

    engine._lwd_runtime_connections.clear()
    runtime.handle_plan_reload()
    assert runtime.current_topology.digest == LwdTopology.from_dict(new_raw).digest


def test_edge_adapter_maps_membership_alias_to_numeric_connection(
    monkeypatch,
) -> None:
    _alias_config_modules(monkeypatch)
    topology = LwdTopology.from_dict(edge_share_attach_payload())
    config = LwdConfig.from_topology("plan.yaml", "edge", 0, topology)
    engine = _AdapterEngine(config)
    runtime = lwd_static_edge_share_runtime._LwdStaticPlanEdgeRuntime(engine)
    cloud, descriptor = _cloud_and_descriptor()
    edge = topology.instance("edge", 0)
    assert cloud.id == 0
    request = _prepare(descriptor)
    command = lwd_edge_driver.LwdEdgeCommand(
        "connect",
        descriptor,
        request,
        key=descriptor.connection_keys("edge-0")[0],
    )

    connection = runtime.build_connection(command)

    assert connection.connection_id == LwdConnectionId(0, 0, 0)
    assert connection.edge.dp_idx == edge.dp[0].dp_idx
    assert engine.scheduler.connections == [LwdConnectionId(0, 0, 0)]
    assert engine.registered == [connection]


class _StaticEdgeControlPlane:
    def __init__(self) -> None:
        self.links: list[tuple] = []

    def add_link(self, *args: object) -> None:
        self.links.append(args)


def _alias_static_start_control_imports(monkeypatch) -> None:
    for name in (
        "vllm.v1",
        "vllm.v1.lwd_control",
        "vllm.v1.lwd_control.lwd_comm",
    ):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)

    plane_module = ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_control_plane")
    plane_module.LwdEdgeControlPlane = _StaticEdgeControlPlane
    monkeypatch.setitem(sys.modules, plane_module.__name__, plane_module)

    source_module = ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_source_addr")
    source_module.lwd_ctrl_dp_source = lambda addr: addr
    monkeypatch.setitem(sys.modules, source_module.__name__, source_module)

    path_module = ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_zmq_path")
    path_module.make_lwd_zmq_path = lambda *args, **kwargs: "tcp://fake"
    monkeypatch.setitem(sys.modules, path_module.__name__, path_module)


def test_static_runtime_start_control_passes_cloud_dp_size(monkeypatch) -> None:
    _alias_config_modules(monkeypatch)
    _alias_static_start_control_imports(monkeypatch)
    topology = LwdTopology.from_dict(edge_share_attach_payload())
    config = LwdConfig.from_topology("plan.yaml", "edge", 0, topology)
    engine = _AdapterEngine(config)
    runtime = lwd_static_edge_share_runtime._LwdStaticPlanEdgeRuntime(engine)
    _, descriptor = _cloud_and_descriptor()
    request = _prepare(descriptor)
    command = lwd_edge_driver.LwdEdgeCommand(
        "connect",
        descriptor,
        request,
        key=descriptor.connection_keys("edge-0")[0],
    )
    connection = runtime.build_connection(command)
    plane = _StaticEdgeControlPlane()
    engine._lwd_control_plane = plane

    runtime.start_control(connection, request, 2)

    assert plane.links == [("tcp://fake", connection.connection_id, 2)]
