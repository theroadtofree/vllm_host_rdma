# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for configuration-driven membership without a global coordinator."""

from __future__ import annotations

import ast
import importlib.util
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from lwd_config_under_test import LwdConfig, LwdTopology
from lwd_dynamic_membership_under_test import lwd_protocol

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "vllm/v1/lwd_control/lwd_dynamic_membership"
spec = importlib.util.spec_from_file_location(
    "lwd_dynamic_membership_under_test", PACKAGE / "__init__.py"
)
assert spec is not None and spec.loader is not None
membership = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = membership
spec.loader.exec_module(membership)


def local_payload(role: str) -> dict[str, Any]:
    cloud = role == "cloud"
    return {
        "deployment": {
            "scene": "lwd_cluster",
            "dynamic_membership": True,
            "data_plane_comm": "host",
            "data_plane_host": {"deployment": "in_process"},
        },
        "feature_ctrl": {},
        "name": f"{role}-a",
        "dp": [
            {
                "dp_idx": 0,
                "addr": "10.30.0.23" if cloud else "10.10.0.31",
                **(
                    {
                        "coord_port": 18000,
                        "ctrl_port": 18100,
                        "data_port": 18200,
                    }
                    if cloud
                    else {}
                ),
            },
            *(
                [
                    {
                        "dp_idx": 1,
                        "addr": "10.30.0.24",
                        "coord_port": 18000,
                        "ctrl_port": 18100,
                        "data_port": 18200,
                    }
                ]
                if cloud
                else []
            ),
        ],
        "coordination": {
            "enabled": True,
            **({"listen_host": "172.20.0.10"} if cloud else {"placement_only": True}),
        },
        **(
            {}
            if cloud
            else {
                "discovery": {
                    "cloud_cidrs": ["10.30.0.0/30"],
                    "coord_ports": list(range(18000, 18016)),
                    "max_addresses": 256,
                    "connect_concurrency": 2,
                    "missing_retry_max_seconds": 60.0,
                },
                "gateway": {
                    "enabled": True,
                    "url": "http://10.20.0.10:8080/v1/chat/completions",
                },
            }
        ),
    }


def test_dynamic_cloud_loads_without_instance_inventory() -> None:
    topology = LwdTopology.from_dict(local_payload("cloud"))

    assert topology.dynamic_membership
    assert topology.local_instance("cloud").name == "cloud-a"
    assert topology.local_instance("cloud").dp[1].addr == "10.30.0.24"
    assert topology.discovery is None
    assert topology.edges == topology.clouds == ()
    assert topology.connections("cloud", 0) == ()


def test_dynamic_cloud_enables_gateway_without_an_edge_gateway_url() -> None:
    raw = local_payload("cloud") | {"gateway": {"enabled": True}}

    config = LwdConfig.from_topology(
        "node.yaml", "cloud", 0, LwdTopology.from_dict(raw)
    )

    assert config.topology.gateway.enabled
    assert config.topology.gateway.url is None
    assert config.topology.membership_mode == "scan"
    assert not config.topology.on_demand_membership


def test_dynamic_edge_gateway_still_requires_the_global_url() -> None:
    raw = local_payload("edge")
    raw["gateway"] = {"enabled": True}

    with pytest.raises(ValueError, match="requires a URL"):
        LwdConfig.from_topology("node.yaml", "edge", 0, LwdTopology.from_dict(raw))


def test_dynamic_edge_discovers_cloud_instead_of_copying_dp_inventory() -> None:
    topology = LwdTopology.from_dict(local_payload("edge"))
    config = LwdConfig.from_topology("node.yaml", "edge", 0, topology)

    assert config.instance.name == "edge-a"
    assert config.connections == ()
    assert topology.discovery is not None
    assert len(topology.discovery.coord_ports) == 16
    assert topology.discovery.remove_missing_after_s == 60.0


@pytest.mark.parametrize("role", ["edge", "cloud"])
def test_dynamic_edge_share_loads_only_the_local_instance(role: str) -> None:
    raw = local_payload(role)
    raw["deployment"]["scene"] = "edge_share"

    topology = LwdTopology.from_dict(raw)
    config = LwdConfig.from_topology("node.yaml", role, 0, topology)

    assert config.instance.name == f"{role}-a"
    assert config.connections == ()
    assert not config.api.requested
    assert topology.edges == topology.clouds == ()


@pytest.mark.parametrize("field", ["edges", "clouds", "instance_links"])
def test_dynamic_config_rejects_full_inventory_instead_of_overwriting_it(
    field: str,
) -> None:
    raw = local_payload("edge") | {field: []}
    with pytest.raises(ValueError, match=f"dynamic.*{field}"):
        LwdTopology.from_dict(raw)


@pytest.mark.parametrize("field", ["edges_num", "clouds_num"])
def test_dynamic_config_rejects_static_instance_counts(field: str) -> None:
    raw = local_payload("cloud")
    raw["deployment"][field] = 1
    with pytest.raises(ValueError, match="dynamic.*instance counts"):
        LwdTopology.from_dict(raw)


def test_dynamic_edge_has_only_its_local_dp0() -> None:
    raw = local_payload("edge")
    raw["dp"].append({"dp_idx": 1, "addr": "10.10.0.31"})
    with pytest.raises(ValueError, match="edge.*DP0"):
        LwdConfig.from_topology("node.yaml", "edge", 0, LwdTopology.from_dict(raw))


@pytest.mark.parametrize(
    "field,match",
    [
        ("edges", "edges"),
        ("clouds", "clouds"),
        ("instance_links", "instance_links"),
    ],
)
def test_dynamic_config_rejects_inventory_even_when_empty(
    field: str, match: str
) -> None:
    raw = local_payload("cloud") | {field: []}
    with pytest.raises(ValueError, match=match):
        LwdTopology.from_dict(raw)


@pytest.mark.parametrize(
    "role,change,match",
    [
        ("cloud", lambda raw: raw.update(discovery={}), "discovery"),
        ("cloud", lambda raw: raw.update(membership={}), "Unexpected"),
        (
            "cloud",
            lambda raw: raw["deployment"].update(data_plane_comm="device"),
            "host",
        ),
        ("cloud", lambda raw: raw["dp"].clear(), "at least 1"),
        (
            "edge",
            lambda raw: (raw.pop("discovery"), raw.update(gateway={"enabled": False})),
            "non-scan.*gateway",
        ),
        ("edge", lambda raw: raw.update(name="bad name"), "name"),
        ("cloud", lambda raw: raw["deployment"].update(mode=0), "Unexpected"),
    ],
)
def test_dynamic_config_rejects_invalid_role_and_transport(
    role: str, change: Any, match: str
) -> None:
    raw = local_payload(role)
    change(raw)
    with pytest.raises(ValueError, match=match):
        LwdConfig.from_topology("node.yaml", role, 0, LwdTopology.from_dict(raw))


def descriptor(cloud_name: str = "cloud-a") -> Any:
    return membership.LwdCloudDescriptor(
        protocol_version=1,
        cloud_name=cloud_name,
        boot_id="cloud-boot-a",
        config_revision="shared-revision",
        coord_addr="10.30.0.23",
        coord_port=18000,
        capability_digest="capability-a",
        dp=(
            membership.LwdDPEndpoint(0, "10.30.0.23", 18100, 18200, 18000),
            membership.LwdDPEndpoint(1, "10.30.0.24", 18100, 18200, 18001),
        ),
    )


def test_descriptor_revision_and_named_connections_cover_all_dps() -> None:
    first = descriptor()
    second = descriptor()

    assert first.descriptor_revision == second.descriptor_revision
    assert first.descriptor_revision != descriptor("cloud-b").descriptor_revision
    keys = first.connection_keys("edge-a")
    assert keys == (
        membership.LwdConnectionKey("edge-a", "cloud-a", 0),
        membership.LwdConnectionKey("edge-a", "cloud-a", 1),
    )
    assert [endpoint.to_dict()["coord_port"] for endpoint in first.dp] == [18000, 18001]
    with pytest.raises(ValueError, match="contiguous"):
        membership.LwdCloudDescriptor.from_dict(
            first.to_dict() | {"dp": [first.dp[1].to_dict()]}
        )


def test_descriptor_accepts_legacy_dp_endpoints_without_coord_port() -> None:
    raw = descriptor().to_dict()
    for endpoint in raw["dp"]:
        endpoint.pop("coord_port")

    legacy = membership.LwdCloudDescriptor.from_dict(raw)

    assert [endpoint.coord_port for endpoint in legacy.dp] == [None, None]
    assert all("coord_port" not in endpoint.to_dict() for endpoint in legacy.dp)


def test_dp_endpoint_rejects_invalid_coord_port() -> None:
    with pytest.raises(ValueError, match="port must be an integer"):
        membership.LwdDPEndpoint(0, "10.30.0.23", 18100, 18200, 70000)


def scoped_descriptor(dp_idx: int = 1, cloud_name: str = "cloud-a") -> Any:
    selected = lwd_protocol.LwdCloudMembership(
        cloud_dp_size=4,
        coord_port=30100 + dp_idx,
        dp_addr=f"10.30.0.{23 + dp_idx}",
        ctrl_port=30000 + dp_idx,
        data_port=16666 + dp_idx,
        boot_id=f"selected-dp-boot-{dp_idx}",
        config_revision="shared-revision",
        capability_digest="capability-a",
    )
    return selected.to_descriptor(cloud_name, dp_idx)


def test_scoped_membership_constructs_selected_dp_descriptor() -> None:
    selected = lwd_protocol.LwdCloudMembership.from_dict(
        {
            "cloud_dp_size": 4,
            "coord_port": 30108,
            "dp_addr": "10.30.0.23",
            "ctrl_port": 30008,
            "data_port": 16674,
            "boot_id": "selected-dp-boot",
            "config_revision": "shared-revision",
            "capability_digest": "capability-a",
        }
    )

    scoped = selected.to_descriptor("cloud-a", 1)

    assert scoped.cloud_dp_size == 4
    assert scoped.coord_addr == scoped.dp[0].addr == "10.30.0.23"
    assert scoped.dp[0].dp_idx == 1
    assert lwd_protocol.LwdCloudDescriptor.from_dict(scoped.to_dict()) == scoped
    with pytest.raises(ValueError, match="dp_idx"):
        selected.to_descriptor("cloud-a", 4)
    with pytest.raises(ValueError, match="missing or unknown"):
        lwd_protocol.LwdCloudMembership.from_dict(
            selected.to_dict() | {"cloud_name": "cloud-a"}
        )


def test_legacy_descriptor_omits_optional_cloud_dp_size() -> None:
    desc = descriptor()

    assert desc.cloud_dp_size is None
    assert "cloud_dp_size" not in desc.to_dict()
    assert lwd_protocol.LwdCloudDescriptor.from_dict(desc.to_dict()) == desc


def prepare(desc: Any, **changes: Any) -> Any:
    fields = {
        "protocol_version": 1,
        "edge_name": "edge-a",
        "edge_boot_id": "edge-boot-a",
        "cloud_name": desc.cloud_name,
        "cloud_boot_id": desc.boot_id,
        "descriptor_revision": desc.descriptor_revision,
        "dp_indices": [0, 1],
        "session": "session-a",
        "capability_digest": desc.capability_digest,
    }
    return membership.LwdPrepareRequest.from_dict(fields | changes)


def test_cloud_prepare_is_idempotent_and_fences_stale_incarnations() -> None:
    cloud = membership.LwdLocalCloud(descriptor())
    request = prepare(cloud.descriptor)

    with pytest.raises(membership.LwdMembershipError, match="NOT_READY"):
        cloud.prepare(request)
    cloud.set_self_ready()
    first = cloud.prepare(request)
    assert first.status is membership.LwdSessionState.PRECONNECTING
    assert cloud.prepare(request) == first
    assert (
        cloud.report_dp_ready(request, 0).status
        is membership.LwdSessionState.PRECONNECTING
    )
    assert cloud.report_dp_ready(request, 1).status is membership.LwdSessionState.READY

    with pytest.raises(membership.LwdMembershipError, match="session"):
        cloud.prepare(prepare(cloud.descriptor, edge_name="other"))
    with pytest.raises(membership.LwdMembershipError, match="boot"):
        cloud.prepare(prepare(cloud.descriptor, cloud_boot_id="old-cloud"))
    with pytest.raises(membership.LwdMembershipError, match="descriptor"):
        cloud.prepare(prepare(cloud.descriptor, descriptor_revision="old"))
    with pytest.raises(membership.LwdMembershipError, match="DP"):
        cloud.prepare(prepare(cloud.descriptor, dp_indices=[0]))


def test_cloud_rejects_new_sessions_above_the_fixed_capacity() -> None:
    assert membership.LWD_CLOUD_MAX_CONNECTIONS == 64
    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    requests = [
        prepare(
            cloud.descriptor,
            edge_name=f"edge-{index}",
            edge_boot_id=f"edge-boot-{index}",
            session=f"session-{index}",
        )
        for index in range(64)
    ]
    for request in requests:
        cloud.prepare(request)

    pending = prepare(
        cloud.descriptor,
        edge_name="edge-overflow",
        edge_boot_id="edge-boot-overflow",
        session="session-overflow",
    )
    with pytest.raises(membership.LwdMembershipError, match="CAPACITY_EXCEEDED.*64"):
        cloud.prepare(pending)

    assert cloud.prepare(requests[0]).session == requests[0].session
    cloud.release(requests[0])
    with pytest.raises(membership.LwdMembershipError, match="CAPACITY_EXCEEDED"):
        cloud.prepare(pending)
    cloud.report_dp_released(requests[0], 0)
    cloud.report_dp_released(requests[0], 1)
    assert cloud.prepare(pending).status is membership.LwdSessionState.PRECONNECTING


def test_scoped_cloud_accepts_only_its_global_dp() -> None:
    desc = scoped_descriptor(1)
    cloud = membership.LwdLocalCloud(desc)
    cloud.set_self_ready()
    request = prepare(desc, dp_indices=[1])

    assert cloud.prepare(request).status is membership.LwdSessionState.PRECONNECTING
    assert cloud.report_dp_ready(request, 1).status is membership.LwdSessionState.READY
    with pytest.raises(membership.LwdMembershipError, match="DP"):
        cloud.prepare(prepare(desc, dp_indices=[0]))


def test_scoped_edge_membership_tracks_same_cloud_dps_independently() -> None:
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")
    first = scoped_descriptor(0)
    second = scoped_descriptor(1)
    first_view = edge.prepare(first, "session-dp0")
    second_view = edge.prepare(second, "session-dp1")

    edge.mark_dp_ready(first_view, 0)
    edge.mark_dp_ready(second_view, 1)
    assert edge.view("cloud-a", 0) == first_view
    assert edge.view("cloud-a", 1) == second_view
    assert edge.ready("cloud-a", 0)
    assert edge.ready("cloud-a", 1)

    edge.begin_release(first_view)
    edge.complete_release(first_view)
    assert edge.view("cloud-a", 0) is None
    assert edge.view("cloud-a", 1) == second_view
    assert edge.ready("cloud-a", 1)


def test_new_edge_boot_waits_for_old_session_to_drain() -> None:
    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    first = prepare(cloud.descriptor)
    other = prepare(
        cloud.descriptor, edge_name="edge-b", edge_boot_id="edge-boot-b", session="b"
    )
    cloud.prepare(first)
    cloud.prepare(other)
    restarted = prepare(cloud.descriptor, edge_boot_id="edge-boot-new", session="new")

    accepted = cloud.prepare(restarted)
    assert accepted.status is membership.LwdSessionState.DRAINING
    assert accepted.session == first.session
    assert cloud.prepare(other).session == "b"
    cloud.report_dp_released(first, 0)
    cloud.report_dp_released(first, 1)
    assert cloud.prepare(restarted).status is membership.LwdSessionState.PRECONNECTING
    with pytest.raises(membership.LwdMembershipError, match="fenced"):
        cloud.report_dp_ready(first, 0)
    cloud.release(restarted)
    with pytest.raises(membership.LwdMembershipError, match="DRAINING"):
        cloud.report_dp_ready(restarted, 0)


def test_edge_ready_is_independent_per_cloud_and_per_edge() -> None:
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")
    edge.discover(descriptor())
    edge.discover(descriptor("cloud-b"))
    view = edge.prepare(descriptor(), "session-a")
    other = membership.LwdEdgeMembership("edge-b", "edge-boot-b")

    assert not edge.ready("cloud-a", 0)
    assert not other.ready("cloud-a", 0)
    edge.mark_dp_ready(view, 0)
    edge.mark_dp_ready(view, 1)
    assert edge.ready("cloud-a", 0)
    assert edge.ready("cloud-a", 1)
    assert not edge.ready("cloud-b", 0)
    assert not other.ready("cloud-a", 0)
    with pytest.raises(membership.LwdMembershipError, match="READY"):
        edge.require_ready("cloud-b", 0)


def test_discovery_rejects_same_name_boot_conflicts_not_same_ip() -> None:
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")
    edge.discover(descriptor())
    edge.discover(descriptor())

    replacement = descriptor()
    replacement = membership.LwdCloudDescriptor.from_dict(
        replacement.to_dict() | {"boot_id": "cloud-boot-new"}
    )
    with pytest.raises(membership.LwdMembershipError, match="conflict"):
        edge.discover(replacement)
    edge.discover(descriptor("cloud-b"))
    assert edge.discovered_clouds == ("cloud-a", "cloud-b")


def test_named_request_namespace_never_confuses_two_edges() -> None:
    first = membership.LwdConnectionKey("edge-a", "cloud-a", 0)
    second = membership.LwdConnectionKey("edge-b", "cloud-a", 0)

    assert first.request_id("same-id") != second.request_id("same-id")
    assert first.request_parts(first.request_id("same-id")) == ("edge-a", "same-id")
    with pytest.raises(ValueError, match="belongs"):
        second.request_parts(first.request_id("same-id"))


def test_local_dp_selection_uses_global_rank_and_local_span() -> None:
    dps = LwdTopology.from_dict(local_payload("cloud")).local_instance("cloud").dp

    assert membership.lwd_local_dps(dps, 0, 1) == (dps[0],)
    assert membership.lwd_local_dps(dps, 1, 1) == (dps[1],)
    assert membership.lwd_local_dps(dps, 0, 2) == dps
    assert membership.lwd_local_dps(dps, 0, 0) == ()
    with pytest.raises(ValueError, match="outside"):
        membership.lwd_local_dps(dps, 2, 1)


def load_link_modules() -> tuple[Any, Any, Any]:
    package_name = "lwd_comm_under_test"
    package = ModuleType(package_name)
    package.__path__ = [str(ROOT / "vllm/v1/lwd_control/lwd_comm")]
    sys.modules[package_name] = package
    loaded = []
    for module_name in ("lwd_link_protocol", "lwd_handshake", "lwd_id_adapter"):
        module_spec = importlib.util.spec_from_file_location(
            f"{package_name}.{module_name}",
            ROOT / f"vllm/v1/lwd_control/lwd_comm/{module_name}.py",
        )
        assert module_spec is not None and module_spec.loader is not None
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_spec.name] = module
        module_spec.loader.exec_module(module)
        loaded.append(module)
    return loaded[0], loaded[1], loaded[2]


def dynamic_hello(link: Any, **changes: Any) -> Any:
    fields = {
        "link_version": 2,
        "instance_id": "edge-a",
        "dp_rank": 1,
        "edge_dp_rank": 0,
        "dp_size": 2,
        "session_id": "session-a",
        "cloud_name": "cloud-a",
        "edge_boot_id": "edge-boot-a",
        "cloud_boot_id": "cloud-boot-a",
        "descriptor_revision": "descriptor-a",
        "capability_digest": "capability-a",
    }
    return link.LwdLinkHello(**(fields | changes))


def test_dynamic_handshake_uses_names_and_separate_edge_and_cloud_dps() -> None:
    link, handshake_module, _ = load_link_modules()
    hello = dynamic_hello(link)
    cloud = handshake_module.LwdCloudHandshake("cloud-a", 1, 2)
    identity = link.lwd_edge_identity("edge-a", 0, "session-a")

    rejected = cloud.on_hello(identity, hello)
    assert isinstance(rejected.reply, link.LwdLinkReject)
    cloud.allow_dynamic_edge(link.LwdLinkRegistration.from_hello(hello))
    accepted = cloud.on_hello(identity, hello)
    assert isinstance(accepted.reply, link.LwdLinkAccept)
    assert accepted.registered == link.LwdPeer("edge-a", 0)
    assert accepted.reply.instance_id == "cloud-a"
    assert accepted.reply.dp_rank == 1

    edge = handshake_module.LwdEdgeHandshake(hello, 0.1)
    edge.on_reply(accepted.reply)
    assert edge.cloud == link.LwdPeer("cloud-a", 1)
    assert identity != link.lwd_edge_identity(0, 0, "session-a")


def test_dynamic_handshake_fences_boot_and_revoked_sessions() -> None:
    link, handshake_module, _ = load_link_modules()
    hello = dynamic_hello(link)
    cloud = handshake_module.LwdCloudHandshake("cloud-a", 1, 2)
    identity = link.lwd_edge_identity("edge-a", 0, "session-a")
    cloud.allow_dynamic_edge(link.LwdLinkRegistration.from_hello(hello))

    stale = dynamic_hello(link, cloud_boot_id="old-cloud")
    assert isinstance(cloud.on_hello(identity, stale).reply, link.LwdLinkReject)
    assert cloud.peer_of(identity) is None
    assert isinstance(cloud.on_hello(identity, hello).reply, link.LwdLinkAccept)

    cloud.revoke_dynamic_edge("edge-a")
    assert cloud.peer_of(identity) is None
    replay = cloud.on_hello(identity, hello)
    assert isinstance(replay.reply, link.LwdLinkReject)
    assert replay.registered is None


def test_dynamic_request_adapter_uses_the_same_unambiguous_namespace() -> None:
    link, _, adapter = load_link_modules()
    key = membership.LwdConnectionKey("edge-a", "cloud-a", 1)

    wrapped = adapter.wrap_req_id("edge-a", "request-1")
    assert wrapped == key.request_id("request-1")
    assert adapter.parse_edge_id(wrapped) == ("edge-a", "request-1")
    assert adapter.unwrap_req_id(wrapped) == "request-1"
    assert adapter.wrap_req_id(3, "request-1") == "e3-request-1"
    assert adapter.parse_edge_id("request-1") == (0, "request-1")
    assert link.LWD_LINK_PROTOCOL_VERSION == 1


def test_named_edge_rotation_is_deterministic_without_numeric_ids() -> None:
    module_spec = importlib.util.spec_from_file_location(
        "lwd_cloud_health_under_test",
        ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_cloud_health.py",
    )
    assert module_spec is not None and module_spec.loader is not None
    health = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(health)
    targets = (("cloud-a", 0), ("cloud-b", 0), ("cloud-a", 1))

    first = health.lwd_rotate_targets(targets, "edge-a")

    assert first == health.lwd_rotate_targets(targets, "edge-a")
    assert sorted(first) == sorted(set(targets))
    assert health.LwdCloudHealthTracker(targets, edge_id="edge-a").targets == first


class _DiscoveryDriver:
    def __init__(self) -> None:
        self.operations: list[tuple[str, str, str]] = []

    def prepare(self, desc: Any, request: Any) -> None:
        self.operations.append(("prepare", desc.boot_id, request.session))

    def connect(self, key: Any, request: Any) -> None:
        self.operations.append(("connect", request.cloud_boot_id, request.session))

    def on_ready(self, view: Any) -> None:
        self.operations.append(("ready", view.descriptor.boot_id, view.session))

    def check_session(self, view: Any) -> Any:
        return membership.LwdSessionVerdict.LIVE

    def release(self, view: Any) -> None:
        self.operations.append(("release", view.descriptor.boot_id, view.session))


class _StatusDriver(_DiscoveryDriver):
    def __init__(self, verdict: Any) -> None:
        super().__init__()
        self.verdict = verdict
        self.checks: list[tuple[str, str]] = []

    def check_session(self, view: Any) -> Any:
        self.checks.append((view.descriptor.cloud_name, view.session))
        return self.verdict


def test_discovery_drains_old_cloud_boot_before_preparing_its_replacement() -> None:
    old = descriptor()
    new = membership.LwdCloudDescriptor.from_dict(
        old.to_dict() | {"boot_id": "cloud-boot-new"}
    )
    scanned = [old]
    scanner = type("Scanner", (), {"scan_once": lambda self: tuple(scanned)})()
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")
    driver = _DiscoveryDriver()
    discovery = membership.LwdEdgeDiscovery(scanner, edge, driver)

    assert discovery.run_once() == ("cloud-a",)
    old_session = edge.view("cloud-a").session
    scanned[:] = [new]
    assert discovery.run_once() == ()
    assert discovery.run_once() == ("cloud-a",)

    assert [op for op in driver.operations if op[0] == "release"] == [
        ("release", "cloud-boot-a", old_session)
    ]
    assert edge.view("cloud-a").descriptor == new
    assert edge.ready("cloud-a", 0) and edge.ready("cloud-a", 1)
    assert [op[0] for op in driver.operations].count("prepare") == 2
    release_index = driver.operations.index(("release", "cloud-boot-a", old_session))
    assert driver.operations[release_index + 1][0:2] == (
        "prepare",
        "cloud-boot-new",
    )


def test_ready_cloud_session_invalid_releases_and_prepares_new_session() -> None:
    desc = descriptor()
    scanner = _Scanner([[desc], [desc], [desc]])
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")
    driver = _StatusDriver(membership.LwdSessionVerdict.GONE)
    discovery = membership.LwdEdgeDiscovery(scanner, edge, driver)

    assert discovery.run_once() == ("cloud-a",)
    old_session = edge.view("cloud-a").session
    assert driver.checks == []

    assert discovery.run_once() == ()
    assert driver.checks == [("cloud-a", old_session)]
    assert [op[:2] for op in driver.operations if op[0] == "release"] == [
        ("release", desc.boot_id)
    ]
    assert edge.view("cloud-a") is None

    assert discovery.run_once() == ("cloud-a",)
    new_session = edge.view("cloud-a").session
    assert new_session != old_session
    assert [op[0] for op in driver.operations].count("prepare") == 2
    assert driver.checks == [("cloud-a", old_session)]


def test_ready_cloud_session_live_or_unknown_does_not_release() -> None:
    desc = descriptor()
    scanner = _Scanner([[desc], [desc], [desc]])
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")
    driver = _StatusDriver(membership.LwdSessionVerdict.LIVE)
    discovery = membership.LwdEdgeDiscovery(scanner, edge, driver)

    assert discovery.run_once() == ("cloud-a",)
    session = edge.view("cloud-a").session
    assert discovery.run_once() == ("cloud-a",)
    driver.verdict = membership.LwdSessionVerdict.UNKNOWN
    assert discovery.run_once() == ("cloud-a",)

    assert driver.checks == [("cloud-a", session), ("cloud-a", session)]
    assert [op for op in driver.operations if op[0] == "release"] == []


def test_ready_cloud_session_checks_use_bounded_concurrency() -> None:
    first = descriptor()
    second = descriptor("cloud-b")
    scanner = _Scanner([[first, second], [first, second]], connect_concurrency=2)
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")
    driver = _StatusDriver(membership.LwdSessionVerdict.LIVE)
    discovery = membership.LwdEdgeDiscovery(scanner, edge, driver)

    assert discovery.run_once() == ("cloud-a", "cloud-b")
    first_session = edge.view("cloud-a").session
    second_session = edge.view("cloud-b").session
    assert discovery.run_once() == ("cloud-a", "cloud-b")

    assert sorted(driver.checks) == sorted(
        [("cloud-a", first_session), ("cloud-b", second_session)]
    )
    assert [op for op in driver.operations if op[0] == "release"] == []


def test_discovery_submits_every_dp_before_waiting_for_cloud_routes() -> None:
    desc = descriptor()
    scanner = _Scanner([[desc]])
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")

    class GroupedDriver(_DiscoveryDriver):
        def __init__(self) -> None:
            super().__init__()
            self.barrier = threading.Barrier(len(desc.dp))

        def connect(self, key: Any, request: Any) -> None:
            super().connect(key, request)
            self.barrier.wait(timeout=1)

    discovery = membership.LwdEdgeDiscovery(scanner, edge, GroupedDriver())

    assert discovery.run_once() == ("cloud-a",)


@pytest.fixture()
def lwd_log_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    logger = logging.getLogger("lwd")
    monkeypatch.setattr(logger, "level", logging.DEBUG)
    monkeypatch.setattr(logger, "propagate", True)


def test_previous_session_drain_retries_without_backoff_and_logs_reconnect(
    caplog: Any,
    lwd_log_capture: None,
) -> None:
    old = descriptor()
    new = membership.LwdCloudDescriptor.from_dict(
        old.to_dict() | {"boot_id": "cloud-boot-new"}
    )
    scanner = _Scanner([[old], [new], [new], [new]])
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")

    class DrainingDriver(_DiscoveryDriver):
        def __init__(self) -> None:
            super().__init__()
            self.drained = False

        def prepare(self, desc: Any, request: Any) -> None:
            if desc.boot_id == new.boot_id and not self.drained:
                self.drained = True
                raise lwd_protocol.LwdCloudDrainingError("session-a", request.session)
            super().prepare(desc, request)

    driver = DrainingDriver()
    discovery = membership.LwdEdgeDiscovery(scanner, edge, driver)
    with caplog.at_level("INFO"):
        assert discovery.run_once() == ("cloud-a",)
        old_session = edge.view("cloud-a").session
        assert discovery.run_once() == ()
        assert discovery.run_once() == ()
        assert discovery.run_once() == ("cloud-a",)

    new_session = edge.view("cloud-a").session
    assert discovery._preconnect_failures == {}
    assert discovery._next_preconnect_at == {}
    assert "cloud preconnect failed" not in caplog.text
    assert "cloud preconnect waiting" in caplog.text
    assert (
        f"reconnect cloud=cloud-a -old_session={old_session} "
        f"+new_session={new_session}" in caplog.text
    )


def test_cloud_health_rotation_can_remove_one_dp_without_disturbing_siblings() -> None:
    module_spec = importlib.util.spec_from_file_location(
        "lwd_cloud_health_release_under_test",
        ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_cloud_health.py",
    )
    assert module_spec is not None and module_spec.loader is not None
    health = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(health)
    tracker = health.LwdCloudHealthTracker(
        (("cloud-a", 0), ("cloud-b", 0)), edge_id="edge-a"
    )
    tracker.add_target(("cloud-a", 1))

    tracker.remove_target(("cloud-a", 0))

    assert set(tracker.targets) == {("cloud-a", 1), ("cloud-b", 0)}


def test_released_session_status_is_idempotently_down() -> None:
    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    request = prepare(cloud.descriptor)
    cloud.prepare(request)
    cloud.release(request)
    for dp_idx in request.dp_indices:
        cloud.report_dp_released(request, dp_idx)

    assert cloud.status(request).status is membership.LwdSessionState.DOWN
    assert cloud.status(request).session == request.session
    replacement = prepare(cloud.descriptor, edge_boot_id="edge-boot-new", session="new")
    assert cloud.prepare(replacement).status is membership.LwdSessionState.PRECONNECTING
    with pytest.raises(membership.LwdMembershipError, match="fenced"):
        cloud.status(request)


class _Scanner:
    def __init__(self, results: list[Any], *, connect_concurrency: int = 1) -> None:
        self.results = results
        self.connect_concurrency = connect_concurrency

    def scan_once(self) -> Any:
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return tuple(result)


def test_only_a_cloud_missing_for_the_full_grace_period_is_released() -> None:
    old = descriptor()
    sibling = descriptor("cloud-b")
    scanner = _Scanner([[old, sibling], [], [old, sibling], [], []])
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")
    driver = _DiscoveryDriver()
    now = [0.0]
    discovery = membership.LwdEdgeDiscovery(
        scanner,
        edge,
        driver,
        remove_missing_after_s=10.0,
        monotonic=lambda: now[0],
    )

    discovery.run_once()
    now[0] = 4.0
    discovery.run_once()
    assert not [op for op in driver.operations if op[0] == "release"]
    now[0] = 5.0
    discovery.run_once()
    now[0] = 14.0
    discovery.run_once()
    assert not [op for op in driver.operations if op[0] == "release"]
    now[0] = 24.0
    assert discovery.run_once() == ()

    assert [op[:2] for op in driver.operations if op[0] == "release"] == [
        ("release", "cloud-boot-a"),
        ("release", "cloud-boot-a"),
    ]
    assert edge.discovered_clouds == ()


def test_scan_failure_neither_ages_nor_removes_a_cloud() -> None:
    old = descriptor()
    scanner = _Scanner([[old], OSError("temporary scan failure"), []])
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")
    driver = _DiscoveryDriver()
    now = [0.0]
    discovery = membership.LwdEdgeDiscovery(
        scanner,
        edge,
        driver,
        remove_missing_after_s=10.0,
        monotonic=lambda: now[0],
    )
    discovery.run_once()
    now[0] = 100.0

    with pytest.raises(OSError, match="temporary"):
        discovery.run_once()
    assert edge.view("cloud-a") is not None
    discovery.run_once()
    assert not [op for op in driver.operations if op[0] == "release"]


def test_missing_cloud_release_is_retried_after_a_driver_failure(
    caplog: Any,
    lwd_log_capture: None,
) -> None:
    old = descriptor()
    scanner = _Scanner([[old], [], [], []])
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")

    class FlakyDriver(_DiscoveryDriver):
        def __init__(self) -> None:
            super().__init__()
            self.failed = False
            self.attempts = 0

        def release(self, view: Any) -> None:
            self.attempts += 1
            if not self.failed:
                self.failed = True
                raise OSError("cloud unavailable")
            super().release(view)

    driver = FlakyDriver()
    now = [0.0]
    discovery = membership.LwdEdgeDiscovery(
        scanner,
        edge,
        driver,
        remove_missing_after_s=10.0,
        monotonic=lambda: now[0],
    )
    discovery.run_once()
    now[0] = 20.0
    discovery.run_once()
    assert edge.view("cloud-a") is not None

    now[0] = 31.0
    with caplog.at_level("WARNING"):
        discovery.run_once()
    assert "release failed" in caplog.text
    assert "elapsed=" in caplog.text
    assert "attempt=1" in caplog.text
    assert "retry_in=1.0s" in caplog.text

    now[0] = 32.0
    discovery.run_once()

    assert driver.attempts == 2, (
        discovery._release_retry_after,
        discovery._missing_since,
        discovery._releasing,
    )
    assert [op[:2] for op in driver.operations if op[0] == "release"] == [
        ("release", "cloud-boot-a")
    ]
    assert edge.view("cloud-a") is None


def test_dynamic_entry_allows_omitted_instance_id(tmp_path: Path) -> None:
    path = tmp_path / "edge.yaml"
    path.write_text(yaml.safe_dump(local_payload("edge")), encoding="utf-8")

    config = LwdConfig.from_dict({"path": str(path), "role": "edge"})

    assert config.instance.name == "edge-a"
    assert config.instance_id == 0


def test_dynamic_runtime_imports_exported_dp_types() -> None:
    from lwd_config_under_test import LwdConnectionId, LwdDP, LwdDPConnection

    edge = LwdDP(dp_idx=0, addr="10.10.0.31")
    cloud = LwdDP(dp_idx=0, addr="10.30.0.23", ctrl_port=18100, data_port=18200)
    connection = LwdDPConnection(LwdConnectionId("edge-a", "cloud-a", 0), edge, cloud)

    assert connection.cloud is cloud


def test_missing_cloud_release_runs_in_background_and_closes_route_immediately() -> (
    None
):
    old = descriptor()
    scanner = _Scanner([[old], [], [old], [old]])
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")
    started = threading.Event()
    finish = threading.Event()

    class BlockingDriver(_DiscoveryDriver):
        def release(self, view: Any) -> None:
            self.operations.append(("release", view.descriptor.boot_id, view.session))
            started.set()
            assert finish.wait(timeout=1)

    driver = BlockingDriver()
    discovery = membership.LwdEdgeDiscovery(
        scanner,
        edge,
        driver,
        remove_missing_after_s=0,
        release_executor=ThreadPoolExecutor(max_workers=1),
    )
    try:
        assert discovery.run_once() == ("cloud-a",)
        assert discovery.run_once() == ()
        assert started.is_set()
        assert not discovery._cloud_ready("cloud-a")
        discovery.run_once()
        assert [op[0] for op in driver.operations].count("prepare") == 1

        finish.set()
        discovery._releasing["cloud-a"].future.result(timeout=1)
        assert discovery.run_once() == ("cloud-a",)
        assert [op[0] for op in driver.operations].count("release") == 1
    finally:
        finish.set()
        discovery.close()


def test_preconnect_failure_uses_bounded_backoff_and_warning(
    caplog: Any,
    lwd_log_capture: None,
) -> None:
    desc = descriptor()
    scanner = _Scanner([[desc], [desc], [desc]])
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")

    class FlakyDriver(_DiscoveryDriver):
        def __init__(self) -> None:
            super().__init__()
            self.attempts = 0

        def prepare(self, desc: Any, request: Any) -> None:
            self.attempts += 1
            if self.attempts == 1:
                raise OSError("temporary prepare failure")
            super().prepare(desc, request)

    driver = FlakyDriver()
    now = [0.0]
    discovery = membership.LwdEdgeDiscovery(
        scanner,
        edge,
        driver,
        monotonic=lambda: now[0],
        retry_max_s=1.0,
    )

    with caplog.at_level("WARNING"):
        discovery.run_once()
        discovery.run_once()
        now[0] = 2.0
        discovery.run_once()

    assert driver.attempts == 2
    assert "retry_in=1.0s" in caplog.text
    assert "elapsed=" in caplog.text
    assert "attempt=1" in caplog.text


def test_peer_liveness_timeout_is_an_independent_control_plane_setting() -> None:
    raw = local_payload("cloud")
    raw["control_plane"] = {"peer_liveness_timeout_s": 1.5}

    topology = LwdTopology.from_dict(raw)

    assert topology.control_plane.peer_liveness_timeout_s == 1.5
    assert topology.control_plane.handshake_timeout_s == 1800.0


def test_cloud_handshake_reports_only_timed_out_peers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    link, handshake_module, _ = load_link_modules()
    cloud = handshake_module.LwdCloudHandshake("cloud-a", 1, 2)
    hello = dynamic_hello(link)
    monkeypatch.setattr(handshake_module.time, "monotonic", lambda: 0.0)
    cloud.allow_dynamic_edge(link.LwdLinkRegistration.from_hello(hello))
    identity = link.lwd_edge_identity("edge-a", 0, "session-a")
    accepted = cloud.on_hello(identity, hello)
    peer = accepted.registered

    assert cloud.stale_peers(10.0, now=cloud._sessions_by_peer[peer].last_seen) == ()
    last_seen = cloud._sessions_by_peer[peer].last_seen
    assert cloud.stale_peers(10.0, now=last_seen + 20.0) == (peer,)


@pytest.mark.parametrize("disconnect", ["revoke", "drop"])
def test_disconnected_dynamic_peer_remains_pending_reclaim(
    disconnect: str,
) -> None:
    link, handshake_module, _ = load_link_modules()
    cloud = handshake_module.LwdCloudHandshake("cloud-a", 1, 2)
    hello = dynamic_hello(link)
    cloud.allow_dynamic_edge(link.LwdLinkRegistration.from_hello(hello))
    identity = link.lwd_edge_identity("edge-a", 0, "session-a")
    peer = cloud.on_hello(identity, hello).registered
    last_seen = cloud._sessions_by_peer[peer].last_seen

    if disconnect == "revoke":
        cloud.revoke_dynamic_edge("edge-a")
    else:
        cloud.drop_peer(peer)

    assert cloud.stale_peers(10.0, now=last_seen) == (peer,)

    replacement = dynamic_hello(
        link,
        edge_boot_id="edge-boot-new",
        session_id="session-new",
    )
    cloud.allow_dynamic_edge(link.LwdLinkRegistration.from_hello(replacement))
    cloud.on_hello(link.lwd_edge_identity("edge-a", 0, "session-new"), replacement)
    assert cloud.stale_peers(10.0, now=last_seen) == ()


def test_cloud_revoke_cannot_race_a_validated_hello_back_into_registration() -> None:
    link, handshake_module, _ = load_link_modules()
    source = (ROOT / "vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    plane_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LwdCloudControlPlane"
    )
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                plane_class,
            ],
            type_ignores=[],
        )
    )

    class PlaneBase:
        def __init__(self, spec: Any, endpoint: str) -> None:
            self._label = "cloud-test"
            self._listener = None
            self.registered_peers: set[Any] = set()

        def _register_peer(self, peer: Any) -> None:
            self.registered_peers.add(peer)

        def _unregister_peer(self, peer: Any, reason: str) -> None:
            self.registered_peers.discard(peer)

    scope = {
        "LwdControlPlane": PlaneBase,
        "LwdCloudControlPlaneSpec": Any,
        "LwdCloudHandshake": handshake_module.LwdCloudHandshake,
        "LwdControlTransport": Any,
        "LwdCloudTransport": Any,
        "LwdLinkMessage": Any,
        "LwdLinkHello": link.LwdLinkHello,
        "LwdLinkReject": link.LwdLinkReject,
        "LwdPeer": link.LwdPeer,
        "LwdLinkRegistration": link.LwdLinkRegistration,
        "LwdPeerUnreachableError": ConnectionError,
        "LwdFrameKind": type("FrameKind", (), {"LINK": 1}),
        "lwd_encode_link_message": lambda reply: b"reply",
        "threading": threading,
        "lwd_logger": type(
            "Logger",
            (),
            {
                "info": lambda *args: None,
                "warning": lambda *args: None,
                "error": lambda *args: None,
            },
        )(),
    }
    exec(compile(module, "<cloud-control-plane>", "exec"), scope)
    spec = type(
        "Spec",
        (),
        {
            "instance_id": "cloud-a",
            "dp_rank": 1,
            "dp_size": 2,
            "expected_edge_ids": (),
            "runner_kind": "v1",
            "bind_endpoint": "tcp://127.0.0.1:18000",
        },
    )()
    plane = scope["LwdCloudControlPlane"](spec)
    hello = dynamic_hello(link)
    identity = link.lwd_edge_identity("edge-a", 0, "session-a")
    plane.allow_dynamic_edge(link.LwdLinkRegistration.from_hello(hello))
    validated = threading.Event()
    finish_hello = threading.Event()
    original_on_hello = plane._handshake.on_hello

    def paused_on_hello(*args: Any) -> Any:
        decision = original_on_hello(*args)
        validated.set()
        assert finish_hello.wait(timeout=1)
        return decision

    plane._handshake.on_hello = paused_on_hello
    transport = type("Transport", (), {"send": lambda *args: True})()
    with ThreadPoolExecutor(max_workers=2) as executor:
        hello_result = executor.submit(
            plane._on_link_message, transport, identity, hello
        )
        assert validated.wait(timeout=1)
        revoke_result = executor.submit(plane.revoke_dynamic_edge, "edge-a")
        finish_hello.set()
        hello_result.result(timeout=1)
        revoke_result.result(timeout=1)

    assert plane.registered_peers == set()
    assert plane._handshake.peer_of(identity) is None
