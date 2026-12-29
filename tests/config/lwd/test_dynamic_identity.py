# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Named identity and fail-fast tests for dynamic membership."""

from __future__ import annotations

import ast
import copy
import importlib.util
import sys
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from typing import Any

import pybase64 as base64
import pytest
from lwd_config_under_test import LwdConfig, LwdConnectionId, LwdTopology
from lwd_dynamic_membership_under_test import lwd_protocol
from sample_topologies import edge_share_attach_payload
from test_dynamic_membership import load_link_modules, local_payload

ROOT = Path(__file__).resolve().parents[3]


def _load_prefix(*, with_membership: bool = False) -> Any:
    sys.modules.setdefault("pybase64", base64)
    if with_membership:
        from types import ModuleType

        for name in (
            "vllm",
            "vllm.v1",
            "vllm.v1.lwd_control",
            "vllm.v1.lwd_control.lwd_dynamic_membership",
        ):
            package = sys.modules.setdefault(name, ModuleType(name))
            package.__path__ = []
        name = "vllm.v1.lwd_control.lwd_dynamic_membership.lwd_protocol"
        sys.modules[name] = lwd_protocol
    path = ROOT / "vllm/v1/lwd_control/lwd_comm/lwd_prefix.py"
    spec = importlib.util.spec_from_file_location(
        "lwd_prefix_identity_under_test", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_dynamic_scheduler_identity_is_the_local_name_not_synthetic_zero() -> None:
    _, _, adapter = load_link_modules()
    topology = LwdTopology.from_dict(local_payload("edge"))
    config = LwdConfig.from_topology("node.yaml", "edge", 0, topology)

    assert adapter.lwd_instance_identity(config, 0) == "edge-a"


class _SchedulerBase:
    """Native scheduler state needed by the extracted LWD initializer."""

    def __init__(self, config: Any) -> None:
        self.vllm_config = config
        self.scheduler_config = config.scheduler_config
        self.max_num_running_reqs = 1
        self.max_num_scheduled_tokens = 8
        self.kv_cache_manager = config.kv_cache_manager


class _Account:
    def __init__(self, connection_id: LwdConnectionId) -> None:
        self.connection_id = connection_id


def _scheduler_request_identity(config: LwdConfig) -> int | str:
    """Run the real constructor and request-identity method without torch."""
    path = ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LwdEdgeScheduler"
    )
    method_names = {"__init__", "_lwd_edge_id_of", "_lwd_resize_seat_pool"}
    methods = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in method_names
    ]
    helpers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"lwd_edge_scheduler_config", "_lwd_first_connection"}
    ]
    scheduler_cls = ast.ClassDef(
        name="LwdEdgeSchedulerUnderTest",
        bases=[ast.Name(id="_SchedulerBase", ctx=ast.Load())],
        keywords=[],
        body=methods,
        decorator_list=[],
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            *helpers,
            scheduler_cls,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    health_spec = importlib.util.spec_from_file_location(
        "lwd_health_identity_under_test",
        ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_cloud_health.py",
    )
    assert health_spec is not None and health_spec.loader is not None
    health = importlib.util.module_from_spec(health_spec)
    health_spec.loader.exec_module(health)
    _, _, adapter = load_link_modules()
    scope: dict[str, Any] = {
        "_SchedulerBase": _SchedulerBase,
        "LwdCloudDpAccount": _Account,
        "LwdConnectionId": LwdConnectionId,
        "copy": copy,
        "deque": deque,
        "lwd_rotate_targets": health.lwd_rotate_targets,
        "lwd_instance_identity": adapter.lwd_instance_identity,
        "lwd_logger": NS(info=lambda *args: None),
        "lwd_select_model_family": lambda config: object(),
    }
    exec(compile(module, str(path), "exec"), scope)
    engine_config = NS(
        lwd_config=config,
        cache_config=NS(enable_prefix_caching=False),
        scheduler_config=NS(long_prefill_token_threshold=0),
        kv_cache_manager=NS(enable_caching=True),
    )
    scheduler = scope["LwdEdgeSchedulerUnderTest"](engine_config)
    return scheduler._lwd_edge_id_of(NS(client_index=7))


@pytest.mark.parametrize("scene", ["lwd_cluster", "edge_share"])
def test_dynamic_edge_scheduler_uses_its_name_for_every_supported_scene(
    scene: str,
) -> None:
    raw = local_payload("edge")
    raw["deployment"]["scene"] = scene
    config = LwdConfig.from_topology("node.yaml", "edge", 0, LwdTopology.from_dict(raw))

    assert _scheduler_request_identity(config) == "edge-a"


def test_static_edge_share_scheduler_keeps_client_index_routing() -> None:
    topology = LwdTopology.from_dict(edge_share_attach_payload())
    config = LwdConfig.from_topology("node.yaml", "edge", 0, topology)

    assert _scheduler_request_identity(config) == 7


def test_named_cloud_and_edge_survive_prefix_protocol_round_trips() -> None:
    prefix = _load_prefix()
    result = prefix.LwdProbeResult(
        request_id="r",
        instance_id="cloud-a",
        block_size=16,
        hit_blocks=0,
        hit_tokens=0,
        cloud_id="cloud-a",
        engine_index=1,
    )

    message = prefix.LwdProbeResult.from_gateway_control_message(
        result.to_control_message()
    )
    headers = prefix.LwdProbeResult.from_headers(
        result.to_headers(), named_identities=True
    )
    _, _, adapter = load_link_modules()
    assert message == result
    assert headers == result
    assert adapter.parse_lwd_identity_header("edge-a", named=True) == "edge-a"
    assert adapter.parse_lwd_identity_header("7", named=True) == "7"
    assert adapter.parse_lwd_identity_header("7", named=False) == 7
    with pytest.raises(ValueError, match="edge identity"):
        adapter.parse_lwd_identity_header("bad name", named=True)


def _gateway_resolver() -> Any:
    path = ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_gateway_activation.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LwdGatewayActivationManager"
    )
    names = {"_visible_targets", "_resolve_connection"}
    methods = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    module = ast.Module(
        body=[
            ast.ClassDef(
                name="LwdGatewayResolverUnderTest",
                bases=[],
                keywords=[],
                body=methods,
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    scope: dict[str, Any] = {
        "LwdConnectionId": LwdConnectionId,
        "dataclass_replace": replace,
    }
    exec(compile(module, str(path), "exec"), scope)
    resolver = scope["LwdGatewayResolverUnderTest"]()
    resolver._targets = (LwdConnectionId("edge-a", "cloud-a", 1),)
    resolver._vllm_config = type(
        "Config",
        (),
        {
            "lwd_config": type(
                "Lwd", (), {"topology": LwdTopology.from_dict(local_payload("edge"))}
            )()
        },
    )()
    return resolver


def test_gateway_result_resolves_named_cloud_without_legacy_cloud_prefix() -> None:
    resolver = _gateway_resolver()
    prefix = _load_prefix()
    result = prefix.LwdProbeResult(
        request_id="r",
        instance_id="cloud-a",
        block_size=16,
        hit_blocks=0,
        hit_tokens=0,
        cloud_id="cloud-a",
        engine_index=1,
    )

    connection, normalized = resolver._resolve_connection(result, "edge-a")

    assert connection == LwdConnectionId("edge-a", "cloud-a", 1)
    assert normalized == result


def test_gateway_membership_is_sse_only_and_legacy_messages_remain_valid() -> None:
    prefix = _load_prefix(with_membership=True)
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
    result = prefix.LwdProbeResult(
        request_id="r",
        instance_id="cloud-a",
        block_size=16,
        hit_blocks=0,
        hit_tokens=0,
        cloud_id="cloud-a",
        engine_index=1,
        cloud_membership=selected,
    )

    message = result.to_control_message()
    assert message["cloud_membership"] == selected.to_dict()
    assert "cloud_membership" not in result.to_headers()
    assert prefix.LwdProbeResult.from_gateway_control_message(message) == result
    legacy = prefix.LwdProbeResult.from_gateway_control_message(
        message | {"cloud_membership": None}
    )
    assert legacy.cloud_membership is None


def test_dynamic_cloud_requires_coordination_for_discovery() -> None:
    raw = local_payload("cloud")
    raw["coordination"]["enabled"] = False

    with pytest.raises(ValueError, match="cloud.*coordination"):
        LwdConfig.from_topology("node.yaml", "cloud", 0, LwdTopology.from_dict(raw))


def _load_identity() -> Any:
    from types import ModuleType

    for name in ("vllm", "vllm.config", "vllm.config.lwd"):
        package = sys.modules.setdefault(name, ModuleType(name))
        package.__path__ = []
    sys.modules["vllm.config.lwd.topology"] = sys.modules[
        "lwd_config_under_test.topology"
    ]
    sys.modules["vllm.config.lwd.entry"] = sys.modules["lwd_config_under_test.entry"]
    sys.modules["vllm.config.lwd.coordination"] = sys.modules[
        "lwd_config_under_test.coordination"
    ]
    PACKAGE = ROOT / "vllm/v1/lwd_control/lwd_dynamic_membership"
    name = "lwd_dynamic_membership_under_test.lwd_identity"
    spec = importlib.util.spec_from_file_location(name, PACKAGE / "lwd_identity.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _on_demand_config(role: str, *, name: str | None = None) -> LwdConfig:
    raw = local_payload(role)
    raw.pop("discovery", None)
    raw.pop("dp")
    if name is None:
        raw.pop("name")
    else:
        raw["name"] = name
    raw["gateway"] = {"enabled": True}
    if role == "edge":
        raw["gateway"]["url"] = "http://10.20.0.10:8080/v1/chat/completions"
    return LwdConfig.from_topology("node.yaml", role, 0, LwdTopology.from_dict(raw))


@pytest.mark.parametrize("role", ["edge", "cloud"])
def test_non_scan_dynamic_instance_can_omit_name_and_dp(role: str) -> None:
    config = _on_demand_config(role)

    assert config.topology.dynamic_membership
    assert config.topology.membership_mode == "on_demand"
    assert config.topology.on_demand_membership
    assert config.topology.discovery is None
    assert config.topology.name is None
    assert config.topology.dp is None


def test_non_scan_edge_requires_gateway_and_scan_still_requires_dp() -> None:
    raw = local_payload("edge")
    raw.pop("discovery")
    raw["gateway"] = {"enabled": False}
    with pytest.raises(ValueError, match="non-scan.*gateway"):
        LwdConfig.from_topology("node.yaml", "edge", 0, LwdTopology.from_dict(raw))

    raw = local_payload("edge")
    raw.pop("dp")
    with pytest.raises(ValueError, match="scan.*dp"):
        LwdTopology.from_dict(raw)


def test_non_scan_edge_rejects_dp_overrides() -> None:
    raw = local_payload("edge")
    raw.pop("discovery")

    with pytest.raises(ValueError, match="non-scan.*dp"):
        LwdConfig.from_topology("node.yaml", "edge", 0, LwdTopology.from_dict(raw))


def test_automatic_instance_names_and_ports_use_native_physical_ranks() -> None:
    identity = _load_identity()
    metadata = identity.LwdLaunchMetadata(
        cloud_dp_size=2,
        local_dps=(
            identity.LwdLocalDPLaunch(0, "10.30.0.23", (0, 1)),
            identity.LwdLocalDPLaunch(1, "10.30.0.23", (8, 9)),
        ),
    )

    cloud = identity.resolve_lwd_launch_identity(_on_demand_config("cloud"), metadata)
    assert cloud.instance.name == "cloud-10.30.0.23-r0"
    assert cloud.topology.membership_mode == "on_demand"
    assert cloud.topology.on_demand_membership
    resolved_again = LwdConfig.from_topology("node.yaml", "cloud", 0, cloud.topology)
    assert resolved_again.topology.on_demand_membership
    assert cloud.cloud_dp_size == 2
    assert [
        (dp.dp_idx, dp.ctrl_port, dp.coord_port, dp.data_port)
        for dp in cloud.instance.dp
    ] == [
        (0, 30000, 30100, 16666),
        (1, 30008, 30108, 16674),
    ]

    edge_metadata = identity.LwdLaunchMetadata(
        cloud_dp_size=1,
        local_dps=(identity.LwdLocalDPLaunch(0, "10.10.0.31", (4, 5)),),
    )
    edge = identity.resolve_lwd_launch_identity(
        _on_demand_config("edge"), edge_metadata
    )
    assert edge.instance.name == "edge-10.10.0.31-r4"
    assert edge.instance.dp[0].addr == "10.10.0.31"
    assert edge.instance.dp[0].worker_count == 2


def test_engine_core_handshake_keeps_sharded_dp_and_global_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = _load_identity()
    source = ROOT / "vllm/v1/engine/utils.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    helper = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "get_physical_gpu_ids_for_local_dp_rank"
    )
    module = ast.fix_missing_locations(ast.Module(body=[helper], type_ignores=[]))
    scope = {
        "current_platform": NS(device_id_to_physical_device_id=lambda index: index)
    }
    exec(compile(module, str(source), "exec"), scope)

    platform: Any = ModuleType("vllm.platforms")
    platform.current_platform = NS(device_control_env_var="ASCEND_RT_VISIBLE_DEVICES")
    network: Any = ModuleType("vllm.utils.network_utils")
    network.get_ip = lambda: "10.30.0.23"
    engine_utils: Any = ModuleType("vllm.v1.engine.utils")
    engine_utils.get_physical_gpu_ids_for_local_dp_rank = scope[
        "get_physical_gpu_ids_for_local_dp_rank"
    ]
    monkeypatch.setitem(sys.modules, "vllm.platforms", platform)
    monkeypatch.setitem(sys.modules, "vllm.utils.network_utils", network)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.utils", engine_utils)
    config = _on_demand_config("cloud", name="cloud-a").with_launch_options(
        None, (0, 1)
    )
    parallel = NS(
        data_parallel_size=2,
        data_parallel_size_local=2,
        data_parallel_index=1,
        data_parallel_rank_local=1,
        data_parallel_master_ip="10.30.0.20",
        world_size=4,
        local_world_size=4,
        assigned_physical_gpu_ids=[4, 5, 6, 7],
    )

    metadata = identity.lwd_launch_metadata_from_parallel(config, parallel)

    assert [(dp.dp_idx, dp.physical_device_ids) for dp in metadata.local_dps] == [
        (1, (4, 5, 6, 7))
    ]

    resolved = identity.resolve_lwd_launch_identity(config, metadata)
    parallel.data_parallel_size = 1
    parallel.data_parallel_size_local = 1
    handshake_metadata = identity.lwd_launch_metadata_from_parallel(resolved, parallel)

    assert handshake_metadata.cloud_dp_size == 2
    assert [
        (dp.dp_idx, dp.physical_device_ids) for dp in handshake_metadata.local_dps
    ] == [(1, (4, 5, 6, 7))]


def _resolved_on_demand_dp1() -> LwdConfig:
    identity = _load_identity()
    return identity.resolve_lwd_launch_identity(
        _on_demand_config("cloud", name="cloud-a"),
        identity.LwdLaunchMetadata(
            cloud_dp_size=2,
            local_dps=(identity.LwdLocalDPLaunch(1, "10.30.0.24", (8,)),),
        ),
    )


def test_on_demand_local_dp_lookup_uses_global_dp_index() -> None:
    config = _resolved_on_demand_dp1()

    assert config.local_dp(1) == config.instance.dp[0]
    with pytest.raises(ValueError, match="DP 0.*not local"):
        config.local_dp(0)


def test_on_demand_control_plane_uses_global_size_and_local_dp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _resolved_on_demand_dp1()
    for name in (
        "vllm.utils",
        "vllm.v1",
        "vllm.v1.lwd_control",
        "vllm.v1.lwd_control.lwd_comm",
    ):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(
        sys.modules, "vllm.config.lwd", sys.modules["lwd_config_under_test"]
    )
    network = ModuleType("vllm.utils.network_utils")
    network.is_valid_ipv6_address = lambda addr: ":" in addr  # type: ignore[attr-defined]
    network.make_zmq_path = lambda scheme, host, port: f"{scheme}://{host}:{port}"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, network.__name__, network)

    class Plane:
        def __init__(self, spec: Any) -> None:
            self.spec = spec

    class Spec:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    control = ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_control_plane")
    for class_name in (
        "LwdCloudControlPlane",
        "LwdControlPlane",
        "LwdEdgeControlPlane",
    ):
        setattr(control, class_name, Plane)
    for class_name in (
        "LwdCloudControlPlaneSpec",
        "LwdEdgeControlPlaneSpec",
    ):
        setattr(control, class_name, Spec)
    monkeypatch.setitem(sys.modules, control.__name__, control)
    link = ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_link_protocol")
    link.LwdRunnerKind = Any  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, link.__name__, link)
    source = ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_source_addr")
    source.lwd_ctrl_dp_source = lambda addr: addr  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, source.__name__, source)
    zmq_path = ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_zmq_path")
    zmq_path.make_lwd_zmq_path = network.make_zmq_path  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, zmq_path.__name__, zmq_path)
    name = "lwd_control_plane_factory_under_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "vllm/v1/lwd_control/lwd_comm/lwd_control_plane_factory.py"
    )
    assert spec is not None and spec.loader is not None
    factory = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, factory)
    spec.loader.exec_module(factory)

    plane = factory.lwd_create_control_plane(config, 1, 2, generation="boot")

    assert plane.spec.instance_id == "cloud-a"
    assert plane.spec.dp_rank == 1
    assert plane.spec.dp_size == 2
    assert plane.spec.bind_endpoint == "tcp://0.0.0.0:30008"
    assert plane.spec.boot_id == "boot"


def test_non_scan_edge_identity_ignores_coordination_source_ip() -> None:
    identity = _load_identity()
    raw = local_payload("edge")
    raw.pop("name")
    raw.pop("dp")
    raw.pop("discovery")
    raw["coordination"]["source_ip"] = "10.10.0.99"
    config = LwdConfig.from_topology("node.yaml", "edge", 0, LwdTopology.from_dict(raw))
    metadata = identity.LwdLaunchMetadata(
        cloud_dp_size=1,
        local_dps=(identity.LwdLocalDPLaunch(0, "10.10.0.31", (4,)),),
    )

    resolved = identity.resolve_lwd_launch_identity(config, metadata)

    assert resolved.instance.name == "edge-10.10.0.31-r4"
    assert resolved.instance.dp[0].addr == "10.10.0.31"
    assert resolved.coordination.source_ip == "10.10.0.99"


def test_scoped_resolution_preserves_the_cloud_shared_config_revision() -> None:
    identity = _load_identity()
    config = _on_demand_config("cloud")
    first = identity.resolve_lwd_launch_identity(
        config,
        identity.LwdLaunchMetadata(
            cloud_dp_size=2,
            local_dps=(identity.LwdLocalDPLaunch(0, "10.30.0.23", (0,)),),
        ),
    )
    second = identity.resolve_lwd_launch_identity(
        config,
        identity.LwdLaunchMetadata(
            cloud_dp_size=2,
            local_dps=(identity.LwdLocalDPLaunch(1, "10.30.0.24", (8,)),),
            dp0_address="10.30.0.23",
            dp0_first_rank=0,
        ),
    )

    assert first.topology.digest != second.topology.digest
    assert (
        first.shared_config_revision
        == second.shared_config_revision
        == config.shared_config_revision
    )


def test_on_demand_cross_node_cloud_shares_revision_and_scopes_local_dps() -> None:
    identity = _load_identity()
    configs = []
    for dp_idx in (0, 1):
        raw = local_payload("cloud")
        raw.pop("dp")
        raw["name"] = "cloud-a"
        raw["gateway"] = {"enabled": True}
        raw["coordination"]["listen_host"] = f"172.20.0.{20 + dp_idx}"
        config = LwdConfig.from_topology(
            "node.yaml", "cloud", 0, LwdTopology.from_dict(raw)
        )
        configs.append(
            identity.resolve_lwd_launch_identity(
                config.with_launch_options({dp_idx: 30100 + dp_idx}, (dp_idx,)),
                identity.LwdLaunchMetadata(
                    cloud_dp_size=2,
                    local_dps=(
                        identity.LwdLocalDPLaunch(
                            dp_idx,
                            f"10.30.0.{20 + dp_idx}",
                            tuple(range(dp_idx * 4, dp_idx * 4 + 4)),
                        ),
                    ),
                ),
            )
        )

    assert configs[0].shared_config_revision == configs[1].shared_config_revision
    assert [config.instance.name for config in configs] == ["cloud-a", "cloud-a"]
    assert [config.cloud_dp_size for config in configs] == [2, 2]
    assert [
        (dp.dp_idx, dp.addr, dp.ctrl_port, dp.coord_port, dp.data_port)
        for config in configs
        for dp in config.instance.dp
    ] == [
        (0, "10.30.0.20", 30000, 30100, 16666),
        (1, "10.30.0.21", 30004, 30101, 16670),
    ]


def test_ipv6_name_is_canonical_and_explicit_name_is_preserved() -> None:
    identity = _load_identity()
    metadata = identity.LwdLaunchMetadata(
        cloud_dp_size=1,
        local_dps=(identity.LwdLocalDPLaunch(0, "2001:0db8::1", (3,)),),
    )
    generated = identity.resolve_lwd_launch_identity(
        _on_demand_config("cloud"), metadata
    )
    explicit = identity.resolve_lwd_launch_identity(
        _on_demand_config("cloud", name="cloud-explicit"), metadata
    )

    assert generated.instance.name == "cloud-2001_db8__1-r3"
    assert explicit.instance.name == "cloud-explicit"


def test_cli_coord_override_has_precedence_over_derived_ports() -> None:
    identity = _load_identity()
    config = _on_demand_config("cloud")
    metadata = identity.LwdLaunchMetadata(
        cloud_dp_size=2,
        local_dps=(
            identity.LwdLocalDPLaunch(0, "10.30.0.23", (0,)),
            identity.LwdLocalDPLaunch(1, "10.30.0.24", (8,)),
        ),
    )

    resolved = identity.resolve_lwd_launch_identity(
        config, metadata, coord_ports={0: 30150, 1: 30151}
    )
    assert [
        (dp.ctrl_port, dp.coord_port, dp.data_port) for dp in resolved.instance.dp
    ] == [
        (30000, 30150, 16666),
        (30008, 30151, 16674),
    ]


def test_sparse_local_dps_keep_global_indices_and_require_a_shared_name_seed() -> None:
    identity = _load_identity()
    metadata = identity.LwdLaunchMetadata(
        cloud_dp_size=4,
        local_dps=(
            identity.LwdLocalDPLaunch(2, "10.30.0.25", (2,)),
            identity.LwdLocalDPLaunch(3, "10.30.0.25", (3,)),
        ),
        dp0_address="10.30.0.23",
    )

    resolved = identity.resolve_lwd_launch_identity(
        _on_demand_config("cloud", name="cloud-explicit"), metadata
    )
    assert [dp.dp_idx for dp in resolved.instance.dp] == [2, 3]
    assert [dp.ctrl_port for dp in resolved.instance.dp] == [30002, 30003]
    with pytest.raises(ValueError, match="DP0.*physical rank|explicit name"):
        identity.resolve_lwd_launch_identity(_on_demand_config("cloud"), metadata)


def test_coord_port_parser_and_original_launch_coverage_are_strict() -> None:
    identity = _load_identity()
    config = _on_demand_config("cloud")

    assert identity.parse_lwd_coord_ports("0:30100,1:30108") == {0: 30100, 1: 30108}
    identity.validate_lwd_coord_port_coverage(config, {0: 30100, 1: 30108}, (0, 1))
    for value in ("0:30100, 1:30108", "0:30100,0:30101", "0:", "x:30100"):
        with pytest.raises(ValueError, match="lwd-coord-ports"):
            identity.parse_lwd_coord_ports(value)
    with pytest.raises(ValueError, match="exactly cover"):
        identity.validate_lwd_coord_port_coverage(config, {0: 30100}, (0, 1))
    with pytest.raises(ValueError, match="non-scan cloud"):
        identity.validate_lwd_coord_port_coverage(
            LwdConfig.from_topology(
                "node.yaml", "cloud", 0, LwdTopology.from_dict(local_payload("cloud"))
            ),
            {0: 30100},
            (0,),
        )


def test_derived_ports_reject_cross_plane_collisions() -> None:
    identity = _load_identity()
    metadata = identity.LwdLaunchMetadata(
        cloud_dp_size=2,
        local_dps=(
            identity.LwdLocalDPLaunch(0, "10.30.0.23", (0,)),
            identity.LwdLocalDPLaunch(1, "10.30.0.23", (100,)),
        ),
    )

    with pytest.raises(ValueError, match="listener.*conflict"):
        identity.resolve_lwd_launch_identity(_on_demand_config("cloud"), metadata)
