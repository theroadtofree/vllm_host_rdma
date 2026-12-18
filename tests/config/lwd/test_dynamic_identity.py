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
from types import SimpleNamespace as NS
from typing import Any

import pybase64 as base64
import pytest
from lwd_config_under_test import LwdConfig, LwdConnectionId, LwdTopology
from sample_topologies import edge_share_attach_payload
from test_dynamic_membership import load_link_modules, local_payload

ROOT = Path(__file__).resolve().parents[3]


def _load_prefix() -> Any:
    sys.modules.setdefault("pybase64", base64)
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


def test_dynamic_cloud_requires_coordination_for_discovery() -> None:
    raw = local_payload("cloud")
    raw["coordination"]["enabled"] = False

    with pytest.raises(ValueError, match="cloud.*coordination"):
        LwdTopology.from_dict(raw)
