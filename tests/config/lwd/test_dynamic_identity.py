# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Named identity and fail-fast tests for dynamic membership."""

from __future__ import annotations

import ast
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pybase64 as base64
import pytest
from lwd_config_under_test import LwdConfig, LwdConnectionId, LwdTopology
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
