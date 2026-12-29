# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""On-demand Engine admission and exact-routing contracts."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from lwd_config_under_test import LwdConnectionId

ROOT = Path(__file__).resolve().parents[3]


def _method(path: Path, class_name: str, method_name: str) -> Any:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )
    module = ast.Module(
        body=[
            ast.ClassDef(
                name="LwdMethodUnderTest",
                bases=[],
                keywords=[],
                body=[method],
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    scope: dict[str, Any] = {
        "lwd_logger": SimpleNamespace(error=lambda *args: None, info=lambda *args: None)
    }
    exec(compile(module, str(path), "exec"), scope)
    return scope["LwdMethodUnderTest"]()


def test_zero_links_admit_the_first_on_demand_gateway_request() -> None:
    path = ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py"
    engine = _method(path, "LwdEdgeEngineCore", "_lwd_gate_reason")
    engine.scheduler = SimpleNamespace(_lwd_edge_id_of=lambda request: "edge-a")
    engine._lwd_clouds = {}
    engine._lwd_runtime_connections = {}
    engine._lwd_serviceable_connections = set()
    engine.lwd_config = SimpleNamespace(
        topology=SimpleNamespace(on_demand_membership=True)
    )

    assert engine._lwd_gate_reason(SimpleNamespace()) is None


def test_unadopted_on_demand_selection_does_not_fall_back_to_a_sibling() -> None:
    path = ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py"
    engine = _method(path, "LwdEdgeEngineCore", "_lwd_preferred_connection")
    selected = LwdConnectionId("edge-a", "cloud-a", 3)
    sibling = LwdConnectionId("edge-a", "cloud-a", 0)
    engine._lwd_clouds = {sibling: object()}
    engine.lwd_config = SimpleNamespace(
        topology=SimpleNamespace(on_demand_membership=True)
    )
    completion = SimpleNamespace(activated=True, connection_id=selected)

    with pytest.raises(RuntimeError, match="selected .* not adopted"):
        engine._lwd_preferred_connection(completion)


def test_on_demand_registration_does_not_require_a_direct_probe_url() -> None:
    path = ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py"
    engine = _method(path, "LwdEdgeEngineCore", "_lwd_register_probe_cloud")
    registered = []
    engine._lwd_probe_manager = SimpleNamespace(
        register_connection=lambda connection_id, url: registered.append(
            (connection_id, url)
        ),
        rotation=lambda: (),
    )
    engine.lwd_config = SimpleNamespace(
        topology=SimpleNamespace(on_demand_membership=True)
    )
    connection_id = LwdConnectionId("edge-a", "cloud-a", 3)
    connection = SimpleNamespace(connection_id=connection_id)

    engine._lwd_register_probe_cloud(connection)

    assert registered == [(connection_id, "")]


def test_on_demand_scheduler_rejects_an_unavailable_selected_route() -> None:
    path = ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py"
    scheduler = _method(path, "LwdEdgeScheduler", "_lwd_route_request")
    other = LwdConnectionId("edge-a", "cloud-b", 0)
    selected = LwdConnectionId("edge-a", "cloud-a", 3)
    scheduler._lwd_accounts = {other: SimpleNamespace(connection_id=other)}
    scheduler._lwd_connections = (other,)
    scheduler._lwd_silent_routes = frozenset()
    scheduler._lwd_route = {}
    scheduler._lwd_last_engine = -1
    scheduler._lwd_last_routed = {}
    scheduler._lwd_on_demand_membership = True

    with pytest.raises(RuntimeError, match="selected route"):
        scheduler._lwd_route_request("req", "edge-a", selected)
