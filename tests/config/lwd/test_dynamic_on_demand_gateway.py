# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gateway-selected, request-triggered DP connection contracts."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from lwd_config_under_test import LwdConnectionId
from lwd_dynamic_membership_under_test.lwd_connection_pool import (
    LwdOnDemandConnectionPool,
)
from lwd_dynamic_membership_under_test.lwd_protocol import (
    LwdCloudMembership,
    LwdConnectionKey,
)
from test_dynamic_identity import _load_prefix

ROOT = Path(__file__).resolve().parents[3]


def _module(name: str, **attributes: Any) -> ModuleType:
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _load_gateway_activation() -> Any:
    prefix = _load_prefix(with_membership=True)
    from lwd_dynamic_membership_under_test import lwd_connection_pool

    sys.modules["vllm.v1.lwd_control.lwd_dynamic_membership.lwd_connection_pool"] = (
        lwd_connection_pool
    )
    for name in (
        "vllm",
        "vllm.config",
        "vllm.config.lwd",
        "vllm.v1",
        "vllm.v1.lwd_control",
        "vllm.v1.lwd_control.control_edge_scheduler",
        "vllm.v1.lwd_control.lwd_comm",
    ):
        package = sys.modules.setdefault(name, ModuleType(name))
        package.__path__ = []
    _module("vllm.config.lwd.topology", LwdConnectionId=LwdConnectionId)
    _module("vllm.lwd_logger", lwd_logger=SimpleNamespace(exception=lambda *args: None))
    _module(
        "vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_probe",
        LwdEdgeProbeManager=type("LwdEdgeProbeManager", (), {}),
        LwdProbeCompletion=type("LwdProbeCompletion", (), {}),
        LwdProbeSubmission=type("LwdProbeSubmission", (), {}),
    )
    _module(
        "vllm.v1.lwd_control.control_edge_scheduler.lwd_gateway_client",
        LwdGatewayClient=type("LwdGatewayClient", (), {}),
    )
    _module(
        "vllm.v1.lwd_control.control_edge_scheduler.lwd_probe_runtime",
        LwdProbeRuntime=type("LwdProbeRuntime", (), {}),
    )
    _module(
        "vllm.v1.lwd_control.lwd_comm.lwd_id_adapter",
        lwd_instance_identity=lambda config, client_index: config.instance.name,
    )
    _module(
        "vllm.v1.lwd_control.lwd_comm.lwd_messages",
        LWD_SAMPLING_DEFAULTS={"max_tokens": 16},
    )
    _module(
        "vllm.v1.lwd_control.lwd_comm.lwd_prefix",
        PROBE_HEADROOM_S=5.0,
        LwdProbeResult=prefix.LwdProbeResult,
    )
    _module(
        "vllm.v1.lwd_control.lwd_comm.lwd_source_addr",
        validate_source_ip=lambda value: value,
    )
    path = ROOT / "vllm/v1/lwd_control/control_edge_scheduler/lwd_gateway_activation.py"
    spec = importlib.util.spec_from_file_location(
        "lwd_gateway_activation_under_test", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Lifecycle:
    def __init__(self) -> None:
        self.manager: Any = None
        self.connected: list[LwdConnectionKey] = []

    def connect(self, key: LwdConnectionKey, descriptor: Any) -> Any:
        self.connected.append(key)
        self.manager.register_connection(
            LwdConnectionId(key.edge_name, key.cloud_name, key.dp_idx), ""
        )
        return descriptor

    def release(self, view: Any, *, drain_timeout_s: float) -> None:
        pass


def _membership() -> LwdCloudMembership:
    return LwdCloudMembership(
        cloud_dp_size=8,
        coord_port=30103,
        dp_addr="10.30.0.4",
        ctrl_port=30003,
        data_port=16669,
        boot_id="cloud-boot",
        config_revision="shared-config",
        capability_digest="shared-capability",
    )


def _manager(module: Any) -> tuple[Any, _Lifecycle, LwdOnDemandConnectionPool]:
    lifecycle = _Lifecycle()
    pool = LwdOnDemandConnectionPool("edge-a", lifecycle)
    config = SimpleNamespace(
        lwd_config=SimpleNamespace(
            connections=[],
            initial_connections=[],
            coordination=SimpleNamespace(source_ip=None),
            topology=SimpleNamespace(
                gateway=SimpleNamespace(enabled=True),
                dynamic_membership=True,
            ),
        )
    )
    manager = module.LwdGatewayActivationManager(
        config, lambda: None, connection_pool=pool
    )
    lifecycle.manager = manager
    return manager, lifecycle, pool


def _result(module: Any, *, include_membership: bool = True) -> Any:
    prefix = _load_prefix(with_membership=True)
    return prefix.LwdProbeResult(
        request_id="req",
        instance_id="cloud-a",
        block_size=16,
        hit_blocks=0,
        hit_tokens=0,
        cloud_id="cloud-a",
        engine_index=3,
        cloud_membership=_membership() if include_membership else None,
    )


def test_gateway_ensures_selected_dp_before_resolution_and_unpins_on_admit() -> None:
    module = _load_gateway_activation()
    manager, lifecycle, pool = _manager(module)
    inflight = module._LwdInflightGateway(
        request=SimpleNamespace(), generation=1, edge_id="edge-a", media_items=()
    )
    inflight.prefix_nonce = 9
    manager._inflight["req"] = inflight

    async def exercise() -> None:
        await manager._ensure_on_demand_link(_result(module), "edge-a", inflight)
        connection, _ = manager._resolve_connection(_result(module), "edge-a")
        assert connection == LwdConnectionId("edge-a", "cloud-a", 3)
        assert lifecycle.connected == [LwdConnectionKey("edge-a", "cloud-a", 3)]
        assert pool._entries[lifecycle.connected[0]].pins == 1

    asyncio.run(exercise())
    manager.mark_admitted("req", 9)
    assert pool._entries[lifecycle.connected[0]].pins == 0


def test_gateway_requires_membership_before_building_a_link() -> None:
    module = _load_gateway_activation()
    manager, lifecycle, _ = _manager(module)
    inflight = module._LwdInflightGateway(
        request=SimpleNamespace(), generation=1, edge_id="edge-a", media_items=()
    )

    with pytest.raises(RuntimeError, match="cloud_membership"):
        asyncio.run(
            manager._ensure_on_demand_link(
                _result(module, include_membership=False), "edge-a", inflight
            )
        )
    assert lifecycle.connected == []
