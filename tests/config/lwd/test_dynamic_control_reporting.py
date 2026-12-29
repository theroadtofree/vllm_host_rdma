# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cloud control dispatch of dynamic DP membership reports."""

from __future__ import annotations

import asyncio
import importlib.util
import queue
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pybase64 as base64
import pytest
from test_dynamic_membership import descriptor, membership, prepare

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def control_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    for name in (
        "vllm",
        "vllm.config",
        "vllm.config.lwd",
        "vllm.v1",
        "vllm.v1.lwd_control",
        "vllm.v1.lwd_control.control_cloud_scheduler",
        "vllm.v1.lwd_control.control_cloud_scheduler.prefix",
        "vllm.v1.lwd_control.lwd_comm",
    ):
        package = ModuleType(name)
        package.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(
        sys.modules,
        "vllm.config.lwd.topology",
        sys.modules["lwd_config_under_test.topology"],
    )
    logger_module: Any = ModuleType("vllm.logger")

    def init_logger(name: str) -> Any:
        import logging

        return logging.getLogger(name)

    logger_module.init_logger = init_logger
    monkeypatch.setitem(sys.modules, "vllm.logger", logger_module)
    monkeypatch.setitem(sys.modules, "pybase64", base64)
    for module_name in ("lwd_id_adapter", "lwd_prefix"):
        name = f"vllm.v1.lwd_control.lwd_comm.{module_name}"
        spec = importlib.util.spec_from_file_location(
            name, ROOT / f"vllm/v1/lwd_control/lwd_comm/{module_name}.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    lwd_logger_module: Any = ModuleType("vllm.lwd_logger")
    lwd_logger_module.lwd_logger = init_logger("lwd-test")
    lwd_logger_module.lwd_file_logger = init_logger("lwd-test-file")
    monkeypatch.setitem(sys.modules, "vllm.lwd_logger", lwd_logger_module)
    from test_dynamic_membership import membership

    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.lwd_control.lwd_dynamic_membership",
        membership,
    )
    probe_name = "vllm.v1.lwd_control.control_cloud_scheduler.prefix.lwd_probe_answer"
    probe_spec = importlib.util.spec_from_file_location(
        probe_name,
        ROOT / "vllm/v1/lwd_control/control_cloud_scheduler/prefix/lwd_probe_answer.py",
    )
    assert probe_spec is not None and probe_spec.loader is not None
    probe_module = importlib.util.module_from_spec(probe_spec)
    sys.modules[probe_name] = probe_module
    probe_spec.loader.exec_module(probe_module)
    identity: Any = ModuleType("vllm.v1.lwd_control.lwd_comm.lwd_mm_identity")
    identity.compute_processor_fingerprint = lambda config: b""
    identity.mm_abi_header_value = lambda fingerprint: None
    identity.negotiate_lwd_protocol = lambda *args, **kwargs: None
    monkeypatch.setitem(
        sys.modules, "vllm.v1.lwd_control.lwd_comm.lwd_mm_identity", identity
    )
    name = "lwd_cloud_control_reporting_under_test"
    path = ROOT / "vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_control.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def gateway_control_module(monkeypatch: pytest.MonkeyPatch, control_module: Any) -> Any:
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_control",
        control_module,
    )
    name = "lwd_gateway_control_reporting_under_test"
    path = ROOT / "vllm/v1/lwd_control/control_cloud_scheduler/lwd_gateway_control.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_scan_direct_descriptor_advertises_dp_addr_and_coord_port(
    control_module: Any,
) -> None:
    from types import SimpleNamespace as NS

    from lwd_config_under_test import LwdConfig, LwdTopology
    from test_dynamic_membership import local_payload

    raw = local_payload("cloud")
    raw["coordination"]["listen_host"] = "172.20.0.10"
    raw["dp"][1]["coord_port"] = 18001
    config = LwdConfig.from_topology(
        "node.yaml", "cloud", 0, LwdTopology.from_dict(raw)
    )
    cloud, _ = control_module._dynamic_cloud(
        NS(
            lwd_config=config,
            parallel_config=NS(data_parallel_rank=0),
            model_config=NS(),
        )
    )

    # Each DP advertises its own coord_port so the edge can register a probe
    # target per DP; listen_host stays a cloud-local bind address.
    assert cloud.descriptor.coord_addr == "10.30.0.23"
    assert cloud.descriptor.coord_port == 18000
    assert [endpoint.addr for endpoint in cloud.descriptor.dp] == [
        "10.30.0.23",
        "10.30.0.24",
    ]
    assert [endpoint.coord_port for endpoint in cloud.descriptor.dp] == [18000, 18001]
    assert "coord_url" not in cloud.descriptor.dp[0].to_dict()


def test_scan_gateway_cloud_keeps_full_cloud_membership(
    control_module: Any,
) -> None:
    from types import SimpleNamespace as NS

    from lwd_config_under_test import LwdConfig, LwdTopology
    from test_dynamic_membership import local_payload

    raw = local_payload("cloud") | {"gateway": {"enabled": True}}
    config = LwdConfig.from_topology(
        "node.yaml", "cloud", 0, LwdTopology.from_dict(raw)
    )

    cloud, startup = control_module._dynamic_cloud(
        NS(
            lwd_config=config,
            parallel_config=NS(data_parallel_rank=0),
            model_config=NS(),
        )
    )

    assert [endpoint.dp_idx for endpoint in cloud.descriptor.dp] == [0, 1]
    assert cloud.descriptor.cloud_dp_size is None
    with pytest.raises(membership.LwdMembershipError, match="NOT_READY"):
        cloud.describe()
    startup.mark_dp_ready(0)
    with pytest.raises(membership.LwdMembershipError, match="NOT_READY"):
        cloud.describe()
    startup.mark_dp_ready(1)
    assert cloud.describe() == cloud.descriptor


def test_on_demand_cloud_descriptor_and_startup_are_scoped_to_one_dp(
    control_module: Any,
) -> None:
    from types import SimpleNamespace as NS

    from test_dynamic_identity import _load_identity, _on_demand_config

    identity = _load_identity()
    config = identity.resolve_lwd_launch_identity(
        _on_demand_config("cloud", name="cloud-a"),
        identity.LwdLaunchMetadata(
            cloud_dp_size=2,
            local_dps=(identity.LwdLocalDPLaunch(1, "10.30.0.24", (8,)),),
        ),
    )
    vllm_config = NS(
        lwd_config=config,
        parallel_config=NS(data_parallel_rank=1),
        model_config=NS(),
    )

    cloud, startup = control_module._dynamic_cloud(
        vllm_config, dp=config.instance.dp[0]
    )

    assert cloud.descriptor.cloud_name == "cloud-a"
    assert cloud.descriptor.cloud_dp_size == 2
    assert [endpoint.dp_idx for endpoint in cloud.descriptor.dp] == [1]
    assert cloud.descriptor.config_revision == config.shared_config_revision
    with pytest.raises(membership.LwdMembershipError, match="NOT_READY"):
        cloud.describe()
    startup.mark_dp_ready(1)
    assert cloud.describe() == cloud.descriptor


def test_on_demand_gateway_waits_for_the_selected_dp_to_become_ready(
    control_module: Any, gateway_control_module: Any
) -> None:
    from types import SimpleNamespace as NS

    from test_dynamic_identity import _load_identity, _on_demand_config

    identity = _load_identity()
    config = identity.resolve_lwd_launch_identity(
        _on_demand_config("cloud", name="cloud-a"),
        identity.LwdLaunchMetadata(
            cloud_dp_size=2,
            local_dps=(identity.LwdLocalDPLaunch(1, "10.30.0.24", (8,)),),
        ),
    )
    cloud, startup = control_module._dynamic_cloud(
        NS(
            lwd_config=config,
            parallel_config=NS(data_parallel_rank=1),
            model_config=NS(),
        ),
        dp=config.instance.dp[0],
    )
    endpoint = cloud.descriptor.dp[0]
    selected = membership.LwdCloudMembership(
        cloud_dp_size=2,
        coord_port=cloud.descriptor.coord_port,
        dp_addr=endpoint.addr,
        ctrl_port=endpoint.ctrl_port,
        data_port=endpoint.data_port,
        boot_id=cloud.descriptor.boot_id,
        config_revision=cloud.descriptor.config_revision,
        capability_digest=cloud.descriptor.capability_digest,
    )
    command_queues: list[queue.Queue[Any]] = [queue.Queue(), queue.Queue()]
    bridge = control_module.LwdCloudControlBridge(command_queues, queue.Queue())
    app = gateway_control_module.create_lwd_gateway_control_app(
        bridge,
        "cloud-a",
        1,
        named_identities=True,
        cloud_membership=selected,
        membership_ready=lambda: cloud.self_ready,
    )

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://cloud.test"
        ) as client:
            health = await client.get("/health")
            assert health.status_code == 503
            assert health.json()["error"] == "NOT_READY"
            response = await client.post("/v1/chat/completions", json={})
            assert response.status_code == 503
            assert response.json()["error"] == "NOT_READY"
            assert all(item.empty() for item in command_queues)

            startup.mark_dp_ready(1)
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok"}

    asyncio.run(exercise())


class _Reporter:
    def __init__(self, fail: bool = False) -> None:
        self.reports: list[tuple[str, Any, int]] = []
        self.fail = fail
        self.reported = threading.Event()

    def start(self) -> None:
        pass

    def close(self) -> None:
        pass

    def submit(self, kind: str, request: Any, dp_idx: int) -> None:
        if self.fail:
            raise RuntimeError("report queue is full")
        self.reports.append((kind, request, dp_idx))
        self.reported.set()


def _wait_for_result(command_queue: queue.Queue[dict[str, Any]]) -> dict[str, Any]:
    result: list[dict[str, Any]] = []

    def read() -> None:
        result.append(command_queue.get(timeout=1))

    reader = threading.Thread(target=read)
    reader.start()
    reader.join(timeout=2)
    assert not reader.is_alive(), "Engine did not receive the report acknowledgement"
    return result[0]


def test_membership_events_are_submitted_instead_of_becoming_usage_orphans(
    control_module: Any,
) -> None:
    command_queue: queue.Queue[dict[str, Any]] = queue.Queue()
    event_queue: queue.Queue[dict[str, Any]] = queue.Queue()
    reporter = _Reporter()
    bridge = control_module.LwdCloudControlBridge(command_queue, event_queue, reporter)
    bridge.start()
    request = prepare(descriptor())
    try:
        event_queue.put({"type": "membership_ready", "request": request, "dp_idx": 0})
        assert reporter.reported.wait(timeout=1), "membership event was not dispatched"
        assert reporter.reports == [("membership_ready", request, 0)]
    finally:
        bridge.close()
        bridge._dispatch_thread.join(timeout=1)


def test_named_dynamic_http_identities_use_the_same_request_namespace(
    control_module: Any,
) -> None:
    command_queue: queue.Queue[dict[str, Any]] = queue.Queue()
    event_queue: queue.Queue[dict[str, Any]] = queue.Queue()
    bridge = control_module.LwdCloudControlBridge(command_queue, event_queue)
    bridge.start()
    prefix = control_module.LwdPrefixManifest(
        request_id="request-1", prompt_tokens=0, block_size=16, full_block_hashes=()
    )
    app = control_module.create_lwd_cloud_control_app(
        bridge, "cloud-a", 0, named_identities=True
    )

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://cloud.test"
        ) as client:
            response_task = asyncio.create_task(
                client.post(
                    "/v1/lwd/probe",
                    headers={
                        **prefix.to_headers(),
                        control_module.HEADER_EDGE_ID: "edge-a",
                        control_module.HEADER_CLOUD_ID: "cloud-a",
                        control_module.HEADER_ENGINE_INDEX: "0",
                        control_module.HEADER_PROBE_NONCE: "7",
                    },
                    json={"messages": []},
                )
            )
            while command_queue.empty():
                await asyncio.sleep(0)
            command = command_queue.get_nowait()
            assert command["manifest"].request_id == 'n["edge-a","request-1"]'
            event_queue.put(
                {
                    "type": "probe",
                    "request_id": command["reply_key"],
                    "engine_index": 0,
                    "ok": True,
                    "result": control_module.LwdProbeResult(
                        request_id=command["manifest"].request_id,
                        instance_id="cloud-a",
                        block_size=16,
                        hit_blocks=0,
                        hit_tokens=0,
                    ),
                }
            )
            response = await response_task
            assert response.status_code == 200
            assert response.json()["cloud_id"] == "cloud-a"

    try:
        asyncio.run(exercise())
    finally:
        bridge.close()
        bridge._dispatch_thread.join(timeout=1)


def test_report_submission_failure_acknowledges_the_owning_engine(
    control_module: Any,
) -> None:
    command_queue: queue.Queue[dict[str, Any]] = queue.Queue()
    event_queue: queue.Queue[dict[str, Any]] = queue.Queue()
    bridge = control_module.LwdCloudControlBridge(
        command_queue, event_queue, _Reporter(fail=True)
    )
    bridge.start()
    request = prepare(descriptor())
    try:
        event_queue.put(
            {"type": "membership_released", "request": request, "dp_idx": 0}
        )
        result = _wait_for_result(command_queue)
        assert result == {
            "type": "membership_report_result",
            "kind": "membership_released",
            "request": request,
            "dp_idx": 0,
            "ok": False,
            "error": "report queue is full",
        }
    finally:
        bridge.close()
        bridge._dispatch_thread.join(timeout=1)
