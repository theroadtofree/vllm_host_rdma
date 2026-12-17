# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cloud Engine adapter tests with Worker and ZMQ replaced at their boundaries."""

from __future__ import annotations

import queue
from typing import Any

import pytest
from lwd_config_under_test import LwdConfig, LwdTopology
from lwd_dynamic_membership_under_test import lwd_cloud_adapter
from test_dynamic_membership import (
    descriptor,
    load_link_modules,
    local_payload,
    prepare,
)


class _Executor:
    def __init__(self, results: list[Any]) -> None:
        self.results = results
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def collective_rpc(self, method: str, args: tuple[Any, ...]) -> list[Any]:
        self.calls.append((method, args))
        return self.results


class _Plane:
    def __init__(self) -> None:
        self.allowed: list[Any] = []
        self.revoked: list[str] = []

    def allow_dynamic_edge(self, registration: Any) -> None:
        self.allowed.append(registration)

    def revoke_dynamic_edge(self, edge_name: str) -> None:
        self.revoked.append(edge_name)


class _Ledger:
    def __init__(self) -> None:
        self.request_routes: dict[str, Any] = {}
        self.retired_routes: dict[str, Any] = {}
        self.retired_pending_add: dict[str, int] = {}
        self.pending_seqnos: dict[Any, dict[int, set[str]]] = {}
        self.latest_seqnos: dict[Any, int] = {}
        self.failed_connections: set[Any] = set()


class _Scheduler:
    def __init__(self) -> None:
        self.requests: dict[str, Any] = {}
        self.pending_c2e: list[Any] = []


class _Engine:
    def __init__(self, results: list[Any]) -> None:
        topology = LwdTopology.from_dict(local_payload("cloud"))
        self.lwd_config = LwdConfig.from_topology("node.yaml", "cloud", 0, topology)
        self._lwd_engine_index = 1
        self.model_executor = _Executor(results)
        self._lwd_control_plane = _Plane()
        self._lwd_hint_mqs: dict[Any, Any] = {}
        self._lwd_done_mqs: dict[Any, Any] = {}
        self._lwd_ledger = _Ledger()
        self.scheduler = _Scheduler()
        self._lwd_seen_connections: set[Any] = set()
        self._lwd_edges: set[Any] = set()
        self.cloud_control_event_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self.wired: list[Any] = []
        self.retired: list[Any] = []

    def _lwd_dynamic_connection(self, edge_name: str) -> Any:
        from lwd_config_under_test import LwdConnectionId
        from lwd_config_under_test.topology import LwdDP, LwdDPConnection

        local = self.lwd_config.instance.dp[self._lwd_engine_index]
        connection = LwdConnectionId(
            edge_name, self.lwd_config.instance.name, self._lwd_engine_index
        )
        return LwdDPConnection(connection, LwdDP(dp_idx=0, addr=local.addr), local)

    def _lwd_connection_of(self, peer: Any) -> Any:
        return self._lwd_dynamic_connection(peer.instance_id).connection_id

    def _lwd_wire_runtime_hint_mq(self, connection: Any) -> None:
        self.wired.append(connection)
        self._lwd_hint_mqs[connection] = object()
        self._lwd_done_mqs[connection] = object()

    def _lwd_retire_connection_requests(self, connection: Any) -> None:
        self.retired.append(connection)

    def _lwd_drain_irecv_completions(self) -> None:
        pass


def _install_link_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import ModuleType

    link, _, _ = load_link_modules()
    package = "vllm"
    for component in ("vllm", "v1", "lwd_control", "lwd_comm"):
        if component != "vllm":
            package += f".{component}"
        module = ModuleType(package)
        module.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, package, module)
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.lwd_control.lwd_comm.lwd_link_protocol",
        link,
    )


def test_adapter_builds_waits_and_reports_through_real_engine_seams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_link_protocol(monkeypatch)
    engine = _Engine([None, True])
    adapter = lwd_cloud_adapter.LwdCloudEngineAdapter(engine)
    request = prepare(descriptor())
    key = adapter.key(request)

    adapter.prepare_connection(request, key)
    adapter.wait_connection(key)
    adapter.report_ready(request, 1)

    assert engine.wired == [engine._lwd_dynamic_connection("edge-a").connection_id]
    assert engine._lwd_control_plane.allowed[0].session_id == request.session
    assert [call[0] for call in engine.model_executor.calls] == [
        "lwd_build_runtime_connection",
        "lwd_reset_peer_connection",
        "lwd_wait_runtime_connection",
    ]
    assert engine.model_executor.calls[-1] == (
        "lwd_wait_runtime_connection",
        (engine._lwd_dynamic_connection("edge-a").connection_id, 0.0),
    )
    assert engine.cloud_control_event_queue.get_nowait() == {
        "type": "membership_ready",
        "request": request,
        "dp_idx": 1,
    }


def test_adapter_does_not_allow_edge_when_sequence_reset_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_link_protocol(monkeypatch)
    engine = _Engine([None, True])

    def fail_reset(method: str, args: tuple[Any, ...]) -> list[Any]:
        engine.model_executor.calls.append((method, args))
        return [None, False] if method == "lwd_reset_peer_connection" else [None, True]

    engine.model_executor.collective_rpc = fail_reset
    adapter = lwd_cloud_adapter.LwdCloudEngineAdapter(engine)
    request = prepare(descriptor())

    with pytest.raises(RuntimeError, match="reset"):
        adapter.prepare_connection(request, adapter.key(request))

    assert engine._lwd_control_plane.allowed == []
    assert [call[0] for call in engine.model_executor.calls] == [
        "lwd_build_runtime_connection",
        "lwd_reset_peer_connection",
    ]


@pytest.mark.parametrize("results", [[True, True], [None, None], [False, True]])
def test_adapter_rejects_missing_or_ambiguous_worker_ownership(
    results: list[Any],
) -> None:
    engine = _Engine(results)
    adapter = lwd_cloud_adapter.LwdCloudEngineAdapter(engine)

    with pytest.raises(RuntimeError, match="exactly one Worker"):
        adapter.prepare_connection(
            prepare(descriptor()), adapter.key(prepare(descriptor()))
        )

    assert engine._lwd_control_plane.allowed == []


def test_adapter_release_waits_for_seqnos_and_final_c2e_before_revoke() -> None:
    link, _, _ = load_link_modules()
    engine = _Engine([None, True])
    adapter = lwd_cloud_adapter.LwdCloudEngineAdapter(engine)
    request = prepare(descriptor())
    key = adapter.key(request)
    connection = engine._lwd_dynamic_connection("edge-a").connection_id
    peer = link.LwdPeer("edge-a", 0)
    engine._lwd_ledger.pending_seqnos[connection] = {3: {"request"}}
    engine._lwd_ledger.retired_routes["request"] = peer
    engine.scheduler.pending_c2e.append(type("Notify", (), {"req_ids": ["request"]})())

    assert not adapter.connection_idle(key)
    engine._lwd_ledger.pending_seqnos.clear()
    assert not adapter.connection_idle(key)

    engine.scheduler.pending_c2e.clear()
    assert adapter.connection_idle(key)
    adapter.remove_connection(key)
    adapter.revoke_connection(key)
    adapter.report_released(request, 1)

    assert engine._lwd_ledger.retired_routes == {}
    assert engine._lwd_control_plane.revoked == ["edge-a"]
    assert (
        engine.cloud_control_event_queue.get_nowait()["type"] == "membership_released"
    )


def test_other_edge_requests_do_not_block_this_connections_release() -> None:
    engine = _Engine([None, True])
    adapter = lwd_cloud_adapter.LwdCloudEngineAdapter(engine)
    request = prepare(descriptor())
    key = adapter.key(request)
    other_key = lwd_cloud_adapter.LwdConnectionKey("edge-b", "cloud-a", 1)
    engine.scheduler.requests[other_key.request_id("other-request")] = object()

    assert adapter.connection_idle(key)


@pytest.mark.parametrize("request_id", ["nmalformed", "e1-legacy"])
def test_unknown_or_malformed_request_ids_fail_closed_on_release(
    request_id: str,
) -> None:
    engine = _Engine([None, True])
    adapter = lwd_cloud_adapter.LwdCloudEngineAdapter(engine)
    request = prepare(descriptor())
    key = adapter.key(request)
    engine.scheduler.requests[request_id] = object()

    assert not adapter.connection_idle(key)


def test_dead_peer_expiry_preserves_late_add_fences_and_other_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import sys
    from pathlib import Path
    from types import ModuleType, SimpleNamespace

    link, _, _ = load_link_modules()
    _install_link_protocol(monkeypatch)
    monkeypatch.setitem(sys.modules, "vllm.config", ModuleType("vllm.config"))
    monkeypatch.setitem(
        sys.modules, "vllm.config.lwd", sys.modules["lwd_config_under_test"]
    )
    path = (
        Path(__file__).resolve().parents[3]
        / "vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_ledger.py"
    )
    spec = importlib.util.spec_from_file_location("lwd_cloud_ledger_under_test", path)
    assert spec is not None and spec.loader is not None
    ledger_module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, ledger_module)
    spec.loader.exec_module(ledger_module)

    engine = _Engine([None, True])
    engine.scheduler.lwd_recv_rows = {}
    engine._lwd_ledger = ledger_module.LwdCloudLedger(engine.scheduler)
    adapter = lwd_cloud_adapter.LwdCloudEngineAdapter(engine)
    key = adapter.key(prepare(descriptor()))
    connection = engine._lwd_dynamic_connection("edge-a").connection_id
    other_key = lwd_cloud_adapter.LwdConnectionKey("edge-b", "cloud-a", 1)
    other_connection = engine._lwd_dynamic_connection("edge-b").connection_id
    target = key.request_id("old-request")
    survivor = other_key.request_id("survivor")
    ledger = engine._lwd_ledger
    ledger.request_routes[target] = link.LwdPeer("edge-a", 0)
    ledger.track_range(connection, 3, [target])
    ledger.retire_pending_add(target, 7)
    ledger.track_range(other_connection, 4, [survivor])
    engine.scheduler.requests[target] = object()
    engine.scheduler.pending_c2e = [
        SimpleNamespace(req_ids=[target]),
        SimpleNamespace(req_ids=[survivor]),
    ]
    aborted = []
    engine.abort_requests = aborted.append

    adapter.expire_connection(key)

    assert aborted == [[target]]
    assert connection not in ledger.pending_seqnos
    assert ledger.pending_seqnos[other_connection] == {4: {survivor}}
    assert target not in ledger.request_seqnos
    assert ledger.retired_pending_add[target] == 7
    assert [notify.req_ids for notify in engine.scheduler.pending_c2e] == [[survivor]]
