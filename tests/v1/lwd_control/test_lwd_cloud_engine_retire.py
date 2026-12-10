# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Connection-local retirement must also settle the waiting Edge request."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from vllm.config.lwd.topology import LwdConnectionId
from vllm.v1.engine import EngineCoreRequestType, FinishReason
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_engine import (
    LwdCloudEngineCore,
)
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_ledger import (
    LwdCloudLedger,
)
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer
from vllm.v1.lwd_control.lwd_comm.lwd_messages import LwdC2eNotify

CONNECTION_A = LwdConnectionId(0, 0, 0)
CONNECTION_B = LwdConnectionId(1, 0, 0)
PEER_A = LwdPeer(0, 0)
PEER_B = LwdPeer(1, 0)


class _Queue:
    def __init__(self) -> None:
        self.items: list = []

    def put_nowait(self, item) -> None:  # noqa: ANN001
        self.items.append(item)


def _engine(monkeypatch) -> tuple[Any, list]:  # noqa: ANN001
    scheduler = SimpleNamespace(
        requests={"e0-r1": object(), "e0-r2": object()},
        lwd_recv_rows={"e0-r1": 3, "e0-r2": 4},
        pending_c2e=[],
    )
    ledger = LwdCloudLedger(scheduler)
    ledger.request_routes = {"e0-r1": PEER_A, "e0-r2": PEER_B}
    ledger.request_nonces["e0-r1"] = 7

    engine: Any = object.__new__(LwdCloudEngineCore)
    engine.lwd_config = SimpleNamespace(instance_id=0)
    engine.scheduler = scheduler
    engine._lwd_ledger = ledger
    engine.aborts_queue = _Queue()
    engine.input_queue = _Queue()
    sent: list = []
    monkeypatch.setattr(
        engine,
        "_lwd_send_until_queued",
        lambda peer, message: sent.append((peer, message)),
    )
    return engine, sent


def test_retire_aborts_and_reports_only_the_connections_requests(
    monkeypatch,
) -> None:  # noqa: ANN001
    engine, sent = _engine(monkeypatch)
    engine._lwd_retire_connection_requests(CONNECTION_A)
    ledger = engine._lwd_ledger

    assert ledger.request_routes == {"e0-r2": PEER_B}
    assert ledger.retired_routes == {"e0-r1": PEER_A}
    assert ledger._scheduler.lwd_recv_rows == {"e0-r2": 4}
    assert engine.aborts_queue.items == [["e0-r1"]]
    assert engine.input_queue.items == [(EngineCoreRequestType.ABORT, ["e0-r1"])]
    assert ledger.failed_connections == set()

    assert len(sent) == 1
    peer, notify = sent[0]
    assert peer == PEER_A
    assert isinstance(notify, LwdC2eNotify)
    assert notify.req_ids == ["r1"]
    assert notify.num_accepted_tokens == [0]
    assert notify.finish_reasons == [int(FinishReason.ERROR)]
    assert notify.prefix_nonces == [7]


def test_retire_of_a_connection_without_requests_is_a_noop(monkeypatch) -> None:  # noqa: ANN001
    engine, sent = _engine(monkeypatch)
    engine._lwd_retire_connection_requests(CONNECTION_B)
    assert len(sent) == 1

    engine._lwd_retire_connection_requests(LwdConnectionId(9, 9, 0))
    assert len(sent) == 1
    assert engine.aborts_queue.items == [["e0-r2"]]


def test_retire_is_idempotent_until_the_pending_seqno_drains(monkeypatch) -> None:  # noqa: ANN001
    engine, sent = _engine(monkeypatch)
    ledger = engine._lwd_ledger
    ledger.track_range(CONNECTION_A, 0, ["e0-r1"])

    engine._lwd_retire_connection_requests(CONNECTION_A)
    engine._lwd_retire_connection_requests(CONNECTION_A)

    assert len(sent) == 1
    assert engine.aborts_queue.items == [["e0-r1"]]
    assert ledger.retired_req_ids == {"e0-r1"}
    assert ledger.request_routes["e0-r1"] == PEER_A
    ledger.complete_seqno(CONNECTION_A, 0)
    assert "e0-r1" not in ledger.request_routes
    assert "e0-r1" not in ledger.retired_req_ids
