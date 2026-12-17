# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative prefix admission: the edge enqueues at
its probe hit, READY only corrects or aborts, and a cloud refill for a
request that has not announced a range yet waits for that first range."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from unittest.mock import Mock

from vllm.config.lwd import LwdConnectionId
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
    LwdEdgeEngineCore,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_prefix_control import (
    LwdEdgePrefixControl,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_probe import (
    LwdProbeCompletion,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_scheduler import (
    LwdEdgeScheduler,
)
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LwdPrefixReadyNotify,
    LwdRefillNotify,
)
from vllm.v1.lwd_control.lwd_comm.lwd_prefix import LwdProbeResult

CID = LwdConnectionId(0, 0, 0)
HIT = 3584
PROMPT = 4106


def _request(**extra: object) -> SimpleNamespace:
    fields: dict[str, object] = {
        "request_id": "r",
        "num_prompt_tokens": PROMPT,
        "skip_reading_prefix_cache": False,
    }
    fields.update(extra)
    return SimpleNamespace(**fields)


def _completion(hit: int = HIT) -> LwdProbeCompletion:
    return LwdProbeCompletion(
        _request(),
        probe_nonce=7,
        connection_id=CID,
        chain=[b"chain"],
        result=LwdProbeResult(
            request_id="r",
            instance_id="cloud-0",
            block_size=512,
            hit_blocks=hit // 512,
            hit_tokens=hit,
            alignment_tokens=512,
            cloud_id=0,
        ),
        activated=True,
    )


def _engine(**coordination: object) -> tuple[LwdEdgeEngineCore, Mock, Mock, Mock]:
    engine = object.__new__(LwdEdgeEngineCore)
    options = {"placement_only": False, **coordination}
    engine.lwd_config = SimpleNamespace(coordination=SimpleNamespace(**options))
    engine._lwd_prefix_enabled = True
    engine._lwd_probe_chains = {}
    engine._lwd_clouds = {CID: object()}  # the probe's DP is adopted
    engine._lwd_admit_and_notify = Mock()
    engine._lwd_enqueue_request = Mock()
    control = object.__new__(LwdEdgePrefixControl)
    control._engine = engine
    control._pending = {}
    control._replay_tokens = 0
    engine._lwd_prefix_control = control
    return engine, control, engine._lwd_admit_and_notify, engine._lwd_enqueue_request


def test_enqueues_at_the_probe_hit_without_waiting_for_ready() -> None:
    engine, control, admit, enqueue = _engine()
    control.pending["r"] = (object(), object())  # still a READY waiter
    request = _request()

    engine._lwd_add_request_after_probe(request, _completion())

    assert request.num_computed_tokens == HIT
    assert request.lwd_speculative_prefix is True
    assert request.lwd_speculative_start == HIT
    assert request.lwd_prefix_nonce == 7
    assert engine._lwd_probe_chains == {"r": [b"chain"]}
    admit.assert_called_once_with(request, CID)
    enqueue.assert_called_once_with(request)


def test_probe_miss_waits_for_ready_instead_of_speculating() -> None:
    engine, control, admit, enqueue = _engine()
    control.pending["r"] = (object(), object())  # still a READY waiter
    request = _request()

    engine._lwd_add_request_after_probe(request, _completion(hit=0))

    # A probe miss carries no start row: embedding the whole prompt from row 0
    # while the cloud schedules from its authoritative hit breaks the host
    # stage, so admission waits for READY instead.
    assert request.num_computed_tokens == 0
    assert not hasattr(request, "lwd_speculative_prefix")
    admit.assert_called_once_with(request, CID)
    enqueue.assert_not_called()


def test_replay_tokens_move_the_speculative_start() -> None:
    engine, control, _, _ = _engine()
    control._replay_tokens = 64
    request = _request()

    engine._lwd_add_request_after_probe(request, _completion())

    # Only the embed start moves; the notify keeps the hit itself.
    assert request.lwd_speculative_hit == HIT
    assert request.num_computed_tokens == HIT - 64
    assert request.lwd_speculative_start == HIT - 64


def test_requests_that_skip_the_cache_never_speculate() -> None:
    engine, _, _, enqueue = _engine()
    request = _request(skip_reading_prefix_cache=True)
    engine._lwd_add_request_after_probe(request, _completion())
    assert not hasattr(request, "lwd_speculative_prefix")
    assert request.num_computed_tokens == 0
    enqueue.assert_called_once_with(request)

    engine, _, _, enqueue = _engine(placement_only=True)
    request = _request()
    engine._lwd_add_request_after_probe(request, _completion())
    assert not hasattr(request, "lwd_speculative_prefix")
    assert request.num_computed_tokens == 0
    enqueue.assert_called_once_with(request)


def _control(request: SimpleNamespace) -> tuple[LwdEdgePrefixControl, Mock, Mock]:
    control = object.__new__(LwdEdgePrefixControl)
    engine = Mock()
    control._engine = engine
    timer = Mock()
    control._pending = {"r": (request, timer)}
    return control, engine, timer


def _speculative_request(**extra: object) -> SimpleNamespace:
    return _request(
        lwd_prefix_nonce=7,
        lwd_speculative_prefix=True,
        lwd_speculative_hit=HIT,
        lwd_speculative_start=HIT,
        lwd_request_notify_sent_at=time.monotonic() - 0.3,
        **extra,
    )


def test_ready_for_a_speculative_request_is_bookkeeping_only(
    lwd_records: list[logging.LogRecord],
) -> None:
    request = _speculative_request()
    control, engine, timer = _control(request)

    assert control.handle_client_request(
        EngineCoreRequestType.WAKEUP, LwdPrefixReadyNotify("r", HIT, 7)
    )

    engine._lwd_enqueue_request.assert_not_called()
    engine._lwd_abort_internally.assert_not_called()
    engine.scheduler.lwd_edge_prefix_ready.assert_not_called()
    assert control._pending == {}
    timer.cancel.assert_called_once()
    (ready,) = [
        record.getMessage()
        for record in lwd_records
        if "[prefix] READY req=r " in record.getMessage()
    ]
    assert f"hit_tokens={HIT}" in ready and f"probe_hit={HIT}" in ready
    assert "speculative=1" in ready


def test_ready_error_aborts_the_already_scheduled_request() -> None:
    request = _speculative_request()
    control, engine, _ = _control(request)

    assert control.handle_client_request(
        EngineCoreRequestType.WAKEUP,
        LwdPrefixReadyNotify("r", 0, 7, "reserve failed"),
    )

    engine._lwd_abort_internally.assert_called_once_with(request)
    engine._lwd_enqueue_request.assert_not_called()
    assert control._pending == {}


def test_stale_generation_ready_leaves_a_speculative_request_alone() -> None:
    request = _speculative_request()
    control, engine, timer = _control(request)

    assert control.handle_client_request(
        EngineCoreRequestType.WAKEUP, LwdPrefixReadyNotify("r", 0, 6, "boom")
    )

    engine._lwd_abort_internally.assert_not_called()
    timer.cancel.assert_not_called()
    assert control._pending == {"r": (request, timer)}


def test_client_abort_of_a_speculative_waiter_only_cancels_the_timer() -> None:
    request = _speculative_request()
    control, engine, timer = _control(request)

    control.prepare_abort(["r"])

    timer.cancel.assert_called_once()
    engine._lwd_enqueue_request.assert_not_called()
    engine.scheduler.lwd_edge_prefix_ready.assert_not_called()
    assert control._pending == {}


def _refill_engine(request: SimpleNamespace) -> tuple[LwdEdgeEngineCore, Mock]:
    engine = object.__new__(LwdEdgeEngineCore)
    scheduler = object.__new__(LwdEdgeScheduler)
    scheduler.requests = {"r": request}
    scheduler.lwd_edge_build_refill = Mock(return_value=["chunks"])
    scheduler.lwd_edge_queue_refill = Mock()
    engine.scheduler = scheduler
    return engine, scheduler


NOTIFY = LwdRefillNotify("r", 1024, HIT, prefix_nonce=7)


def test_refill_before_the_first_range_is_deferred_until_it() -> None:
    engine, scheduler = _refill_engine(_speculative_request())

    engine._lwd_handle_refill(NOTIFY)

    scheduler.lwd_edge_build_refill.assert_not_called()
    assert scheduler._lwd_deferred_refills == {"r": NOTIFY}

    scheduler._lwd_flush_deferred_refill(scheduler.requests["r"])
    scheduler._lwd_flush_deferred_refill(scheduler.requests["r"])

    scheduler.lwd_edge_build_refill.assert_called_once_with(NOTIFY)
    scheduler.lwd_edge_queue_refill.assert_called_once_with(["chunks"])
    assert scheduler._lwd_deferred_refills == {}


def test_refill_after_the_first_range_and_for_waiting_requests_goes_straight_out() -> (
    None
):
    announced = _speculative_request(lwd_first_range_announced=True)
    engine, scheduler = _refill_engine(announced)
    engine._lwd_handle_refill(NOTIFY)
    scheduler.lwd_edge_build_refill.assert_called_once_with(NOTIFY)

    waiting = _request()  # non-speculative path: READY set the hit, no deferral
    engine, scheduler = _refill_engine(waiting)
    engine._lwd_handle_refill(NOTIFY)
    scheduler.lwd_edge_build_refill.assert_called_once_with(NOTIFY)
    assert not getattr(scheduler, "_lwd_deferred_refills", {})


def test_abort_drops_a_deferred_refill() -> None:
    engine, scheduler = _refill_engine(_speculative_request())
    scheduler.lwd_refill_abort = Mock()
    scheduler._lwd_route = {}
    scheduler._lwd_aborted_req_ids = {CID: []}
    scheduler.lwd_model_family = Mock()
    scheduler._lwd_settle_request = Mock()
    engine._lwd_handle_refill(NOTIFY)

    scheduler.lwd_edge_abort(["r"])

    assert scheduler._lwd_deferred_refills == {}
    scheduler.lwd_edge_build_refill.assert_not_called()
