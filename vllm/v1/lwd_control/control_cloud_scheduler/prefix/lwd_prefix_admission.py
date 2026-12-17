# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Cloud-side prefix admission.

The engine thread owns the request and the scheduler's reservation table; the
helpers here hold the prefix-only part of admission so the engine keeps only
the call sites: where a hit starts, how a reservation is truncated to the
edge's speculative start, which rows the edge has to refill, and how the
off-thread probe responder is built.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_prefix_cache import (
    LwdProbeQueryAdapter,
)
from vllm.v1.lwd_control.control_cloud_scheduler.prefix.lwd_probe_responder import (
    LwdPrefixIndexReplica,
    LwdProbeResponder,
)

if TYPE_CHECKING:
    from vllm.v1.request import Request


def lwd_prefix_replay_start(scheduler: Any, request: Request, hit_tokens: int) -> int:
    """Row a batch starts from for ``hit_tokens``: the hit minus the bounded
    replay window, unless a KV load already carries the window."""
    connector = getattr(scheduler, "connector", None)
    if hit_tokens <= 0 or (
        connector is not None and scheduler._load_restores_replay_window(request)
    ):
        return hit_tokens
    replay_tokens = getattr(scheduler, "prefix_replay_tokens", 0)
    return hit_tokens - min(hit_tokens, replay_tokens)


def lwd_truncate_to_edge_start(
    scheduler: Any, request: Request, hit_tokens: int
) -> int:
    """Speculative admission: the wire carries the edge's predicted hit and
    the edge embeds from that hit minus the replay window, so the cloud
    keeps its reservation at the prediction: a larger one is truncated to
    it here, a smaller one is refilled below. Both sides then start from
    the same row. Returns the hit the cloud schedules from."""
    predicted = getattr(request, "lwd_prefix_start", 0)
    if (
        not getattr(request, "lwd_prefix_speculative", False)
        or predicted < 0
        or hit_tokens <= predicted
    ):
        return hit_tokens
    reservations = scheduler.lwd_prefix_reservations
    groups, _, shared_prefix_boundary = reservations.snapshot(request)
    reservations.release(request.request_id)
    reservations.reserve_hit(
        request,
        reservations.truncate(groups, predicted),
        predicted,
        shared_prefix_boundary,
    )
    request.lwd_resume_cap_tokens = predicted  # type: ignore[attr-defined]
    lwd_logger.info(
        "[LWD][prefix] speculative req=%s probe_hit=%d reserved=%d: "
        "reservation truncated to the edge boundary",
        request.request_id,
        predicted,
        hit_tokens,
    )
    return predicted


def lwd_refill_edge_shortfall(
    scheduler: Any, request: Request, hit_tokens: int
) -> None:
    """Speculative admission: rows the probe reported cached but the
    reservation did not find are below the edge's embed start, so the edge
    never sends them unless asked. Gate the request on a refill of that
    span; ``lwd_refill_done`` lifts the gate once the rows land."""
    predicted = getattr(request, "lwd_prefix_start", 0)
    if not getattr(request, "lwd_prefix_speculative", False) or predicted <= 0:
        return
    # Both ends step back by the replay window: the native scheduler
    # starts the batch at hit - R, so the edge's first row is f(predicted)
    # and the refill has to be contiguous from f(hit_tokens).
    need_start = lwd_prefix_replay_start(scheduler, request, hit_tokens)
    edge_start = lwd_prefix_replay_start(scheduler, request, predicted)
    if need_start >= edge_start:
        return
    lwd_logger.info(
        "[LWD][prefix] speculative req=%s probe_hit=%d reserved=%d: "
        "refilling rows [%d, %d)",
        request.request_id,
        predicted,
        hit_tokens,
        need_start,
        edge_start,
    )
    scheduler.lwd_request_refill(request, need_start, edge_start, hit_tokens)


def lwd_build_probe_responder(
    query: LwdProbeQueryAdapter,
    prefix_enabled: bool,
    kv_cache_manager: Any,
    event_queue: Any,
) -> tuple[LwdProbeResponder, LwdPrefixIndexReplica | None]:
    """Threaded probe answering: the zero-hit adapter as is without prefix
    caching, otherwise the real hit search over a hash-index replica."""
    replica = None
    if prefix_enabled:
        replica = LwdPrefixIndexReplica(
            kv_cache_manager.coordinator,
            hash_block_size=kv_cache_manager.block_pool.hash_block_size,
            null_block=kv_cache_manager.block_pool.null_block,
        )
        replica.attach(kv_cache_manager.block_pool)
        query = query.with_coordinator(replica.coordinator_view)
    assert event_queue is not None
    return LwdProbeResponder(query, replica, event_queue), replica
