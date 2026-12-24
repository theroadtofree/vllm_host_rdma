# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Nonce-scoped edge prefix negotiation and READY timeout handling."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from vllm.lwd_logger import lwd_logger
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_probe import (
    LwdProbeCompletion,
    LwdProbeSubmission,
)
from vllm.v1.lwd_control.lwd_comm.lwd_messages import LwdPrefixReadyNotify

if TYPE_CHECKING:
    from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
        LwdEdgeEngineCore,
    )
    from vllm.v1.lwd_control.lwd_comm.lwd_messages import LwdCloudParamsNotify
    from vllm.v1.request import Request


class LwdEdgePrefixControl:
    """Own prefix waiters on the engine thread; timers only post wakeups."""

    def __init__(self, engine: LwdEdgeEngineCore, timeout_s: float) -> None:
        self._engine = engine
        self._timeout_s = timeout_s
        self._nonce = 0
        self._hash_block_size = 0
        self._replay_tokens = 0
        self._pending: dict[str, tuple[Request, threading.Timer]] = {}

    @property
    def pending(self) -> dict[str, tuple[Request, threading.Timer]]:
        return self._pending

    @property
    def hash_block_size(self) -> int:
        return self._hash_block_size

    @property
    def replay_tokens(self) -> int:
        """Rows before a hit the cloud re-feeds; the speculative embed start
        is the probe hit minus this."""
        return self._replay_tokens

    def configure(self, params: LwdCloudParamsNotify) -> None:
        if params.hash_block_size <= 0:
            raise ValueError(
                "cloud advertised prefix caching without a valid "
                f"hash_block_size ({params.hash_block_size})"
            )
        engine = self._engine
        hash_fn = get_hash_fn_by_name(
            engine.vllm_config.cache_config.prefix_caching_hash_algo
        )
        if engine.request_block_hasher is None:
            init_none_hash(hash_fn)
        engine.request_block_hasher = get_request_block_hasher(
            params.hash_block_size, hash_fn
        )
        self._hash_block_size = params.hash_block_size
        self._replay_tokens = max(0, int(params.prefix_replay_tokens))
        lwd_logger.info(
            "[prefix] edge hasher rebuilt: hash_block_size=%d "
            "alignment=%d(required=%s) use_eagle=%s replay_tokens=%d",
            params.hash_block_size,
            params.prefix_alignment_tokens,
            params.prefix_alignment_required,
            params.prefix_use_eagle,
            self._replay_tokens,
        )

    def speculative(
        self, completion: LwdProbeCompletion | None, request: Request
    ) -> bool:
        """Enqueue at the probe hit instead of waiting for READY: only on the
        prefix path with a real probe result, never for a request that skips
        the cache or a placement-only deployment."""
        engine = self._engine
        coordination = engine.lwd_config.coordination
        return (
            completion is not None
            and completion.activated
            and completion.result is not None
            and engine._lwd_prefix_enabled
            and not request.skip_reading_prefix_cache
            and coordination is not None
            and not coordination.placement_only
        )

    def add_request(self, request: Request) -> None:
        if request.request_id in self._pending:
            raise ValueError(f"duplicate prefix waiter: {request.request_id}")
        engine = self._engine
        self._nonce += 1
        request.lwd_prefix_nonce = self._nonce
        request.block_hashes = []
        request._block_hasher = engine.request_block_hasher
        request.update_block_hashes()

        def expire() -> None:
            pending = self._pending.get(request.request_id)
            if pending is None or pending[0] is not request:
                return
            expired = LwdPrefixReadyNotify(
                request.request_id,
                0,
                getattr(request, "lwd_prefix_nonce", 0),
                "prefix reply timed out",
            )
            engine.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, expired))

        timer = threading.Timer(self._timeout_s, expire)
        timer.daemon = True
        self._pending[request.request_id] = (request, timer)
        try:
            submission = engine._lwd_probe_manager.submit(request)
            if submission is LwdProbeSubmission.FAILED:
                self._pending.pop(request.request_id, None)
                timer.cancel()
                engine._lwd_abort_internally(request)
                return
            if submission is LwdProbeSubmission.UNAVAILABLE:
                engine._lwd_add_request_after_probe(request)
        except Exception:
            self._pending.pop(request.request_id, None)
            timer.cancel()
            raise
        timer.start()

    def handle_client_request(
        self, request_type: EngineCoreRequestType, reply: Any
    ) -> bool:
        if request_type != EngineCoreRequestType.WAKEUP or not isinstance(
            reply, LwdPrefixReadyNotify
        ):
            return False
        pending = self._pending.get(reply.request_id)
        if pending is None or pending[0].lwd_prefix_nonce != reply.nonce:
            return True
        request, timer = self._pending.pop(reply.request_id)
        timer.cancel()
        if getattr(request, "lwd_speculative_prefix", False):
            # The request is already scheduled at its probe hit; the cloud
            # owns the correction (truncation or refill), only an error acts.
            self._settle_speculative(request, reply)
            return True
        if reply.error:
            lwd_logger.error(
                "[prefix] READY error req=%s: %s", reply.request_id, reply.error
            )
            self._rollback_and_abort(request)
            return True
        if reply.replay_start < 0:
            accepted = self._engine.scheduler.lwd_edge_prefix_ready(
                request, reply.hit_tokens
            )
        else:
            accepted = self._engine.scheduler.lwd_edge_prefix_ready(
                request, reply.hit_tokens, reply.replay_start
            )
        if accepted:
            lwd_logger.info(
                "[prefix] READY req=%s hit_tokens=%d replay_start=%d",
                reply.request_id,
                reply.hit_tokens,
                reply.replay_start,
            )
            self._engine._lwd_enqueue_request(request)
        else:
            self._rollback_and_abort(request)
        return True

    def _settle_speculative(
        self, request: Request, reply: LwdPrefixReadyNotify
    ) -> None:
        """READY for a request enqueued before it: on success the cloud has
        already truncated or refilled towards the edge's boundary, so this is
        bookkeeping; an error means the cloud never admitted the request."""
        if reply.error:
            lwd_logger.error(
                "[prefix] READY error req=%s: %s speculative=1",
                reply.request_id,
                reply.error,
            )
            self._engine._lwd_abort_internally(request)
            return
        if not self._engine.scheduler.lwd_edge_settle_prefix_hit(
            request, reply.hit_tokens
        ):
            lwd_logger.warning(
                "[prefix] late READY req=%s hit_tokens=%d: the first output "
                "already consumed the hit, cached_tokens cannot be reported",
                reply.request_id,
                reply.hit_tokens,
            )
        lwd_logger.info(
            "[prefix] READY req=%s hit_tokens=%d replay_start=%d probe_hit=%d "
            "speculative=1",
            reply.request_id,
            reply.hit_tokens,
            reply.replay_start,
            getattr(request, "lwd_speculative_hit", 0),
        )

    def _rollback_and_abort(self, request: Request) -> None:
        assert self._engine.scheduler.lwd_edge_prefix_ready(request, 0)
        self._engine._lwd_enqueue_request(request)
        self._engine._lwd_abort_internally(request)

    def prepare_abort(self, request_ids: list[str]) -> None:
        for request_id in request_ids:
            pending = self._pending.pop(request_id, None)
            if pending is None:
                continue
            request, timer = pending
            timer.cancel()
            if getattr(request, "lwd_speculative_prefix", False):
                # Already scheduled: the native abort below finds it once.
                continue
            assert self._engine.scheduler.lwd_edge_prefix_ready(request, 0)
            self._engine._lwd_enqueue_request(request)

    def shutdown(self) -> None:
        for _request, timer in self._pending.values():
            timer.cancel()
