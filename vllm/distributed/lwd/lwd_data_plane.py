# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Process-wide entry point and backend registration for LWD transfers."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_observability import lwd_observability

from .lwd_transfer_future import LwdTransferFuture
from .lwd_transfer_queue import LwdBaseTransferQueue
from .lwd_types import ConnectionId, LwdChannelType, LwdTransferRequest

if TYPE_CHECKING:
    from vllm.config.lwd import LwdConfig

LwdQueueFactory = Callable[[ConnectionId, LwdChannelType, str], LwdBaseTransferQueue]
_queue_factory: LwdQueueFactory | None = None


def lwd_set_data_plane_queue_factory(factory: LwdQueueFactory) -> None:
    """Select the process backend during worker initialization."""
    global _queue_factory
    _queue_factory = factory


def lwd_init_payload_scrambler(lwd_config: LwdConfig | None) -> None:
    """Initialize transport obfuscation from the shared deployment config."""
    if lwd_config is None:
        return
    scramble = lwd_config.topology.feature_ctrl.scramble
    if not scramble.enable:
        return
    from .lwd_payload_scrambler import lwd_get_payload_scrambler

    # An unset custom_factor (None or empty) selects the scrambler's
    # built-in default constant, so a deployment aligns without any
    # configuration; only scramble.enable gates the feature.
    lwd_get_payload_scrambler(custom_factor=scramble.custom_factor or "")


class LwdDataPlane:
    """Process-wide singleton. All public methods are thread-safe."""

    _instance: LwdDataPlane | None = None
    _instance_lock = threading.Lock()

    @classmethod
    def instance(cls) -> LwdDataPlane:
        # Store on the BASE class explicitly. ``cls._instance = ...`` with a
        # subclass (the ascend platform's LwdDataPlane override) would write
        # the SUBCLASS's own __dict__ and shadow this attribute, splitting
        # the singleton: the worker would hold the subclass plane while a
        # base-class lwd_get_data_plane() call constructed a second, empty
        # plane -- a skip_seqno routed there vanished into its
        # _pending_skips, the real queue's seqno FIFO never advanced, and
        # the next submit was held forever on a deferred future.
        base = LwdDataPlane
        with base._instance_lock:
            if base._instance is None:
                base._instance = cls()
            return base._instance

    def __init__(self) -> None:
        self._queues: dict[
            tuple[ConnectionId, LwdChannelType, str], LwdBaseTransferQueue
        ] = {}
        self._pending_skips: dict[
            tuple[ConnectionId, LwdChannelType, str], set[int]
        ] = {}
        self._lock = threading.Lock()
        self._shutting_down = False
        self._closed = False
        self._failed_connections: set[ConnectionId] = set()

    def submit_send(self, request: LwdTransferRequest) -> LwdTransferFuture:
        assert request.op == "send", "submit_send requires op='send'"
        return self._submit(request)

    def submit_recv(self, request: LwdTransferRequest) -> LwdTransferFuture:
        assert request.op == "recv", "submit_recv requires op='recv'"
        return self._submit(request)

    def poll_completions(self) -> int:
        with self._lock:
            queues = list(self._queues.values())
        completed = 0
        for queue in queues:
            completed += len(queue.reap())
        return completed

    def skip_seqno(
        self,
        channel_type: LwdChannelType,
        seqno: int,
        connection_id: ConnectionId,
        op: str = "recv",
    ) -> None:
        key = (connection_id, channel_type, op)
        with self._lock:
            queue = self._queues.get(key)
            if queue is None:
                pending = self._pending_skips.setdefault(key, set())
                if seqno not in pending:
                    pending.add(seqno)
                    lwd_observability.count(
                        connection_id,
                        channel_type.name,
                        "SEND_ABORTED" if op == "send" else "RECV_ABORTED",
                        seqno,
                    )
                lwd_logger.warning(
                    "[LWD] skip_seqno deferred: FIFO missing key=%s seqno=%d",
                    key,
                    seqno,
                )
                return
        lwd_logger.info(
            "[LWD] skip_seqno dispatch: FIFO hit key=%s seqno=%d", key, seqno
        )
        queue.skip_seqno(seqno)

    def inflight_wire_events(
        self, channel_type: LwdChannelType
    ) -> list[tuple[ConnectionId, int | None, threading.Event]]:
        with self._lock:
            queues = [
                queue
                for key, queue in self._queues.items()
                if key[1] is channel_type and key[2] == "recv"
            ]
        items: list[tuple[ConnectionId, int | None, threading.Event]] = []
        for queue in queues:
            for seqno, event in queue.inflight_wire_events():
                items.append((queue.connection, seqno, event))
        return items

    def wait_up_wire(self) -> None:
        items = self.inflight_wire_events(LwdChannelType.UP)
        if not items:
            return
        deadline = time.monotonic() + 10.0
        for _, _, event in items:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not event.wait(remaining):
                break

    def reset_channel_seqno(
        self,
        connection: ConnectionId,
        channel_type: LwdChannelType,
        op: str,
    ) -> None:
        """Re-baseline one FIFO after its peer restarted."""
        key = (connection, channel_type, op)
        with self._lock:
            queue = self._queues.get(key)
            self._pending_skips.pop(key, None)
        if queue is None:
            # Benign ordering, not a lost rebase: queues are created lazily
            # on the first submit, and a fresh queue's lazy baseline adopts
            # the first seqno it sees (the _lazy_seqno_baseline design for
            # peer restarts). Stale holds cannot exist here: an aborted
            # connection failed them at queue.abort before the pop.
            lwd_logger.error(
                "[LWD] reset_channel_seqno no %s %s queue yet for %s "
                "(lazily created on first submit; fresh queue self-baselines)",
                channel_type.value,
                op,
                connection,
            )
            return
        queue.reset_peer_baseline()

    def reset_connection(self, connection: ConnectionId) -> None:
        """Reset every FIFO and lift failure isolation for an accepted session."""
        with self._lock:
            queues = [
                queue for key, queue in self._queues.items() if key[0] == connection
            ]
            for key in list(self._pending_skips):
                if key[0] == connection:
                    self._pending_skips.pop(key, None)
        for queue in queues:
            queue.reset_peer_baseline()
        with self._lock:
            self._failed_connections.discard(connection)

    def abort_connection(self, connection: ConnectionId, error: BaseException) -> None:
        with self._lock:
            self._failed_connections.add(connection)
            keys = [key for key in self._queues if key[0] == connection]
            queues = [self._queues.pop(key) for key in keys]
            for key in list(self._pending_skips):
                if key[0] == connection:
                    self._pending_skips.pop(key, None)
        for queue in queues:
            queue.abort(error)
        lwd_logger.warning(
            "[LWD] aborted data-plane connection %s: %r", connection, error
        )

    def shutdown(self, timeout: float | None = None) -> None:
        with self._lock:
            if self._shutting_down:
                return
            self._shutting_down = True
            self._closed = True
            queues = list(self._queues.values())
        try:
            for queue in queues:
                queue.shutdown(timeout=timeout)
        finally:
            with self._lock:
                self._queues.clear()
                self._pending_skips.clear()
                self._failed_connections.clear()
                self._shutting_down = False
        lwd_logger.info("[lwd-comm] service shut down")

    def _make_queue(self, request: LwdTransferRequest) -> LwdBaseTransferQueue:
        if _queue_factory is None:
            raise RuntimeError("LWD data-plane backend is not registered")
        return _queue_factory(request.connection, request.channel, request.op)

    def _submit(self, request: LwdTransferRequest) -> LwdTransferFuture:
        with self._lock:
            if self._shutting_down or self._closed:
                raise RuntimeError("lwd-comm service is shut down")
            if request.connection in self._failed_connections:
                raise RuntimeError(
                    f"lwd-comm connection {request.connection} has failed"
                )
            key = (request.connection, request.channel, request.op)
            queue = self._queues.get(key)
            if queue is None:
                queue = self._make_queue(request)
                self._queues[key] = queue
                for seqno in sorted(self._pending_skips.pop(key, ())):
                    queue.skip_seqno(seqno, count_abort=False)
        return queue.submit(request)


def lwd_get_data_plane() -> LwdDataPlane:
    return LwdDataPlane.instance()
