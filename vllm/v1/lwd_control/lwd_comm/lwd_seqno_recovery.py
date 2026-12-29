# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Thread-safe control-seqno reordering and bounded interval recovery."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from vllm.config.lwd import LwdConnectionId
from vllm.lwd_logger import lwd_logger

LWD_MAX_CONTROL_GAP = 256
_LWD_MAX_DISCARD_FAILURES = 5
_LWD_MAX_QUERY_FAILURES = 1
_LWD_DISCARD_RETRY_BASE_S = 0.5
_LWD_DISCARD_RETRY_MAX_S = 4.0


class _LwdRecoveryPhase(Enum):
    GAP_WAIT = auto()
    QUERYING = auto()
    QUERY_RETRY = auto()
    DISCARD_RETRY = auto()


@dataclass
class _LwdControlStream:
    epoch: int = 0
    next_seqno: int = 0
    pending: dict[int, Any] = field(default_factory=dict)
    query_start: int | None = None
    query_end: int | None = None
    deadline: float | None = None
    phase: _LwdRecoveryPhase = _LwdRecoveryPhase.GAP_WAIT
    query_failures: int = 0
    discard_failures: int = 0


@dataclass(frozen=True)
class LwdDiscardResult:
    """Seqnos actually discarded and controls released by one interval commit."""

    discarded: list[int] = field(default_factory=list)
    ready: list[Any] = field(default_factory=list)


class LwdSeqnoRecovery:
    """Recover a whole observed hole without waiting once per missing seqno.

    The watchdog only sends metadata queries and schedules an engine-side
    forced discard. The engine remains the sole writer of scheduler state.
    """

    def __init__(
        self,
        channel: str,
        send_query: Callable[[LwdConnectionId, int, int, int], None],
        discard: Callable[[LwdConnectionId, int, int, int, str], None],
        reset: Callable[[LwdConnectionId, str], None],
        *,
        gap_timeout_s: float = 5.0,
        query_timeout_s: float = 10.0,
        max_pending: int = 256,
    ) -> None:
        self._channel = channel
        self._send_query = send_query
        self._discard = discard
        self._reset = reset
        self._gap_timeout_s = gap_timeout_s
        self._query_timeout_s = query_timeout_s
        self._max_pending = max_pending
        self._streams: dict[LwdConnectionId, _LwdControlStream] = {}
        self._cond = threading.Condition()
        self._stopped = False
        self._thread = threading.Thread(
            target=self._watchdog, name=f"lwd-{channel}-control-timeout", daemon=True
        )
        self._thread.start()

    @property
    def pending(self) -> bool:
        with self._cond:
            return any(stream.pending for stream in self._streams.values())

    def accept(
        self, connection: LwdConnectionId, seqno: int, payload: Any
    ) -> list[Any]:
        """Return controls now safe to schedule; never execute a future batch."""
        ready: list[Any] = []
        reset_reason: str | None = None
        with self._cond:
            stream = self._streams.setdefault(connection, _LwdControlStream())
            if seqno < stream.next_seqno:
                return ready
            if seqno > stream.next_seqno:
                if seqno - stream.next_seqno > LWD_MAX_CONTROL_GAP:
                    reset_reason = "control gap limit exceeded"
                else:
                    stream.pending.setdefault(seqno, payload)
                    if len(stream.pending) > self._max_pending:
                        reset_reason = "pending control limit exceeded"
                    elif stream.query_start is None:
                        stream.query_start = stream.next_seqno
                        stream.query_end = seqno
                        stream.deadline = time.monotonic() + self._gap_timeout_s
                        stream.phase = _LwdRecoveryPhase.GAP_WAIT
                        self._cond.notify_all()
                    elif stream.phase is _LwdRecoveryPhase.GAP_WAIT:
                        stream.query_end = min(stream.pending)
            else:
                ready = [payload]
                stream.next_seqno += 1
                while stream.next_seqno in stream.pending:
                    ready.append(stream.pending.pop(stream.next_seqno))
                    stream.next_seqno += 1
                self._rearm_locked(stream)
        if reset_reason is not None:
            self._reset_async(connection, reset_reason)
        return ready

    def valid_response(
        self, connection: LwdConnectionId, epoch: int, start: int, end: int
    ) -> bool:
        """Accept only the response for the currently outstanding interval."""
        with self._cond:
            stream = self._streams.get(connection)
            return bool(
                stream is not None
                and stream.epoch == epoch
                and stream.phase
                in (_LwdRecoveryPhase.QUERYING, _LwdRecoveryPhase.QUERY_RETRY)
                and stream.query_start == start
                and stream.query_end == end
                and stream.next_seqno == start
            )

    def discard_range(
        self, connection: LwdConnectionId, start: int, end: int, epoch: int
    ) -> LwdDiscardResult:
        """Commit every still-missing seqno in [start, end) atomically."""
        result = LwdDiscardResult()
        reset_reason: str | None = None
        with self._cond:
            stream = self._streams.get(connection)
            if (
                stream is None
                or epoch != stream.epoch
                or start != stream.next_seqno
                or end <= start
            ):
                return result
            if end - start > LWD_MAX_CONTROL_GAP:
                reset_reason = "discard interval limit exceeded"
            else:
                while stream.next_seqno < end:
                    seqno = stream.next_seqno
                    pending = stream.pending.pop(seqno, None)
                    if pending is None:
                        result.discarded.append(seqno)
                    else:
                        result.ready.append(pending)
                    stream.next_seqno += 1
                while stream.next_seqno in stream.pending:
                    result.ready.append(stream.pending.pop(stream.next_seqno))
                    stream.next_seqno += 1
                self._rearm_locked(stream)
        if reset_reason is not None:
            self._reset_async(connection, reset_reason)
        return result

    def reset(self, connection: LwdConnectionId) -> None:
        with self._cond:
            stream = self._streams.setdefault(connection, _LwdControlStream())
            stream.epoch += 1
            stream.next_seqno = 0
            stream.pending.clear()
            stream.query_start = None
            stream.query_end = None
            stream.deadline = None
            stream.phase = _LwdRecoveryPhase.GAP_WAIT
            stream.query_failures = 0
            stream.discard_failures = 0

    def forget(self, connection: LwdConnectionId) -> None:
        """Drop all recovery state for a connection that is being removed.

        Unlike ``reset()`` this does not advance the stream epoch: the next
        incarnation is a new connection lifecycle and starts from a fresh
        epoch-0 stream, matching a restarted peer whose seqnos restart at zero.
        """
        with self._cond:
            if self._streams.pop(connection, None) is not None:
                self._cond.notify_all()

    def _rearm_locked(self, stream: _LwdControlStream) -> None:
        stream.query_start = None
        stream.query_end = None
        stream.deadline = None
        stream.phase = _LwdRecoveryPhase.GAP_WAIT
        stream.query_failures = 0
        stream.discard_failures = 0
        if stream.pending:
            stream.query_start = stream.next_seqno
            stream.query_end = min(stream.pending)
            stream.deadline = time.monotonic() + self._gap_timeout_s
        self._cond.notify_all()

    def _reset_async(self, connection: LwdConnectionId, reason: str) -> None:
        try:
            self._reset(connection, reason)
        except Exception:
            lwd_logger.exception("[LWD] %s control reset failed", self._channel)

    def _query_failed(
        self,
        connection: LwdConnectionId,
        epoch: int,
        start: int,
        end: int,
        reason: str,
    ) -> None:
        should_discard = False
        with self._cond:
            stream = self._streams.get(connection)
            if (
                stream is None
                or stream.epoch != epoch
                or stream.query_start != start
                or stream.query_end != end
                or stream.phase
                not in (_LwdRecoveryPhase.QUERYING, _LwdRecoveryPhase.QUERY_RETRY)
            ):
                return
            stream.query_failures += 1
            if stream.query_failures >= _LWD_MAX_QUERY_FAILURES:
                should_discard = True
                stream.phase = _LwdRecoveryPhase.DISCARD_RETRY
                stream.deadline = None
            else:
                retry_s = min(
                    _LWD_DISCARD_RETRY_BASE_S * 2 ** (stream.query_failures - 1),
                    _LWD_DISCARD_RETRY_MAX_S,
                )
                stream.phase = _LwdRecoveryPhase.QUERY_RETRY
                stream.deadline = time.monotonic() + retry_s
                self._cond.notify_all()
        if should_discard:
            self._force_discard(connection, epoch, start, end, reason)

    def _force_discard(
        self,
        connection: LwdConnectionId,
        epoch: int,
        start: int,
        end: int,
        reason: str,
    ) -> None:
        try:
            self._discard(connection, epoch, start, end, reason)
        except Exception:
            lwd_logger.exception(
                "[LWD] %s forced discard scheduling failed", self._channel
            )
            should_reset = False
            with self._cond:
                stream = self._streams.get(connection)
                if (
                    stream is not None
                    and stream.epoch == epoch
                    and stream.query_start == start
                    and stream.query_end == end
                ):
                    stream.discard_failures += 1
                    if stream.discard_failures >= _LWD_MAX_DISCARD_FAILURES:
                        should_reset = True
                    else:
                        retry_s = min(
                            _LWD_DISCARD_RETRY_BASE_S
                            * 2 ** (stream.discard_failures - 1),
                            _LWD_DISCARD_RETRY_MAX_S,
                        )
                        stream.phase = _LwdRecoveryPhase.DISCARD_RETRY
                        stream.deadline = time.monotonic() + retry_s
                        self._cond.notify_all()
            if should_reset:
                self._reset_async(
                    connection, "forced discard scheduling repeatedly failed"
                )
            return
        with self._cond:
            stream = self._streams.get(connection)
            if (
                stream is not None
                and stream.epoch == epoch
                and stream.query_start == start
                and stream.query_end == end
            ):
                # The engine owns the next transition once it accepts the command.
                stream.phase = _LwdRecoveryPhase.DISCARD_RETRY
                stream.deadline = None

    def _watchdog(self) -> None:
        while not self._stopped:
            actions: list[tuple[LwdConnectionId, int, int, int, str | None]] = []
            with self._cond:
                if not self._streams:
                    self._cond.wait(timeout=0.5)
                    continue
                now = time.monotonic()
                nearest = now + 0.5
                for connection, stream in tuple(self._streams.items()):
                    if (
                        stream.deadline is None
                        or stream.query_start is None
                        or stream.query_end is None
                    ):
                        continue
                    nearest = min(nearest, stream.deadline)
                    if stream.deadline > now:
                        continue
                    start, end = stream.query_start, stream.query_end
                    if stream.phase is _LwdRecoveryPhase.QUERYING:
                        stream.deadline = None
                        actions.append(
                            (
                                connection,
                                stream.epoch,
                                start,
                                end,
                                "metadata query timeout",
                            )
                        )
                        continue
                    if stream.phase is _LwdRecoveryPhase.QUERY_RETRY:
                        stream.phase = _LwdRecoveryPhase.QUERYING
                        stream.deadline = now + self._query_timeout_s
                        actions.append((connection, stream.epoch, start, end, None))
                        continue
                    if stream.phase is _LwdRecoveryPhase.DISCARD_RETRY:
                        stream.deadline = None
                        actions.append(
                            (
                                connection,
                                stream.epoch,
                                start,
                                end,
                                "discard scheduling retry",
                            )
                        )
                        continue
                    stream.phase = _LwdRecoveryPhase.QUERYING
                    stream.deadline = now + self._query_timeout_s
                    actions.append((connection, stream.epoch, start, end, None))
                if not actions:
                    self._cond.wait(timeout=max(0.01, nearest - now))
            for connection, epoch, start, end, failure in actions:
                if failure == "metadata query timeout":
                    self._query_failed(connection, epoch, start, end, failure)
                    continue
                if failure is not None:
                    lwd_logger.error(
                        "[LWD] %s forcing local discard conn=%s epoch=%d "
                        "range=[%d,%d) reason=%s",
                        self._channel,
                        connection,
                        epoch,
                        start,
                        end,
                        failure,
                    )
                    self._force_discard(connection, epoch, start, end, failure)
                    continue
                try:
                    self._send_query(connection, epoch, start, end)
                except Exception as exc:
                    lwd_logger.exception("[LWD] %s seqno query failed", self._channel)
                    self._query_failed(
                        connection,
                        epoch,
                        start,
                        end,
                        f"metadata query send failed: {exc!r}",
                    )

    def close(self) -> None:
        with self._cond:
            self._stopped = True
            self._streams.clear()
            self._cond.notify_all()
