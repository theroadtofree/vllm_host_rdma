# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Process-lifetime LWD peer transfer counters."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any, Literal

from vllm.config.lwd.topology import LwdConnectionId

LwdChannel = Literal["UP", "DOWN"]
LwdCounterEvent = Literal[
    "SEND_POSTED",
    "SEND_DONE",
    "RECV_POSTED",
    "RECV_DONE",
    "RANGE_SENT",
    "RANGE_RECEIVED",
    "C2E_SENT",
    "C2E_RECEIVED",
    "SEND_FAILED",
    "RECV_FAILED",
    "SEND_ABORTED",
    "RECV_ABORTED",
]


@dataclass
class LwdDirectionCounters:
    send_posted_total: int = 0
    send_done_total: int = 0
    recv_posted_total: int = 0
    recv_done_total: int = 0
    range_sent_total: int = 0
    range_received_total: int = 0
    c2e_sent_total: int = 0
    c2e_received_total: int = 0
    send_failed_total: int = 0
    recv_failed_total: int = 0
    send_aborted_total: int = 0
    recv_aborted_total: int = 0
    last_data_seqno: int | None = None
    last_progress_at_ns: int = 0


_EVENT_FIELDS = {
    "SEND_POSTED": "send_posted_total",
    "SEND_DONE": "send_done_total",
    "RECV_POSTED": "recv_posted_total",
    "RECV_DONE": "recv_done_total",
    "RANGE_SENT": "range_sent_total",
    "RANGE_RECEIVED": "range_received_total",
    "C2E_SENT": "c2e_sent_total",
    "C2E_RECEIVED": "c2e_received_total",
    "SEND_FAILED": "send_failed_total",
    "RECV_FAILED": "recv_failed_total",
    "SEND_ABORTED": "send_aborted_total",
    "RECV_ABORTED": "recv_aborted_total",
}


class LwdPeerCounters:
    """Short-locked integer updates; no seqno ledger, logging or file IO."""

    def __init__(self) -> None:
        self._counters: dict[
            LwdConnectionId, dict[LwdChannel, LwdDirectionCounters]
        ] = {}
        self._lock = threading.Lock()

    def initialize(self, connections: Iterable[LwdConnectionId]) -> None:
        """Expose every configured peer, including connections without traffic."""
        with self._lock:
            for connection in connections:
                self._counters.setdefault(
                    connection,
                    {"UP": LwdDirectionCounters(), "DOWN": LwdDirectionCounters()},
                )

    def count(
        self,
        connection: LwdConnectionId,
        channel: LwdChannel,
        event: LwdCounterEvent,
        seqno: int | None = None,
    ) -> bool:
        """Update counters and report a new data seqno high watermark."""
        with self._lock:
            directions = self._counters.setdefault(
                connection,
                {"UP": LwdDirectionCounters(), "DOWN": LwdDirectionCounters()},
            )
            counters = directions[channel]
            field_name = _EVENT_FIELDS[event]
            setattr(counters, field_name, getattr(counters, field_name) + 1)
            counters.last_progress_at_ns = time.monotonic_ns()
            advanced = (
                event
                in {
                    "SEND_POSTED",
                    "RECV_POSTED",
                    "SEND_DONE",
                    "RECV_DONE",
                    "SEND_FAILED",
                    "RECV_FAILED",
                    "SEND_ABORTED",
                    "RECV_ABORTED",
                }
                and seqno is not None
                and (
                    counters.last_data_seqno is None or seqno > counters.last_data_seqno
                )
            )
            if advanced:
                counters.last_data_seqno = seqno
            return advanced

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "connection": asdict(connection),
                    "channel": channel,
                    **asdict(counters),
                }
                for connection, directions in self._counters.items()
                for channel, counters in directions.items()
            ]

    def clear(self) -> None:
        with self._lock:
            self._counters.clear()
