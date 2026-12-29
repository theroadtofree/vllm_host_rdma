# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent edge-side cloud liveness state machine."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from vllm.config.lwd.topology import LwdConnectionId
from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_control.lwd_comm.lwd_restart_hooks import (
    notify_cloud_restarted,
)


@dataclass(frozen=True)
class LwdHeartbeatVerdict:
    silent_routes: frozenset[LwdConnectionId]
    silent_clouds: frozenset[int | str]
    failed_routes: frozenset[LwdConnectionId] = frozenset()
    generation: int = 0


class LwdHeartbeatMonitor:
    """Own activity and active/suspect/silent transitions off the engine.

    Both suspect and silent close admission. Only repeated unanswered PINGs
    tear down data links; two fresh frames and a minimum hold reopen a route.
    Scheduler mutations remain subscribers' responsibility on the engine.
    """

    def __init__(
        self,
        silent_s: float,
        sweep_interval_s: float = 1.0,
        *,
        teardown_on_silent: bool = True,
        probe: Callable[[LwdConnectionId], None] | None = None,
    ) -> None:
        self._silent_s = silent_s
        self._sweep_interval_s = sweep_interval_s
        self._teardown_on_silent = teardown_on_silent
        self._probe = probe
        self._lock = threading.Lock()
        self._hello_last: dict[LwdConnectionId, float] = {}
        self._business_last: dict[LwdConnectionId, float] = {}
        self._boot: dict[LwdConnectionId, str] = {}
        self._adopted: set[LwdConnectionId] = set()
        self._suspect: set[LwdConnectionId] = set()
        self._silent: set[LwdConnectionId] = set()
        self._misses: dict[LwdConnectionId, int] = {}
        self._last_ping: dict[LwdConnectionId, float] = {}
        self._recovery_first: dict[LwdConnectionId, float] = {}
        self._recovery_count: dict[LwdConnectionId, int] = {}
        self._subscribers: list[Callable[[LwdHeartbeatVerdict], None]] = []
        self._generation = 0
        self._stopped = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="lwd-edge-heartbeat", daemon=True
        )
        self._thread.start()

    def subscribe(self, callback: Callable[[LwdHeartbeatVerdict], None]) -> None:
        with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    def close(self) -> None:
        self._stopped.set()

    def _blocked_locked(self) -> set[LwdConnectionId]:
        return self._suspect | self._silent

    def _emit(self) -> None:
        with self._lock:
            self._generation += 1
            verdict = LwdHeartbeatVerdict(
                silent_routes=frozenset(self._blocked_locked()),
                silent_clouds=self._silent_clouds_locked(),
                failed_routes=frozenset(self._silent),
                generation=self._generation,
            )
            subscribers = tuple(self._subscribers)
        for callback in subscribers:
            try:
                callback(verdict)
            except Exception:
                lwd_logger.exception("[LWD] heartbeat verdict subscriber failed")

    def note_adopted(self, connection: LwdConnectionId) -> None:
        with self._lock:
            self._adopted.add(connection)
            self._hello_last.setdefault(connection, time.monotonic())

    def note_activity(
        self,
        connection: LwdConnectionId,
        *,
        heartbeat_boot_id: str | None = None,
    ) -> None:
        now = time.monotonic()
        boot_changed = False
        previous_boot = None
        with self._lock:
            if heartbeat_boot_id is not None:
                self._hello_last[connection] = now
                previous_boot = self._boot.get(connection)
                self._boot[connection] = heartbeat_boot_id
                boot_changed = (
                    previous_boot is not None and previous_boot != heartbeat_boot_id
                )
            else:
                self._business_last[connection] = now
            blocked = connection in self._blocked_locked()
            if blocked:
                self._recovery_first.setdefault(connection, now)
                self._recovery_count[connection] = (
                    self._recovery_count.get(connection, 0) + 1
                )
                if (
                    self._recovery_count[connection] >= 2
                    and now - self._recovery_first[connection] >= 2.0
                ):
                    self._suspect.discard(connection)
                    self._silent.discard(connection)
                    self._misses.pop(connection, None)
                    self._recovery_first.pop(connection, None)
                    self._recovery_count.pop(connection, None)
                    recovered = True
                else:
                    recovered = False
            else:
                recovered = False
        if recovered:
            self._emit()
            # error level: this line (or its absence after "silent after
            # ...s and 3 PINGs") is THE liveness verdict for recovery
            # forensics -- it proves cloud traffic reached the edge again.
            lwd_logger.error(
                "[edge] %s recovered after consecutive activity", connection
            )
        if boot_changed:
            with self._lock:
                self._suspect.discard(connection)
                self._silent.add(connection)
                self._recovery_first.pop(connection, None)
                self._recovery_count.pop(connection, None)
            self._emit()
            lwd_logger.error(
                "[edge] %s RESTARTED (boot_id %s -> %s)",
                connection,
                previous_boot,
                heartbeat_boot_id,
            )
            notify_cloud_restarted(
                connection.cloud_id, connection.dp_idx, "boot id changed"
            )

    def _run(self) -> None:
        while not self._stopped.wait(self._sweep_interval_s):
            self.sweep()

    def sweep(self) -> None:
        now = time.monotonic()
        teardown: list[tuple[LwdConnectionId, float]] = []
        pings: list[LwdConnectionId] = []
        with self._lock:
            for connection, last in self._last_activity_locked().items():
                idle = now - last
                if idle <= self._silent_s or connection in self._silent:
                    continue
                if connection not in self._suspect:
                    self._suspect.add(connection)
                    self._misses[connection] = 0
                    self._recovery_first.pop(connection, None)
                    self._recovery_count.pop(connection, None)
                if now - self._last_ping.get(connection, 0.0) < self._sweep_interval_s:
                    continue
                self._last_ping[connection] = now
                self._misses[connection] = self._misses.get(connection, 0) + 1
                if self._misses[connection] < 3:
                    pings.append(connection)
                    continue
                self._suspect.discard(connection)
                self._silent.add(connection)
                teardown.append((connection, idle))
        if pings or teardown:
            self._emit()
        for connection in pings:
            if self._probe is None:
                continue
            try:
                self._probe(connection)
            except Exception:
                lwd_logger.exception("[LWD] heartbeat PING failed for %s", connection)
        for connection, idle in teardown:
            lwd_logger.error(
                "[edge] %s silent after %.1fs and 3 PINGs", connection, idle
            )
            if self._teardown_on_silent:
                notify_cloud_restarted(
                    connection.cloud_id,
                    connection.dp_idx,
                    f"no cloud activity {idle:.0f}s after PING confirmation",
                )

    def forget(self, connection: LwdConnectionId) -> None:
        with self._lock:
            self._adopted.discard(connection)
            self._hello_last.pop(connection, None)
            self._business_last.pop(connection, None)
            self._boot.pop(connection, None)
            self._suspect.discard(connection)
            self._silent.discard(connection)
            self._misses.pop(connection, None)
            self._last_ping.pop(connection, None)
            self._recovery_first.pop(connection, None)
            self._recovery_count.pop(connection, None)
        self._emit()

    def frozen_silent_routes(self) -> frozenset[LwdConnectionId]:
        with self._lock:
            return frozenset(self._blocked_locked())

    def silent_routes(self, now: float | None = None) -> frozenset[LwdConnectionId]:
        now = time.monotonic() if now is None else now
        with self._lock:
            stale = {
                connection
                for connection, last in self._last_activity_locked().items()
                if now - last > self._silent_s
            }
            return frozenset(self._blocked_locked()) | stale

    def is_alive(self, connection: LwdConnectionId, now: float | None = None) -> bool:
        return connection not in self.silent_routes(now)

    def pending_silence(self, now: float | None = None) -> bool:
        """Whether a sweep right now would declare something newly silent:
        some tracked connection is past the threshold and not flagged yet.
        The same live staleness view as ``silent_routes``, as one cheap
        boolean the control-plane IO thread polls each tick to wake an
        idle engine only at the moment a verdict is due."""
        now = time.monotonic() if now is None else now
        with self._lock:
            return any(
                connection not in self._silent and now - last > self._silent_s
                for connection, last in self._last_activity_locked().items()
            )

    def silent_clouds(self) -> frozenset[int | str]:
        """Cloud-grained verdict for probe targeting."""
        with self._lock:
            return self._silent_clouds_locked()

    def boot_id(self, connection: LwdConnectionId) -> str | None:
        with self._lock:
            return self._boot.get(connection)

    def last_activity(self, connection: LwdConnectionId) -> float:
        with self._lock:
            return self._last_activity_locked().get(connection, 0.0)

    def _last_activity_locked(self) -> dict[LwdConnectionId, float]:
        activity = dict(self._hello_last)
        for connection, last in self._business_last.items():
            if last > activity.get(connection, 0.0):
                activity[connection] = last
        return activity

    def _silent_clouds_locked(self) -> frozenset[int | str]:
        per_cloud: dict[int | str, list[bool]] = {}
        for connection in self._adopted:
            per_cloud.setdefault(connection.cloud_id, []).append(
                connection in self._blocked_locked()
            )
        return frozenset(
            cloud_id for cloud_id, flags in per_cloud.items() if all(flags)
        )
