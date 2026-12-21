# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in LWD peer counters and last-process-state diagnostics."""

from __future__ import annotations

import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from types import TracebackType
from typing import Any

from vllm.config.lwd import LwdConnectionId, LwdObservabilityConfig
from vllm.config.lwd.topology import LwdDPConnection
from vllm.lwd_logger import lwd_file_logger, lwd_logger
from vllm.v1.lwd_observability.counters import (
    LwdChannel,
    LwdCounterEvent,
    LwdPeerCounters,
)


class LwdObservability:
    """No-op unless explicitly enabled in the LWD topology."""

    def __init__(self) -> None:
        self._enabled = False
        self._config: LwdObservabilityConfig | None = None
        self._role = "unknown"
        self._instance_id = -1
        self._session_id = ""
        self._session_started_wall_time_ns = 0
        self._startup_timeout_s = 1800.0
        self._worker_rank: int | None = None
        self._dp_indices: list[int] = []
        self._expected_worker_ranks: list[int] = []
        self._local_endpoints: list[dict[str, Any]] = []
        self._peer_endpoints: list[dict[str, Any]] = []
        self._counters = LwdPeerCounters()
        self._thread_states: dict[str, dict[str, Any]] = {}
        self._thread_states_lock = threading.Lock()
        self._requested_incidents: queue.Queue[str] = queue.Queue()
        self._state_dirty = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._watchdog_enabled = True
        self._watchdog_process: subprocess.Popen | None = None
        self._stop = threading.Event()
        self._stopping = False
        self._snapshot_dir: Path | None = None
        self._error_reported = False
        self._previous_excepthook: (
            Callable[[type[BaseException], BaseException, TracebackType | None], Any]
            | None
        ) = None
        self._previous_threading_excepthook: Any = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def configure(
        self,
        config: LwdObservabilityConfig,
        *,
        role: str,
        instance_id: int,
        connections: tuple[LwdDPConnection, ...] = (),
        worker_rank: int | None = None,
        startup_timeout_s: float = 1800.0,
        watchdog_enabled: bool = True,
    ) -> None:
        self.shutdown()
        self._config = config
        self._role = role
        self._instance_id = instance_id
        self._session_id = uuid.uuid4().hex
        self._session_started_wall_time_ns = time.time_ns()
        self._startup_timeout_s = startup_timeout_s
        self._worker_rank = worker_rank
        self._watchdog_enabled = watchdog_enabled
        self._dp_indices = sorted(
            {connection.connection_id.dp_idx for connection in connections}
        )
        self._stop = threading.Event()
        self._stopping = False
        self._local_endpoints, self._peer_endpoints = self._build_endpoints(
            connections, role, instance_id, worker_rank
        )
        self._expected_worker_ranks = self._expected_workers(connections, role)
        if not watchdog_enabled:
            self._local_endpoints = []
        if not config.enabled:
            return
        process_dir = (
            Path(config.snapshot_directory) / f"{role}-{instance_id}-{os.getpid()}"
        )
        try:
            process_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            lwd_logger.error(
                "[LWD][obs] cannot create snapshot directory %s: %s",
                process_dir,
                exc,
            )
            return
        self._snapshot_dir = process_dir
        self._enabled = True
        self._counters.initialize(
            connection.connection_id for connection in connections
        )
        self._install_exception_hooks()
        self._write_last_state()
        self._start_watchdog()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name=f"lwd-obs-monitor-{os.getpid()}",
            daemon=True,
        )
        self._monitor_thread.start()
        lwd_file_logger.info(
            "[LWD][obs] counter and last-state diagnostics enabled; snapshot_dir=%s",
            process_dir,
        )

    def _expected_workers(
        self, connections: tuple[LwdDPConnection, ...], role: str
    ) -> list[int]:
        ranks: set[int] = set()
        for connection in connections:
            local_dp = connection.edge if role == "edge" else connection.cloud
            count = len(local_dp.ranks) if local_dp.ranks else local_dp.worker_count
            ranks.update(range(max(1, count)))
        return sorted(ranks)

    def _build_endpoints(
        self,
        connections: tuple[LwdDPConnection, ...],
        role: str,
        instance_id: int,
        worker_rank: int | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        assert self._config is not None
        local: list[dict[str, Any]] = []
        peers: list[dict[str, Any]] = []
        seen_local: set[tuple[str, int]] = set()
        for connection in connections:
            local_dp = connection.edge if role == "edge" else connection.cloud
            peer_dp = connection.cloud if role == "edge" else connection.edge
            peer_role = "cloud" if role == "edge" else "edge"
            peer_instance = (
                connection.connection_id.cloud_id
                if role == "edge"
                else connection.connection_id.edge_id
            )
            local_dp = connection.edge if role == "edge" else connection.cloud
            peer_dp = connection.cloud if role == "edge" else connection.edge
            peer_role = "cloud" if role == "edge" else "edge"
            peer_instance = (
                connection.connection_id.cloud_id
                if role == "edge"
                else connection.connection_id.edge_id
            )
            candidates = [
                (role, instance_id, local_dp, worker_rank, local, seen_local),
                (peer_role, peer_instance, peer_dp, None, peers, set()),
            ]
            for endpoint_role, endpoint_id, dp, rank, destination, seen in candidates:
                endpoint = self._endpoint(
                    endpoint_role, endpoint_id, connection, dp, rank
                )
                if endpoint is None:
                    continue
                identity = (endpoint["host"], endpoint["port"])
                if destination is local and identity in seen_local:
                    continue
                if destination is local:
                    seen_local.add(identity)
                if destination is peers and any(
                    item == endpoint for item in destination
                ):
                    continue
                destination.append(endpoint)
        return local, peers

    def _endpoint(
        self,
        role: str,
        instance_id: int,
        connection: LwdDPConnection,
        dp: Any,
        worker_rank: int | None,
    ) -> dict[str, Any] | None:
        assert self._config is not None
        if dp.peer_state_port is not None:
            port = dp.peer_state_port + (
                0
                if worker_rank is None
                else self._config.peer_state_port_stride * (worker_rank + 1)
            )
        elif dp.ctrl_port is not None:
            rank_offset = 1 if worker_rank is None else worker_rank + 2
            port = dp.ctrl_port + self._config.peer_state_port_stride * rank_offset
        else:
            return None
        if not 1 <= port <= 65535:
            lwd_logger.warning(
                "[LWD][obs] invalid peer-state port %s for %s",
                port,
                connection.connection_id,
            )
            return None
        return {
            "role": role,
            "instance_id": instance_id,
            "connection": asdict(connection.connection_id),
            "worker_rank": worker_rank,
            "host": dp.addr,
            "port": port,
        }

    def count(
        self,
        connection: LwdConnectionId,
        channel: LwdChannel,
        event: LwdCounterEvent,
        seqno: int | None = None,
    ) -> None:
        if not self._enabled:
            return
        try:
            if self._counters.count(connection, channel, event, seqno):
                self._state_dirty.set()
        except Exception as exc:
            self._report_error(connection, exc)

    def heartbeat(
        self, component: str, *, progress: bool = False, state: str = ""
    ) -> None:
        """Record liveness without touching files or the counter lock."""
        if not self._enabled:
            return
        now_ns = time.monotonic_ns()
        with self._thread_states_lock:
            record = self._thread_states.setdefault(component, {})
            record["last_heartbeat_at_ns"] = now_ns
            if progress:
                record["last_progress_at_ns"] = now_ns
            if state:
                record["state"] = state

    def request_snapshot(self, reason: str) -> None:
        """Queue fatal evidence for the monitor; safe for worker callbacks."""
        if self._enabled:
            self._requested_incidents.put_nowait(reason)

    def _install_exception_hooks(self) -> None:
        self._previous_excepthook = sys.excepthook
        sys.excepthook = self._handle_excepthook
        if hasattr(threading, "excepthook"):
            self._previous_threading_excepthook = threading.excepthook
            threading.excepthook = self._handle_threading_excepthook

    def _handle_excepthook(self, exc_type, exc_value, exc_traceback) -> None:
        try:
            reason = f"UNHANDLED_EXCEPTION {exc_type.__name__}: {exc_value}"
            self.snapshot(reason[:1000])
        finally:
            if self._previous_excepthook is not None:
                self._previous_excepthook(exc_type, exc_value, exc_traceback)

    def _handle_threading_excepthook(self, args) -> None:
        try:
            thread_name = args.thread.name if args.thread is not None else "unknown"
            reason = (
                f"UNHANDLED_THREAD_EXCEPTION thread={thread_name} "
                f"{args.exc_type.__name__}: {args.exc_value}"
            )
            self.snapshot(reason[:1000])
        finally:
            if self._previous_threading_excepthook is not None:
                self._previous_threading_excepthook(args)

    def snapshot(self, reason: str) -> Path | None:
        """Write an incident on a controlled fatal path or process shutdown."""
        if not self._enabled or self._snapshot_dir is None:
            return None
        wall_time_ns = time.time_ns()
        payload = self._payload("DIAGNOSTIC_SNAPSHOT", reason, wall_time_ns)
        destination = self._snapshot_dir / f"incident-{wall_time_ns}.json"
        if not self._write_json(destination, payload):
            return None
        lwd_logger.warning(
            "[LWD][obs] diagnostic snapshot=%s reason=%s", destination, reason
        )
        return destination

    def _start_watchdog(self) -> None:
        if not self._watchdog_enabled:
            return
        assert self._snapshot_dir is not None
        script = (
            Path(__file__).resolve().parents[3]
            / "tools"
            / "lwd_observability"
            / "watchdog.py"
        )
        command = [
            sys.executable,
            str(script),
            "--state",
            str(self._snapshot_dir / "last_state.json"),
            "--watch",
            "--watch-dir",
            str(self._snapshot_dir),
            "--startup-timeout-s",
            str(self._startup_timeout_s),
        ]
        try:
            with (self._snapshot_dir / "watchdog.log").open(
                "a", encoding="utf-8"
            ) as output:
                self._watchdog_process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as exc:
            lwd_logger.error("[LWD][obs] failed to start watchdog: %s", exc)
            return
        lwd_file_logger.info(
            "[LWD][obs] watchdog started pid=%d", self._watchdog_process.pid
        )

    def _stop_watchdog(self) -> None:
        process = self._watchdog_process
        self._watchdog_process = None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2.0)

    def shutdown(self) -> None:
        self._stopping = True
        if self._enabled:
            self._stop.set()
            if self._monitor_thread is not None:
                self._monitor_thread.join(timeout=2.0)
            self._monitor_thread = None
            self.snapshot("PROCESS_SHUTDOWN")
            self._write_last_state(process_state="stopped")
        self._stop_watchdog()
        self._enabled = False
        if sys.excepthook == self._handle_excepthook:
            sys.excepthook = self._previous_excepthook or sys.__excepthook__
        if hasattr(threading, "excepthook") and (
            threading.excepthook == self._handle_threading_excepthook
        ):
            threading.excepthook = self._previous_threading_excepthook
        self._previous_excepthook = None
        self._previous_threading_excepthook = None
        self._counters.clear()
        self._state_dirty.clear()
        self._snapshot_dir = None

    def _payload(
        self,
        event: str,
        reason: str,
        wall_time_ns: int,
        *,
        process_state: str = "running",
    ) -> dict[str, Any]:
        with self._thread_states_lock:
            threads = {
                component: dict(state)
                for component, state in self._thread_states.items()
            }
        return {
            "schema_version": 1,
            "event": event,
            "reason": reason,
            "snapshot_status": "complete",
            "process_state": process_state,
            "session_id": self._session_id,
            "session_started_wall_time_ns": self._session_started_wall_time_ns,
            "startup_timeout_s": self._startup_timeout_s,
            "hang_timeout_s": self._config.hang_timeout_s if self._config else 600.0,
            "peer_state_timeout_s": (
                self._config.peer_state_timeout_s if self._config else 2.0
            ),
            "py_spy_enabled": self._config.py_spy_enabled if self._config else False,
            "py_spy_timeout_s": self._config.py_spy_timeout_s if self._config else 10.0,
            "local_endpoints": self._local_endpoints,
            "peer_endpoints": self._peer_endpoints,
            "wall_time_ns": wall_time_ns,
            "monotonic_time_ns": time.monotonic_ns(),
            "role": self._role,
            "instance_id": self._instance_id,
            "worker_rank": self._worker_rank,
            "dp_indices": self._dp_indices,
            "expected_worker_ranks": self._expected_worker_ranks,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "threads": threads,
            "counters": self._counters.snapshot(),
        }

    def _write_json(self, destination: Path, payload: dict[str, Any]) -> bool:
        temporary = destination.with_suffix(".tmp")
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(destination)
        except OSError as exc:
            lwd_logger.error(
                "[LWD][obs] failed to write state %s: %s", destination, exc
            )
            return False
        return True

    def _write_last_state(self, process_state: str = "running") -> None:
        if self._stopping:
            process_state = "stopped"
        if not self._enabled or self._snapshot_dir is None:
            return
        payload = self._payload(
            "LAST_STATE",
            "periodic" if process_state == "running" else "PROCESS_SHUTDOWN",
            time.time_ns(),
            process_state=process_state,
        )
        self._write_json(self._snapshot_dir / "last_state.json", payload)

    def _report_error(self, connection: LwdConnectionId, error: Exception) -> None:
        if not self._error_reported:
            self._error_reported = True
            lwd_logger.error(
                "[LWD][obs] counter update failed for %s: %r", connection, error
            )

    def _monitor_loop(self) -> None:
        assert self._config is not None
        next_keepalive_at = time.monotonic() + self._config.state_interval_s
        while not self._stop.wait(1.0):
            try:
                while True:
                    try:
                        reason = self._requested_incidents.get_nowait()
                    except queue.Empty:
                        break
                    self.snapshot(reason)
                if self._state_dirty.is_set():
                    self._state_dirty.clear()
                    self._write_last_state()
                now = time.monotonic()
                if now >= next_keepalive_at:
                    self._write_last_state()
                    next_keepalive_at = now + self._config.state_interval_s
                if (
                    self._watchdog_process is not None
                    and self._watchdog_process.poll() is not None
                ):
                    self._watchdog_process = None
            except Exception as exc:
                lwd_logger.error("[LWD][obs] state monitor failed: %r", exc)


lwd_observability = LwdObservability()
