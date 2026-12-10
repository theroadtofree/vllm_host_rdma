# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only watchdog for a persisted LWD last-state snapshot."""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import math
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
MAX_STATE_BYTES = 2 * 1024 * 1024
PEER_STATE_PATH = "/lwd/observability/v1/last_state"
DEFAULT_PEER_STATE_TIMEOUT_S = 2.0
STALE_STATE_NOTE = (
    "This is the last successfully persisted state, not the instant crash state."
)

logger = logging.getLogger(__name__)


class StateError(ValueError):
    """A last-state file is missing or does not have the expected schema."""


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise StateError(f"{label} must be an object")
    return value


def _wall_time_ns(state: dict[str, Any]) -> int:
    value = state.get("wall_time_ns")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise StateError("wall_time_ns must be a non-negative integer")
    return value


def _positive_timeout(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise StateError(f"{label} must be a positive finite number")
    return float(value)


def _validate_endpoint(
    endpoint: Any, *, allow_port_zero: bool = False
) -> dict[str, Any]:
    endpoint = _mapping(endpoint, "peer endpoint")
    if not isinstance(endpoint.get("role"), str) or not endpoint["role"]:
        raise StateError("peer endpoint role must be a non-empty string")
    instance_id = endpoint.get("instance_id")
    if isinstance(instance_id, bool) or not isinstance(instance_id, int):
        raise StateError("peer endpoint instance_id must be an integer")
    worker_rank = endpoint.get("worker_rank")
    if worker_rank is not None and (
        isinstance(worker_rank, bool)
        or not isinstance(worker_rank, int)
        or worker_rank < 0
    ):
        raise StateError("peer endpoint worker_rank must be null or a non-negative int")
    connection = _mapping(endpoint.get("connection"), "peer endpoint connection")
    for field in ("edge_id", "cloud_id", "dp_idx"):
        value = connection.get(field)
        if isinstance(value, bool) or not isinstance(value, int):
            raise StateError(f"peer endpoint connection {field} must be an integer")
    if not isinstance(endpoint.get("host"), str) or not endpoint["host"]:
        raise StateError("peer endpoint host must be a non-empty string")
    port = endpoint.get("port")
    minimum_port = 0 if allow_port_zero else 1
    if (
        isinstance(port, bool)
        or not isinstance(port, int)
        or not minimum_port <= port <= 65535
    ):
        raise StateError("peer endpoint port is invalid")
    return endpoint


class _PeerStateHandler(BaseHTTPRequestHandler):
    def __init__(
        self,
        *args: Any,
        state_path: Path,
        allowed_hosts: frozenset[str],
        **kwargs: Any,
    ) -> None:
        self._state_path = state_path
        self._allowed_hosts = allowed_hosts
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        if self._allowed_hosts and self.client_address[0] not in self._allowed_hosts:
            self.send_error(403)
            return
        if self.path != PEER_STATE_PATH:
            self.send_error(404)
            return
        try:
            with self._state_path.open("rb") as stream:
                payload = stream.read(MAX_STATE_BYTES + 1)
        except OSError:
            self.send_error(404)
            return
        if len(payload) > MAX_STATE_BYTES:
            self.send_error(413, "last state exceeds 2 MiB")
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("[LWD][obs] peer-state HTTP: %s", format % args)


class PeerStateServer:
    """Serve one state file on each distinct local endpoint."""

    def __init__(
        self,
        state_path: str | Path,
        endpoints: Sequence[Mapping[str, Any]],
        allowed_hosts: frozenset[str] = frozenset(),
    ) -> None:
        self._state_path = Path(state_path)
        self._endpoints = endpoints
        self._allowed_hosts = allowed_hosts
        self._servers: list[ThreadingHTTPServer] = []
        self._threads: list[threading.Thread] = []
        self._bound_endpoints: list[dict[str, Any]] = []
        self._started = False

    @property
    def bound_endpoints(self) -> list[dict[str, Any]]:
        return [dict(endpoint) for endpoint in self._bound_endpoints]

    @property
    def bound_addresses(self) -> list[tuple[str, int]]:
        return [
            (endpoint["host"], endpoint["port"]) for endpoint in self._bound_endpoints
        ]

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        seen: set[tuple[str, int]] = set()
        for endpoint in self._endpoints:
            try:
                endpoint = _validate_endpoint(endpoint, allow_port_zero=True)
            except StateError as exc:
                logger.error("[LWD][obs] invalid local peer-state endpoint: %s", exc)
                continue
            address = (endpoint["host"], endpoint["port"])
            if address in seen:
                continue
            seen.add(address)
            handler = partial(
                _PeerStateHandler,
                state_path=self._state_path,
                allowed_hosts=self._allowed_hosts,
            )
            try:
                server = ThreadingHTTPServer(address, handler)
            except OSError as exc:
                logger.error(
                    "[LWD][obs] cannot bind peer-state endpoint %s:%s: %s",
                    endpoint["host"],
                    endpoint["port"],
                    exc,
                )
                continue
            server.daemon_threads = True
            thread = threading.Thread(
                target=server.serve_forever,
                name=f"lwd-peer-state-{endpoint['host']}:{server.server_port}",
                daemon=True,
            )
            self._servers.append(server)
            self._threads.append(thread)
            bound_endpoint = dict(endpoint)
            bound_endpoint["port"] = server.server_port
            self._bound_endpoints.append(bound_endpoint)
            thread.start()

    def close(self) -> None:
        for server in self._servers:
            server.shutdown()
            server.server_close()
        for thread in self._threads:
            thread.join()
        self._servers.clear()
        self._threads.clear()
        self._bound_endpoints.clear()

    def __enter__(self) -> PeerStateServer:
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def fetch_peer_state(endpoint: Mapping[str, Any], timeout_s: float) -> dict[str, Any]:
    """Fetch and identity-check one peer's current last-state snapshot."""
    endpoint = _validate_endpoint(endpoint)
    timeout_s = _positive_timeout(timeout_s, "peer state timeout")
    host = endpoint["host"]
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    request = urllib.request.Request(
        f"http://{host}:{endpoint['port']}{PEER_STATE_PATH}", method="GET"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) > MAX_STATE_BYTES:
                raise StateError("peer state exceeds 2 MiB")
            payload = response.read(MAX_STATE_BYTES + 1)
    except StateError:
        raise
    except (OSError, UnicodeError, ValueError, http.client.HTTPException) as exc:
        raise StateError(f"cannot fetch peer state: {exc}") from exc
    if len(payload) > MAX_STATE_BYTES:
        raise StateError("peer state exceeds 2 MiB")
    try:
        state = json.loads(payload.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise StateError(f"cannot decode peer state: {exc}") from exc
    state = _mapping(state, "peer state")
    if state.get("schema_version") != SCHEMA_VERSION:
        raise StateError("peer state has an unsupported schema")
    session_id = state.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise StateError("peer state session_id must be a non-empty string")
    for field in ("role", "instance_id", "worker_rank"):
        value = state.get(field)
        if value != endpoint[field] or (field != "role" and isinstance(value, bool)):
            raise StateError(f"peer state {field} does not match its endpoint")
    dp_indices = state.get("dp_indices")
    expected_dp = endpoint["connection"]["dp_idx"]
    if (
        not isinstance(dp_indices, list)
        or any(isinstance(dp, bool) or not isinstance(dp, int) for dp in dp_indices)
        or expected_dp not in dp_indices
    ):
        raise StateError("peer state dp_indices does not match its endpoint")
    return state


def _endpoint_identity(endpoint: Mapping[str, Any]) -> tuple[Any, ...]:
    connection = endpoint["connection"]
    return (
        endpoint["role"],
        endpoint["instance_id"],
        connection["dp_idx"],
        endpoint["worker_rank"],
        endpoint["host"],
        endpoint["port"],
    )


def collect_peer_states(
    endpoints: Sequence[Mapping[str, Any]],
    timeout_s: float,
    max_workers: int = 8,
    known_sessions: Mapping[tuple[Any, ...], str] | None = None,
) -> list[dict[str, Any]]:
    """Collect every peer independently, preserving endpoint order."""
    if (
        isinstance(max_workers, bool)
        or not isinstance(max_workers, int)
        or max_workers < 1
    ):
        raise ValueError("max_workers must be a positive integer")
    if not endpoints:
        return []

    def collect(endpoint: Mapping[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {"collected_at_ns": time.time_ns()}
        try:
            result["endpoint"] = dict(endpoint)
            result["state"] = fetch_peer_state(endpoint, timeout_s)
            session_id = result["state"]["session_id"]
            result["session_id"] = session_id
            previous = (
                known_sessions.get(_endpoint_identity(endpoint))
                if known_sessions
                else None
            )
            if previous is None:
                result["session_status"] = "untracked"
            elif previous != session_id:
                result["session_status"] = "changed"
                result["previous_session_id"] = previous
                result["collection_status"] = "session_changed"
            else:
                result["session_status"] = "stable"
            result.setdefault("collection_status", "ok")
        except Exception as exc:
            result["collection_status"] = "error"
            result["error"] = str(exc)
        result["collected_at_ns"] = time.time_ns()
        return result

    with ThreadPoolExecutor(
        max_workers=min(max_workers, len(endpoints)),
        thread_name_prefix="lwd-peer-state",
    ) as executor:
        return list(executor.map(collect, endpoints))


def _session_history_path(state: Mapping[str, Any], output_dir: Path) -> Path:
    dp = "-".join(str(dp) for dp in state.get("dp_indices", [])) or "unknown"
    worker = state.get("worker_rank")
    worker_label = "engine" if worker is None else str(worker)
    return (
        output_dir.parent
        / f"{state.get('role', 'unknown')}-{state.get('instance_id', 'unknown')}"
        / f"peer-sessions-dp{dp}-worker{worker_label}.json"
    )


def _read_session_history(
    state: Mapping[str, Any], output_dir: Path
) -> list[dict[str, Any]]:
    path = _session_history_path(state, output_dir)
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return []
    valid = []
    for record in records if isinstance(records, list) else []:
        try:
            _validate_endpoint(record["endpoint"])
            if isinstance(record.get("session_id"), str) and record["session_id"]:
                valid.append(record)
        except (KeyError, TypeError, StateError):
            continue
    return valid


def _load_session_history(
    state: Mapping[str, Any], output_dir: Path
) -> dict[tuple[Any, ...], str]:
    return {
        _endpoint_identity(record["endpoint"]): record["session_id"]
        for record in _read_session_history(state, output_dir)
    }


def _save_session_history(
    state: Mapping[str, Any], output_dir: Path, peer_states: Sequence[Mapping[str, Any]]
) -> None:
    merged = {
        _endpoint_identity(record["endpoint"]): record
        for record in _read_session_history(state, output_dir)
    }
    for peer in peer_states:
        if (
            peer.get("collection_status") in {"ok", "session_changed"}
            and isinstance(peer.get("endpoint"), dict)
            and isinstance(peer.get("session_id"), str)
            and peer["session_id"]
        ):
            merged[_endpoint_identity(peer["endpoint"])] = {
                "endpoint": peer["endpoint"],
                "session_id": peer["session_id"],
            }
    records = list(merged.values())
    destination = _session_history_path(state, output_dir)
    temporary = destination.with_suffix(".tmp")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
    except OSError as exc:
        logger.error("[LWD][obs] failed to persist peer sessions: %s", exc)


def analyze_state(
    state: Any,
    timeout_s: float | None = None,
    *,
    now_ns: int | None = None,
    monotonic_now_ns: int | None = None,
) -> dict[str, Any]:
    """Classify one persisted state without interacting with its process."""
    state = _mapping(state, "last state")
    if state.get("schema_version") != SCHEMA_VERSION:
        raise StateError("last state has an unsupported schema")
    wall_time_ns = _wall_time_ns(state)
    process_state = state.get("process_state")
    if not isinstance(process_state, str) or not process_state:
        raise StateError("process_state must be a non-empty string")
    threads = state.get("threads")
    counters = state.get("counters")
    if not isinstance(threads, dict):
        raise StateError("threads must be an object")
    if not isinstance(counters, list):
        raise StateError("counters must be a list")
    if timeout_s is None:
        timeout_s = state.get("hang_timeout_s", 600.0)
    timeout_s = _positive_timeout(timeout_s, "timeout")

    current_time_ns = time.time_ns() if now_ns is None else now_ns
    if (
        isinstance(current_time_ns, bool)
        or not isinstance(current_time_ns, int)
        or current_time_ns < 0
    ):
        raise StateError("current time must be a non-negative integer")
    age_ns = max(0, current_time_ns - wall_time_ns)
    age_seconds = age_ns / 1_000_000_000
    current_monotonic_ns = (
        time.monotonic_ns() if monotonic_now_ns is None else monotonic_now_ns
    )
    if (
        isinstance(current_monotonic_ns, bool)
        or not isinstance(current_monotonic_ns, int)
        or current_monotonic_ns < 0
    ):
        raise StateError("current monotonic time must be a non-negative integer")
    stale_threads = []
    for component, thread_state in threads.items():
        if component.endswith("_activity") or not isinstance(thread_state, dict):
            continue
        last_heartbeat = thread_state.get("last_heartbeat_at_ns")
        if isinstance(last_heartbeat, bool) or not isinstance(last_heartbeat, int):
            continue
        heartbeat_age_ns = max(0, current_monotonic_ns - last_heartbeat)
        if heartbeat_age_ns < timeout_s * 1_000_000_000:
            continue
        last_progress = thread_state.get("last_progress_at_ns")
        stale_threads.append(
            {
                "component": component,
                "state": thread_state.get("state"),
                "heartbeat_age_seconds": heartbeat_age_ns / 1_000_000_000,
                "progress_age_seconds": (
                    max(0, current_monotonic_ns - last_progress) / 1_000_000_000
                    if isinstance(last_progress, int)
                    and not isinstance(last_progress, bool)
                    else None
                ),
            }
        )
    report = {
        "process_state": process_state,
        "wall_time_ns": wall_time_ns,
        "age_seconds": age_seconds,
        "threads": threads,
        "stale_threads": stale_threads,
        "counters": counters,
    }
    if process_state == "stopped":
        report.update(status="PROCESS_STOPPED", snapshot_status="stopped")
    elif stale_threads:
        report.update(
            status="WATCHDOG_THREAD_HEARTBEAT_TIMEOUT",
            snapshot_status="stale_last_state" if age_seconds >= timeout_s else "fresh",
            note=STALE_STATE_NOTE,
        )
    elif age_ns >= timeout_s * 1_000_000_000:
        report.update(
            status="WATCHDOG_HEARTBEAT_TIMEOUT",
            snapshot_status="stale_last_state",
            note=STALE_STATE_NOTE,
        )
    else:
        report.update(status="HEALTHY", snapshot_status="fresh")
    return report


def load_state(path: str | Path) -> dict[str, Any]:
    try:
        with Path(path).open(encoding="utf-8") as stream:
            state = json.load(stream)
    except FileNotFoundError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise StateError(f"cannot read last state {path}: {exc}") from exc
    return _mapping(state, f"last state {path}")


def _write_json_report(output_dir: Path, prefix: str, report: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{prefix}-{time.time_ns()}.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)
    return destination


def _write_watchdog_report(output_dir: Path, report: dict[str, Any]) -> Path:
    destination = _write_json_report(output_dir, "watchdog", report)
    print(json.dumps(report, sort_keys=True), flush=True)
    return destination


def dump_process_stack(state: Mapping[str, Any], output_dir: Path) -> dict[str, Any]:
    if not state.get("py_spy_enabled", False):
        return {"enabled": False}

    metadata: dict[str, Any] = {
        "enabled": True,
        "pid": state.get("pid"),
        "worker_rank": state.get("worker_rank"),
    }
    try:
        completed = subprocess.run(
            ["py-spy", "dump", "--pid", str(state["pid"])],
            capture_output=True,
            text=True,
            timeout=state.get("py_spy_timeout_s", 10.0),
            check=False,
        )
        if completed.returncode != 0:
            metadata["error"] = (
                f"py-spy exited with code {completed.returncode}: "
                f"{completed.stderr.strip()}"
            )
            return metadata
        destination = (
            output_dir / f"py-spy-{state['pid']}-{_wall_time_ns(dict(state))}.txt"
        )
        temporary = destination.with_suffix(".tmp")
        output_dir.mkdir(parents=True, exist_ok=True)
        temporary.write_text(completed.stdout + completed.stderr, encoding="utf-8")
        temporary.replace(destination)
    except (OSError, subprocess.TimeoutExpired) as exc:
        metadata["error"] = str(exc)
        return metadata
    metadata["path"] = str(destination)
    return metadata


def dump_process_stacks(
    aggregate_state: Mapping[str, Any], output_dir: Path
) -> dict[str, Any]:
    """Dump the engine and every discovered worker with bounded concurrency."""
    if not aggregate_state.get("py_spy_enabled", False):
        return {"enabled": False}
    states = [aggregate_state]
    states.extend(
        worker["state"]
        for worker in aggregate_state.get("workers", [])
        if isinstance(worker, dict) and isinstance(worker.get("state"), dict)
    )
    with ThreadPoolExecutor(max_workers=min(8, len(states))) as executor:
        targets = list(
            executor.map(
                partial(dump_process_stack, output_dir=output_dir),
                states,
            )
        )
    return {"enabled": True, "targets": targets}


def _retention_s(state: Mapping[str, Any], timeout_s: float | None) -> float:
    value = state.get("hang_timeout_s", 600.0 if timeout_s is None else timeout_s)
    try:
        return max(_positive_timeout(value, "hang timeout"), 1.0)
    except StateError:
        if timeout_s is not None:
            return max(_positive_timeout(timeout_s, "timeout"), 1.0)
        raise


def _peer_timeout_s(state: Mapping[str, Any]) -> float:
    return _positive_timeout(
        state.get("peer_state_timeout_s", DEFAULT_PEER_STATE_TIMEOUT_S),
        "peer state timeout",
    )


def _discover_worker_states(
    state: Mapping[str, Any], output_dir: Path
) -> dict[int, tuple[dict[str, Any], Path]]:
    """Return the newest valid local state and directory for each worker rank."""
    workers: dict[int, tuple[dict[str, Any], Path]] = {}
    pattern = f"{state.get('role')}-{state.get('instance_id')}-*/last_state.json"
    engine_dp_indices = {
        dp
        for dp in state.get("dp_indices", [])
        if not isinstance(dp, bool) and isinstance(dp, int)
    }
    session_started_ns = state.get("session_started_wall_time_ns", 0)
    for path in output_dir.parent.glob(pattern):
        try:
            worker = load_state(path)
            if (
                isinstance(session_started_ns, int)
                and not isinstance(session_started_ns, bool)
                and _wall_time_ns(worker) < session_started_ns
            ):
                continue
            if worker.get("role") != state.get("role") or worker.get(
                "instance_id"
            ) != state.get("instance_id"):
                continue
            worker_rank = worker.get("worker_rank")
            if (
                isinstance(worker_rank, bool)
                or not isinstance(worker_rank, int)
                or worker_rank < 0
            ):
                continue
            worker_dp_indices = worker.get("dp_indices")
            if (
                not isinstance(worker_dp_indices, list)
                or any(
                    isinstance(dp, bool) or not isinstance(dp, int)
                    for dp in worker_dp_indices
                )
                or not engine_dp_indices.intersection(worker_dp_indices)
            ):
                continue
            wall_time_ns = _wall_time_ns(worker)
            current = workers.get(worker_rank)
            if current is None or wall_time_ns > _wall_time_ns(current[0]):
                workers[worker_rank] = (worker, path.parent)
        except (OSError, StateError) as exc:
            logger.debug("[LWD][obs] ignoring invalid worker state %s: %s", path, exc)
    return workers


def _aggregate_state(
    state: Mapping[str, Any],
    workers: Mapping[int, tuple[Mapping[str, Any], Path]],
) -> dict[str, Any]:
    aggregate = dict(state)
    aggregate["workers"] = [
        {
            "worker_rank": worker_rank,
            "pid": worker.get("pid"),
            "session_id": worker.get("session_id"),
            "state": dict(worker),
            "state_directory": str(state_directory),
        }
        for worker_rank, (worker, state_directory) in sorted(workers.items())
    ]
    return aggregate


def _write_aggregate_state(output_dir: Path, aggregate: Mapping[str, Any]) -> None:
    destination = output_dir / "aggregate_state.json"
    temporary = destination.with_suffix(".tmp")
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary.write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)


def run_watchdog(
    state_path: Path,
    output_dir: Path,
    *,
    interval_s: float = 1.0,
    timeout_s: float | None = None,
    startup_timeout_s: float = 1800.0,
) -> None:
    """Monitor, persist one incident, and retain peer servers for its timeout."""
    started_at_ns = time.time_ns()
    startup_timeout_s = _positive_timeout(startup_timeout_s, "startup timeout")
    server: PeerStateServer | None = None
    last_valid_state: dict[str, Any] | None = None
    known_sessions: dict[tuple[Any, ...], str] | None = None
    alert_monotonic_ns: int | None = None
    retention_s = 0.0
    try:
        while True:
            aggregate_state: dict[str, Any] | None = None
            try:
                state = load_state(state_path)
                engine_report = analyze_state(state, timeout_s)
                report = dict(engine_report)
                last_valid_state = state
                worker_states = _discover_worker_states(state, output_dir)
                expected_worker_ranks = state.get("expected_worker_ranks", [])
                if not isinstance(expected_worker_ranks, list) or any(
                    isinstance(rank, bool) or not isinstance(rank, int) or rank < 0
                    for rank in expected_worker_ranks
                ):
                    raise StateError("expected_worker_ranks must be a list of integers")
                worker_heartbeat_timeouts = []
                startup_age_s = (time.time_ns() - started_at_ns) / 1_000_000_000
                for worker_rank in sorted(
                    set(expected_worker_ranks).union(worker_states)
                ):
                    worker_entry = worker_states.get(worker_rank)
                    if worker_entry is None:
                        if startup_age_s >= startup_timeout_s:
                            worker_heartbeat_timeouts.append(
                                {
                                    "worker_rank": worker_rank,
                                    "status": "WATCHDOG_WORKER_STATE_MISSING",
                                    "age_seconds": startup_age_s,
                                }
                            )
                        continue
                    worker, state_directory = worker_entry
                    try:
                        worker_report = analyze_state(worker)
                    except StateError as exc:
                        logger.debug(
                            "[LWD][obs] ignoring invalid worker %s state: %s",
                            worker_rank,
                            exc,
                        )
                        del worker_states[worker_rank]
                        if startup_age_s >= startup_timeout_s:
                            worker_heartbeat_timeouts.append(
                                {
                                    "worker_rank": worker_rank,
                                    "status": "WATCHDOG_WORKER_STATE_MISSING",
                                    "age_seconds": startup_age_s,
                                    "error": str(exc),
                                }
                            )
                        continue
                    if worker_report["status"] not in {
                        "WATCHDOG_HEARTBEAT_TIMEOUT",
                        "WATCHDOG_THREAD_HEARTBEAT_TIMEOUT",
                    }:
                        continue
                    worker_heartbeat_timeouts.append(
                        {
                            **worker_report,
                            "worker_rank": worker_rank,
                            "pid": worker.get("pid"),
                            "session_id": worker.get("session_id"),
                            "state_directory": str(state_directory),
                        }
                    )
                if worker_heartbeat_timeouts:
                    report["worker_heartbeat_timeouts"] = worker_heartbeat_timeouts
                    if engine_report["status"] == "HEALTHY":
                        report["status"] = "WATCHDOG_THREAD_HEARTBEAT_TIMEOUT"
                aggregate_state = _aggregate_state(state, worker_states)
                _write_aggregate_state(output_dir, aggregate_state)
                if known_sessions is None:
                    known_sessions = _load_session_history(state, output_dir)
                if server is None:
                    endpoints = state.get("local_endpoints", [])
                    if not isinstance(endpoints, list):
                        raise StateError("local_endpoints must be a list")
                    peer_endpoints = state.get("peer_endpoints", [])
                    if not isinstance(peer_endpoints, list):
                        raise StateError("peer_endpoints must be a list")
                    if endpoints:
                        allowed_hosts = frozenset(
                            endpoint["host"]
                            for endpoint in [*endpoints, *peer_endpoints]
                            if isinstance(endpoint, dict) and "host" in endpoint
                        )
                        server = PeerStateServer(
                            output_dir / "aggregate_state.json",
                            endpoints,
                            allowed_hosts=allowed_hosts,
                        )
                        server.start()
            except FileNotFoundError:
                load_timeout_s = max(
                    startup_timeout_s, timeout_s if timeout_s is not None else 0.0
                )
                age_s = (time.time_ns() - started_at_ns) / 1_000_000_000
                if alert_monotonic_ns is None and age_s < load_timeout_s:
                    time.sleep(interval_s)
                    continue
                report = {
                    "status": "WATCHDOG_STATE_MISSING",
                    "state": str(state_path),
                    "age_seconds": age_s,
                }
            except (OSError, StateError) as exc:
                load_timeout_s = max(
                    startup_timeout_s, timeout_s if timeout_s is not None else 0.0
                )
                age_s = (time.time_ns() - started_at_ns) / 1_000_000_000
                if (
                    last_valid_state is None
                    and alert_monotonic_ns is None
                    and age_s < load_timeout_s
                ):
                    time.sleep(interval_s)
                    continue
                report = {"status": "WATCHDOG_STATE_ERROR", "error": str(exc)}

            status = report["status"]
            if status == "PROCESS_STOPPED":
                if alert_monotonic_ns is None:
                    _write_watchdog_report(output_dir, report)
                return
            if status != "HEALTHY" and alert_monotonic_ns is None:
                alert_monotonic_ns = time.monotonic_ns()
                _write_watchdog_report(output_dir, report)
                valid_state = status not in {
                    "WATCHDOG_STATE_MISSING",
                    "WATCHDOG_STATE_ERROR",
                }
                collection_state = state if valid_state else last_valid_state
                if collection_state is None:
                    return
                retention_s = _retention_s(collection_state, timeout_s)
                local_evidence = (
                    aggregate_state
                    if valid_state
                    else {
                        "status": status,
                        "detail": report,
                        "last_valid_state": last_valid_state,
                    }
                )
                incident = {
                    "event": "PEER_STATE_COLLECTION",
                    "trigger": status,
                    "local_state": local_evidence,
                }
                if status in {
                    "WATCHDOG_HEARTBEAT_TIMEOUT",
                    "WATCHDOG_THREAD_HEARTBEAT_TIMEOUT",
                }:
                    incident["stack_dump"] = dump_process_stacks(
                        aggregate_state or collection_state, output_dir
                    )
                peer_states = collect_peer_states(
                    collection_state.get("peer_endpoints", []),
                    _peer_timeout_s(collection_state),
                    known_sessions=known_sessions,
                )
                _save_session_history(collection_state, output_dir, peer_states)
                incident["peer_states"] = peer_states
                incident["collected_at_ns"] = time.time_ns()
                _write_json_report(output_dir, "peer-incident", incident)

            if alert_monotonic_ns is not None:
                remaining_s = (
                    retention_s
                    - (time.monotonic_ns() - alert_monotonic_ns) / 1_000_000_000
                )
                if remaining_s <= 0:
                    return
                time.sleep(min(interval_s, remaining_s))
            else:
                time.sleep(interval_s)
    finally:
        if server is not None:
            server.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check one LWD last_state.json without signaling any process."
    )
    parser.add_argument("--state", required=True, help="path to last_state.json")
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=None,
        help="heartbeat timeout in seconds (default: state hang_timeout_s or 600)",
    )
    parser.add_argument("--output", help="write the report here instead of stdout")
    parser.add_argument("--watch", action="store_true", help="run until one report")
    parser.add_argument("--watch-dir", help="directory for resident watchdog reports")
    parser.add_argument(
        "--interval-s", type=float, default=1.0, help="resident poll interval"
    )
    parser.add_argument(
        "--startup-timeout-s",
        type=float,
        default=1800.0,
        help="startup grace for the first valid last_state (default: 1800)",
    )
    args = parser.parse_args(argv)
    if args.watch:
        run_watchdog(
            Path(args.state),
            Path(args.watch_dir) if args.watch_dir else Path(args.state).parent,
            interval_s=args.interval_s,
            timeout_s=args.timeout_s,
            startup_timeout_s=args.startup_timeout_s,
        )
        return 0
    try:
        report = analyze_state(load_state(args.state), args.timeout_s)
        rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
    except (OSError, StateError) as exc:
        print(f"lwd-watchdog: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
