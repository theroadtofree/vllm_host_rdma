# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded DP membership reporting with Engine-thread acknowledgements."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .lwd_protocol import LwdDPReport, LwdPrepareRequest
from .lwd_sessions import LwdLocalCloud, LwdPrepareResponse, LwdSessionState

logger = logging.getLogger(__name__)

LwdReportSubmitter = Callable[[str, LwdDPReport], Any]
LwdReportCompleter = Callable[[dict[str, Any]], None]
LwdReportPoster = Callable[[str, int, str, Mapping[str, Any], float], Mapping[str, Any]]

_REPORT_PATHS = {
    "membership_ready": "ready",
    "membership_released": "released",
    "membership_timeout": "timeout",
}


class LwdMembershipReportRouter:
    """Apply reports on the process that owns DP0, forward them there otherwise.

    The session lives in DP0's LwdLocalCloud, so only that process may apply a
    report; every other DP forwards to DP0's coordination listener. Deciding by
    the reporting DP's index instead made DP0 forward another DP's report back
    to its own listener, which answered it again -- an endless self-post that
    only shows up once a cloud has more than one DP.
    """

    def __init__(
        self,
        cloud: LwdLocalCloud,
        coord_addr: str,
        coord_port: int,
        timeout: float,
        post_json: LwdReportPoster,
        *,
        owns_dp0: bool,
    ) -> None:
        self._cloud = cloud
        self._coord_addr = coord_addr
        self._coord_port = coord_port
        self._timeout = timeout
        self._post_json = post_json
        self._owns_dp0 = owns_dp0

    def submit(
        self, kind: str, report: LwdDPReport
    ) -> LwdPrepareResponse | LwdSessionState:
        if kind not in _REPORT_PATHS:
            raise ValueError(f"[LWD] unsupported membership report: {kind}")
        if not self._owns_dp0:
            return self._forward(kind, report)
        if kind == "membership_timeout":
            state = self._cloud.release(report.request)
            if state is LwdSessionState.DOWN:
                return state
            kind = "membership_released"
        if kind == "membership_ready":
            return self._cloud.report_dp_ready(report.request, report.dp_idx)
        return self._cloud.report_dp_released(report.request, report.dp_idx)

    def _forward(
        self, kind: str, report: LwdDPReport
    ) -> LwdPrepareResponse | LwdSessionState:
        path = _REPORT_PATHS[kind]
        raw = self._post_json(
            self._coord_addr,
            self._coord_port,
            f"/v1/lwd/internal/connections/{path}",
            report.to_dict(),
            self._timeout,
        )
        accepted = self._parse_response(
            raw, report.request.session, released=path != "ready"
        )
        if path == "ready":
            return LwdPrepareResponse(accepted, report.request.session)
        return accepted

    @staticmethod
    def _parse_response(
        raw: Mapping[str, Any], session: str, *, released: bool
    ) -> LwdSessionState:
        if set(raw) != {"status", "session"} or raw["session"] != session:
            raise ValueError("[LWD] DP0 report response has a fenced session")
        try:
            status = LwdSessionState(raw["status"])
        except ValueError as exc:
            raise ValueError("[LWD] DP0 report response has an invalid status") from exc
        expected = {LwdSessionState.DRAINING, LwdSessionState.DOWN}
        if not released:
            expected = {LwdSessionState.PRECONNECTING, LwdSessionState.READY}
        if status not in expected:
            raise ValueError(f"[LWD] unexpected DP0 report status: {status.value}")
        return status


@dataclass(frozen=True)
class _LwdReport:
    kind: str
    request: LwdPrepareRequest
    dp_idx: int


class LwdMembershipReporter:
    """Serialize DP reports without blocking the HTTP dispatcher or Engine."""

    def __init__(
        self,
        submit_report: LwdReportSubmitter,
        complete: LwdReportCompleter,
        *,
        max_pending: int = 256,
    ) -> None:
        if max_pending <= 0:
            raise ValueError("[LWD] membership report queue must be positive")
        self._submit_report = submit_report
        self._complete = complete
        self._pending: queue.Queue[_LwdReport] = queue.Queue(maxsize=max_pending)
        self._lock = threading.Lock()
        self._closed = False
        self._started = False
        self._thread = threading.Thread(
            target=self._run, name="lwd-membership-report", daemon=True
        )

    def start(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("[LWD] membership reporter is closed")
            if self._started:
                return
            self._started = True
        self._thread.start()

    def submit(self, kind: str, request: LwdPrepareRequest, dp_idx: int) -> None:
        if kind not in (
            "membership_ready",
            "membership_released",
            "membership_timeout",
        ):
            raise ValueError(f"[LWD] unsupported membership report: {kind}")
        with self._lock:
            if self._closed:
                raise RuntimeError("[LWD] membership reporter is closed")
            try:
                self._pending.put_nowait(_LwdReport(kind, request, dp_idx))
            except queue.Full as exc:
                raise RuntimeError("[LWD] membership report queue is full") from exc

    def close(self) -> None:
        with self._lock:
            self._closed = True
            started = self._started
        if started:
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._closed and self._pending.empty():
                    return
            try:
                report = self._pending.get(timeout=0.1)
            except queue.Empty:
                continue
            error = ""
            try:
                self._submit_report(
                    report.kind, LwdDPReport(report.request, report.dp_idx)
                )
            except Exception as exc:  # noqa: BLE001
                error = str(exc)
                logger.warning(
                    "[LWD] DP membership report failed kind=%s dp=%d: %s",
                    report.kind,
                    report.dp_idx,
                    exc,
                )
            command = {
                "type": "membership_report_result",
                "kind": report.kind,
                "request": report.request,
                "dp_idx": report.dp_idx,
                "ok": not error,
                "error": error,
            }
            try:
                self._complete(command)
            except Exception:  # noqa: BLE001
                logger.exception("[LWD] membership report acknowledgement was lost")
