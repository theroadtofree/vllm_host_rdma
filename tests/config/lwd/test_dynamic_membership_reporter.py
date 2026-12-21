# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded asynchronous DP READY/RELEASED reporting."""

from __future__ import annotations

import queue
import threading
from typing import Any

import pytest
from lwd_dynamic_membership_under_test import lwd_membership_reporter
from test_dynamic_membership import descriptor, prepare


def test_reporter_acknowledges_success_and_failure_to_the_owning_engine() -> None:
    request = prepare(descriptor())
    completions: queue.Queue[dict[str, Any]] = queue.Queue()
    attempts: list[tuple[str, int, int]] = []

    def report(kind: str, dp_report: Any) -> None:
        attempts.append((kind, dp_report.dp_idx, threading.get_ident()))
        if kind == "membership_ready":
            raise TimeoutError("DP0 is restarting")

    reporter = lwd_membership_reporter.LwdMembershipReporter(
        report, completions.put, max_pending=2
    )
    reporter.start()
    try:
        reporter.submit("membership_ready", request, 1)
        reporter.submit("membership_released", request, 1)
        failed = completions.get(timeout=1)
        succeeded = completions.get(timeout=1)
    finally:
        reporter.close()

    assert failed == {
        "type": "membership_report_result",
        "kind": "membership_ready",
        "request": request,
        "dp_idx": 1,
        "ok": False,
        "error": "DP0 is restarting",
    }
    assert succeeded["ok"] is True
    assert succeeded["kind"] == "membership_released"
    assert len({thread_id for _, _, thread_id in attempts}) == 1
    assert attempts[0][2] != threading.get_ident()


def test_reporter_refuses_to_grow_beyond_its_bounded_queue() -> None:
    request = prepare(descriptor())
    reporter = lwd_membership_reporter.LwdMembershipReporter(
        lambda kind, report: None, lambda command: None, max_pending=1
    )

    reporter.submit("membership_ready", request, 0)
    with pytest.raises(RuntimeError, match="queue is full"):
        reporter.submit("membership_ready", request, 0)
    reporter.close()


def test_local_dp0_report_updates_the_shared_session_without_http() -> None:
    from lwd_dynamic_membership_under_test import lwd_sessions

    cloud = lwd_sessions.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    request = prepare(cloud.descriptor)
    cloud.prepare(request)
    calls: list[Any] = []
    router = lwd_membership_reporter.LwdMembershipReportRouter(
        cloud,
        "10.30.0.23",
        18000,
        1.0,
        lambda *args: calls.append(args),
        owns_dp0=True,
    )

    accepted = router.submit(
        "membership_ready",
        lwd_membership_reporter.LwdDPReport(request, 0),
    )

    assert accepted.status is lwd_sessions.LwdSessionState.PRECONNECTING
    assert calls == []


def test_dp0_applies_another_dps_ready_report_locally() -> None:
    """The session lives on DP0, so a report another DP posted to DP0's
    listener is applied there. Forwarding it by the reporting DP's index sent
    it back to DP0's own listener, which answered it again until the request
    timed out."""
    from lwd_dynamic_membership_under_test import lwd_sessions

    cloud = lwd_sessions.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    request = prepare(cloud.descriptor)
    cloud.prepare(request)
    cloud.report_dp_ready(request, 0)
    calls: list[Any] = []
    router = lwd_membership_reporter.LwdMembershipReportRouter(
        cloud,
        "10.30.0.23",
        18000,
        1.0,
        lambda *args: calls.append(args),
        owns_dp0=True,
    )

    accepted = router.submit(
        "membership_ready",
        lwd_membership_reporter.LwdDPReport(request, 1),
    )

    assert accepted.status is lwd_sessions.LwdSessionState.READY
    assert calls == []


def test_non_dp0_report_uses_dp0_and_fences_the_returned_session() -> None:
    from lwd_dynamic_membership_under_test import lwd_sessions

    cloud = lwd_sessions.LwdLocalCloud(descriptor())
    request = prepare(cloud.descriptor)
    calls: list[Any] = []

    def post_json(*args: Any) -> dict[str, str]:
        calls.append(args)
        session = "stale-session" if args[2].endswith("released") else request.session
        status = "DRAINING" if args[2].endswith("released") else "READY"
        return {"status": status, "session": session}

    router = lwd_membership_reporter.LwdMembershipReportRouter(
        cloud, "10.30.0.23", 18000, 1.0, post_json, owns_dp0=False
    )
    report = lwd_membership_reporter.LwdDPReport(request, 1)
    accepted = router.submit("membership_ready", report)

    assert accepted == lwd_sessions.LwdPrepareResponse(
        lwd_sessions.LwdSessionState.READY, request.session
    )
    assert calls == [
        (
            "10.30.0.23",
            18000,
            "/v1/lwd/internal/connections/ready",
            report.to_dict(),
            1.0,
        )
    ]
    with pytest.raises(ValueError, match="session"):
        router.submit("membership_released", report)


def test_timeout_report_marks_session_draining_before_release_completion() -> None:
    from lwd_dynamic_membership_under_test import lwd_sessions

    single = lwd_sessions.LwdCloudDescriptor.from_dict(
        descriptor().to_dict() | {"dp": [descriptor().dp[0].to_dict()]}
    )
    cloud = lwd_sessions.LwdLocalCloud(single)
    cloud.set_self_ready()
    request = prepare(cloud.descriptor, dp_indices=[0])
    cloud.prepare(request)
    router = lwd_membership_reporter.LwdMembershipReportRouter(
        cloud,
        "10.30.0.23",
        18000,
        1.0,
        lambda *args: {"status": "DRAINING", "session": "session-a"},
        owns_dp0=True,
    )

    accepted = router.submit(
        "membership_timeout",
        lwd_membership_reporter.LwdDPReport(request, 0),
    )

    assert accepted is lwd_sessions.LwdSessionState.DOWN
    assert cloud.status(request).status is lwd_sessions.LwdSessionState.DOWN
    assert cloud.release(request) is lwd_sessions.LwdSessionState.DOWN


def test_non_dp0_forwards_a_timeout_report_to_dp0() -> None:
    """A DP that does not own the session holds nothing to release locally, so
    it forwards the timeout to DP0, which drains the session there."""
    from lwd_dynamic_membership_under_test import lwd_sessions

    cloud = lwd_sessions.LwdLocalCloud(descriptor())
    request = prepare(cloud.descriptor)
    calls: list[Any] = []

    def post_json(*args: Any) -> dict[str, str]:
        calls.append(args)
        return {"status": "DRAINING", "session": request.session}

    router = lwd_membership_reporter.LwdMembershipReportRouter(
        cloud, "10.30.0.23", 18000, 1.0, post_json, owns_dp0=False
    )
    report = lwd_membership_reporter.LwdDPReport(request, 1)

    accepted = router.submit("membership_timeout", report)

    assert accepted is lwd_sessions.LwdSessionState.DRAINING
    assert calls == [
        (
            "10.30.0.23",
            18000,
            "/v1/lwd/internal/connections/timeout",
            report.to_dict(),
            1.0,
        )
    ]
