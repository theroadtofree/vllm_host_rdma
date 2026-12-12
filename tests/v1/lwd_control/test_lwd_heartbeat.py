# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LwdHeartbeatMonitor: independent detection, verdict subscription and the
read-only query surface.

These tests exercise the monitor directly, with the engine completely out of
the picture — the point of the component boundary is that consumers depend
on an interface, not on engine-owned state.
"""

from __future__ import annotations

import time
from dataclasses import FrozenInstanceError

import pytest

from vllm.config.lwd.topology import LwdConnectionId
from vllm.v1.lwd_control.control_edge_scheduler import lwd_heartbeat
from vllm.v1.lwd_control.control_edge_scheduler.lwd_heartbeat import (
    LwdHeartbeatMonitor,
)

CONNECTION = LwdConnectionId(0, 0, 0)
DP1 = LwdConnectionId(0, 0, 1)
OTHER_CLOUD = LwdConnectionId(0, 1, 0)


def _monitor(*connections: LwdConnectionId) -> LwdHeartbeatMonitor:
    monitor = LwdHeartbeatMonitor(10.0, 1.0)
    for connection in connections:
        monitor.note_adopted(connection)
    return monitor


def test_activity_and_query_surface() -> None:
    monitor = _monitor(CONNECTION)
    assert monitor.is_alive(CONNECTION)
    assert monitor.boot_id(CONNECTION) is None
    assert monitor.last_activity(CONNECTION) > 0

    monitor.note_activity(CONNECTION, heartbeat_boot_id="boot-a")
    assert monitor.boot_id(CONNECTION) == "boot-a"

    monitor._hello_last[CONNECTION] = time.monotonic() - 30.0
    assert not monitor.is_alive(CONNECTION)
    assert monitor.silent_routes() == frozenset({CONNECTION})
    # frozen_silent_routes() has no live staleness view: no sweep has run.
    assert monitor.frozen_silent_routes() == frozenset()


def test_business_activity_is_independent_evidence() -> None:
    monitor = _monitor(CONNECTION)
    monitor._hello_last[CONNECTION] = time.monotonic() - 30.0
    monitor.note_activity(CONNECTION)
    assert monitor.is_alive(CONNECTION)
    monitor.sweep()
    assert monitor.frozen_silent_routes() == frozenset()


def test_pending_silence_is_the_live_due_view() -> None:
    monitor = _monitor(CONNECTION)
    # Fresh adoption: no verdict is due.
    assert not monitor.pending_silence()
    monitor._hello_last[CONNECTION] = time.monotonic() - 30.0
    # Past the threshold, not yet declared: a sweep right now would act.
    assert monitor.pending_silence()
    assert monitor.pending_silence(now=time.monotonic())
    # An explicit `now` at the last activity moment sees nothing due.
    assert not monitor.pending_silence(now=monitor.last_activity(CONNECTION))
    monitor.sweep()
    # Declared: no longer NEWLY silent (it is silent, just not pending).
    assert not monitor.pending_silence()
    assert monitor.frozen_silent_routes() == frozenset({CONNECTION})
    # One business frame releases the verdict and the pending view with it.
    monitor.note_activity(CONNECTION)
    assert not monitor.pending_silence()
    assert monitor.frozen_silent_routes() == frozenset()


def test_pending_silence_ignores_already_silent_connections() -> None:
    monitor = _monitor(CONNECTION, DP1)
    monitor._hello_last[CONNECTION] = time.monotonic() - 30.0
    monitor._hello_last[DP1] = time.monotonic() - 30.0
    monitor._last_sweep = 0.0
    monitor.sweep()  # declares both
    assert monitor.frozen_silent_routes() == frozenset({CONNECTION, DP1})
    # Both flagged: nothing newly silent, nothing pending.
    assert not monitor.pending_silence()


def test_note_planned_seeds_an_absent_member_silent_and_recoverable() -> None:
    """Partial startup: a planned member that never launched is seeded
    past the silence threshold — every view (the gate's live staleness,
    the first sweep, the cloud-grained probe exclusion) counts it
    immediately, and a late cloud's first frame publishes the recovery
    verdict on its own. Real activity always wins over the seeding."""
    monitor = LwdHeartbeatMonitor(10.0, 1.0)
    monitor.note_planned(CONNECTION)
    # Seeded past the threshold: due right now, and the live staleness
    # view (the gate's) already counts it — no first-10s window.
    assert monitor.pending_silence()
    assert CONNECTION in monitor.silent_routes()
    monitor._last_sweep = 0.0
    monitor.sweep()
    assert monitor.frozen_silent_routes() == frozenset({CONNECTION})
    assert monitor.silent_clouds() == frozenset({0})
    # The late cloud speaks: the recovery verdict fires and the member
    # joins the rotation on its own (来一个收一个).
    monitor.note_activity(CONNECTION, heartbeat_boot_id="boot-a")
    assert monitor.frozen_silent_routes() == frozenset()
    assert monitor.silent_clouds() == frozenset()
    assert not monitor.pending_silence()
    # Idempotence with live activity: note_planned does not drag a
    # speaking member back into silence (a beat that arrived
    # mid-assembly wins over the seeding).
    monitor.note_planned(CONNECTION)
    assert monitor.frozen_silent_routes() == frozenset()
    assert monitor.last_activity(CONNECTION) > 0.0


def test_forget_retires_the_accounts_and_emits_a_fresh_verdict() -> None:
    """The shrink verdict's account retirement: every ledger entry for the
    connection leaves (the silence flag included), and one fresh verdict
    drops the id from every subscriber's cached set — the exclusion must
    not outlive the connection it excluded."""
    monitor = _monitor(CONNECTION)
    monitor._hello_last[CONNECTION] = time.monotonic() - 30.0
    monitor._last_sweep = 0.0
    monitor.sweep()
    assert monitor.frozen_silent_routes() == frozenset({CONNECTION})
    verdicts: list = []
    monitor.subscribe(verdicts.append)

    monitor.forget(CONNECTION)
    # Every account is gone; the queries answer as if it never existed.
    assert monitor.frozen_silent_routes() == frozenset()
    assert monitor.silent_routes() == frozenset()
    assert monitor.boot_id(CONNECTION) is None
    assert monitor.last_activity(CONNECTION) == 0.0
    assert monitor.silent_clouds() == frozenset()
    assert not monitor.pending_silence()
    # The fresh verdict told every subscriber the id is gone.
    assert verdicts[-1].silent_routes == frozenset()
    assert verdicts[-1].silent_clouds == frozenset()
    # Idempotent: forgetting again emits but changes nothing.
    monitor.forget(CONNECTION)
    assert monitor.last_activity(CONNECTION) == 0.0


def test_sweep_publishes_verdict_and_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    notified: list = []
    monkeypatch.setattr(
        lwd_heartbeat,
        "notify_cloud_restarted",
        lambda cloud_id, dp_idx, reason: notified.append((cloud_id, dp_idx, reason)),
    )
    monitor = _monitor(CONNECTION)
    verdicts: list = []
    monitor.subscribe(verdicts.append)

    monitor._hello_last[CONNECTION] = time.monotonic() - 30.0
    monitor.sweep()
    assert monitor.frozen_silent_routes() == frozenset({CONNECTION})
    assert verdicts[-1].silent_routes == frozenset({CONNECTION})
    assert verdicts[-1].silent_clouds == frozenset({0})
    assert len(notified) == 1
    assert "no cloud activity" in notified[0][2]

    # One frame is enough to release the verdict and publish the recovery.
    monitor.note_activity(CONNECTION, heartbeat_boot_id="boot-a")
    assert monitor.frozen_silent_routes() == frozenset()
    assert verdicts[-1].silent_routes == frozenset()
    assert verdicts[-1].silent_clouds == frozenset()
    assert len(notified) == 1  # recovery is not a teardown


def test_boot_id_change_fires_teardown_but_not_a_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notified: list = []
    monkeypatch.setattr(
        lwd_heartbeat,
        "notify_cloud_restarted",
        lambda cloud_id, dp_idx, reason: notified.append((cloud_id, dp_idx, reason)),
    )
    monitor = _monitor(CONNECTION)
    verdicts: list = []
    monitor.subscribe(verdicts.append)

    monitor.note_activity(CONNECTION, heartbeat_boot_id="boot-a")
    assert notified == []  # first epoch is not a restart
    monitor.note_activity(CONNECTION, heartbeat_boot_id="boot-b")
    assert notified == [(0, 0, "boot id changed")]
    # A boot change is a different kind of event: no silent verdict changed.
    assert verdicts == []


def test_silent_clouds_require_every_adopted_dp_to_be_silent() -> None:
    monitor = _monitor(CONNECTION, DP1, OTHER_CLOUD)
    monitor._hello_last[CONNECTION] = time.monotonic() - 30.0
    monitor.sweep()
    # cloud 0 still has a live DP: it keeps answering probes.
    assert monitor.frozen_silent_routes() == frozenset({CONNECTION})
    assert monitor.silent_clouds() == frozenset()

    monitor._hello_last[DP1] = time.monotonic() - 30.0
    monitor._last_sweep = 0.0
    monitor.sweep()
    assert monitor.silent_clouds() == frozenset({0})
    # cloud 1 was seeded fresh and is untouched.
    assert monitor.is_alive(OTHER_CLOUD)


def test_subscriber_failure_is_logged_not_swallowed_or_fatal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitor = _monitor(CONNECTION)
    monkeypatch.setattr(lwd_heartbeat, "notify_cloud_restarted", lambda *args: None)
    seen: list = []

    def bad_subscriber(verdict):  # noqa: ANN001
        raise RuntimeError("subscriber boom")

    monitor.subscribe(bad_subscriber)
    monitor.subscribe(seen.append)
    monitor._hello_last[CONNECTION] = time.monotonic() - 30.0
    monitor.sweep()  # must not raise
    assert len(seen) == 1


def test_verdict_is_immutable() -> None:
    verdict = lwd_heartbeat.LwdHeartbeatVerdict(
        silent_routes=frozenset({CONNECTION}), silent_clouds=frozenset({0})
    )
    with pytest.raises(FrozenInstanceError):
        verdict.silent_routes = frozenset()  # type: ignore[misc]
