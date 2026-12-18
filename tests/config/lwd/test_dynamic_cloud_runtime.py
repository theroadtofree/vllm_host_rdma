# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cloud-side readiness and drain state machine with a mocked Worker boundary."""

from __future__ import annotations

from typing import Any

import pytest
from lwd_dynamic_membership_under_test import lwd_cloud_runtime
from test_dynamic_membership import descriptor, prepare


class _Adapter:
    def __init__(self) -> None:
        self.prepared: list[Any] = []
        self.registered = False
        self.wait_results = [[None, True]]
        self.ready_reports: list[Any] = []
        self.released_reports: list[Any] = []
        self.timeout_reports: list[Any] = []
        self.stale: set[str] = set()
        self.retired: list[Any] = []
        self.expired: list[Any] = []
        self.removed: list[Any] = []
        self.revoked: list[Any] = []
        self.idle = False

    def prepare_connection(self, request: Any, key: Any) -> None:
        self.prepared.append((request, key))

    def wait_connection(self, key: Any) -> None:
        results = self.wait_results.pop(0)
        if sum(result is True for result in results) != 1 or any(
            result not in (None, True) for result in results
        ):
            raise RuntimeError(f"invalid endpoints: {results}")

    def report_ready(self, request: Any, dp_idx: int) -> bool:
        self.ready_reports.append((request, dp_idx))
        return True

    def retire_requests(self, key: Any) -> None:
        self.retired.append(key)

    def expire_connection(self, key: Any) -> None:
        self.expired.append(key)

    def connection_idle(self, key: Any) -> bool:
        return self.idle

    def remove_connection(self, key: Any) -> None:
        self.removed.append(key)

    def revoke_connection(self, key: Any) -> None:
        self.revoked.append(key)

    def stale_peers(self, timeout_s: float) -> set[str]:
        return self.stale

    def report_timed_out(self, request: Any, dp_idx: int) -> bool:
        self.timeout_reports.append((request, dp_idx))
        return True

    def report_released(self, request: Any, dp_idx: int) -> bool:
        self.released_reports.append((request, dp_idx))
        return True


def _runtime() -> tuple[Any, _Adapter, Any]:
    adapter = _Adapter()
    runtime = lwd_cloud_runtime.LwdCloudMembershipRuntime(adapter, dp_idx=1)
    request = prepare(descriptor())
    return runtime, adapter, request


def test_ready_requires_registration_and_one_successful_ucx_endpoint() -> None:
    runtime, adapter, request = _runtime()
    key = runtime.key(request)

    runtime.prepare(request)
    runtime.poll()
    assert adapter.ready_reports == []

    runtime.note_registered(key)
    runtime.poll()

    assert adapter.ready_reports == [(request, 1)]
    runtime.poll()
    assert len(adapter.ready_reports) == 1


def test_invalid_worker_ownership_keeps_preconnecting_and_retries() -> None:
    runtime, adapter, request = _runtime()
    key = runtime.key(request)
    adapter.wait_results = [[True, True], [None, True]]

    runtime.prepare(request)
    runtime.note_registered(key)
    assert adapter.ready_reports == []

    runtime.poll()
    assert adapter.ready_reports == [(request, 1)]


def test_release_retires_then_waits_for_idle_before_removing_ucx() -> None:
    runtime, adapter, request = _runtime()
    key = runtime.key(request)
    runtime.prepare(request)
    runtime.note_registered(key)
    runtime.poll()

    runtime.release(request)
    runtime.poll()
    assert adapter.retired == [key]
    assert adapter.removed == []
    assert adapter.released_reports == []
    assert runtime.is_draining(key)

    adapter.idle = True
    runtime.poll()

    assert adapter.removed == [key]
    assert adapter.revoked == [key]
    assert adapter.released_reports == [(request, 1)]
    assert not runtime.is_draining(key)


def test_release_failure_keeps_session_draining_and_does_not_revoke() -> None:
    runtime, adapter, request = _runtime()
    key = runtime.key(request)
    runtime.prepare(request)
    runtime.release(request)
    adapter.idle = True

    def fail_remove(connection: Any) -> None:
        raise TimeoutError("early receive still draining")

    adapter.remove_connection = fail_remove
    runtime.poll()

    assert adapter.released_reports == []
    assert adapter.revoked == []
    assert runtime.is_draining(key)


def test_async_ready_acknowledgement_is_required_and_not_resubmitted() -> None:
    runtime, adapter, request = _runtime()
    key = runtime.key(request)

    def submit_ready(request: Any, dp_idx: int) -> bool:
        adapter.ready_reports.append((request, dp_idx))
        return False

    adapter.report_ready = submit_ready
    runtime.prepare(request)
    runtime.note_registered(key)
    runtime.poll()
    runtime.poll()

    assert len(adapter.ready_reports) == 1
    assert not runtime.is_ready(key)
    runtime.note_ready_reported(key)
    assert runtime.is_ready(key)


def test_release_after_partial_prepare_failure_can_reach_down() -> None:
    runtime, adapter, request = _runtime()
    key = runtime.key(request)

    def fail_prepare(request: Any, key: Any) -> None:
        raise RuntimeError("Worker was not built")

    adapter.prepare_connection = fail_prepare
    runtime.prepare(request)
    runtime.release(request)
    adapter.idle = True
    runtime.poll()

    assert adapter.removed == [key]
    assert adapter.released_reports == [(request, 1)]
    assert not runtime.is_draining(key)


def test_async_release_failure_retries_report_without_repeating_ucx_remove() -> None:
    runtime, adapter, request = _runtime()
    key = runtime.key(request)

    def submit_released(request: Any, dp_idx: int) -> bool:
        adapter.released_reports.append((request, dp_idx))
        return False

    adapter.report_released = submit_released
    runtime.prepare(request)
    runtime.release(request)
    adapter.idle = True
    runtime.poll()
    runtime.poll()

    assert adapter.removed == [key]
    assert adapter.revoked == [key]
    assert len(adapter.released_reports) == 1
    assert runtime.is_draining(key)
    runtime.note_release_report_failed(key)
    runtime.poll()
    assert len(adapter.released_reports) == 2
    runtime.note_released_reported(key)
    assert not runtime.is_draining(key)


def test_engine_commands_drive_one_ready_and_release_state_machine() -> None:
    runtime, adapter, request = _runtime()
    key = runtime.key(request)
    adapter.report_ready = lambda request, dp_idx: False
    adapter.report_released = lambda request, dp_idx: False

    runtime.handle({"type": "prepare", "request": request})
    runtime.note_registered(key)
    assert not runtime.is_ready(key)
    runtime.handle(
        {
            "type": "membership_report_result",
            "kind": "membership_ready",
            "request": request,
            "dp_idx": 1,
            "ok": True,
        }
    )
    assert runtime.is_ready(key)

    runtime.handle({"type": "release", "request": request})
    adapter.idle = True
    runtime.poll()
    assert runtime.is_draining(key)
    runtime.handle(
        {
            "type": "membership_report_result",
            "kind": "membership_released",
            "request": request,
            "dp_idx": 1,
            "ok": True,
        }
    )
    assert not runtime.is_draining(key)


def test_duplicate_release_command_is_ignored_after_session_is_down() -> None:
    runtime, adapter, request = _runtime()
    key = runtime.key(request)
    runtime.handle({"type": "prepare", "request": request})
    runtime.handle({"type": "release", "request": request})
    adapter.idle = True
    runtime.poll()
    assert not runtime.is_draining(key)
    retired = list(adapter.retired)

    runtime.handle({"type": "release", "request": request})

    assert adapter.retired == retired
    assert not runtime.is_draining(key)


def test_stale_release_does_not_drain_a_replacement_session() -> None:
    runtime, adapter, first = _runtime()
    key = runtime.key(first)
    adapter.report_released = lambda request, dp_idx: False
    runtime.prepare(first)
    runtime.release(first)
    adapter.idle = True
    runtime.poll()
    replacement = prepare(
        descriptor(), edge_boot_id="edge-boot-new", session="session-new"
    )
    runtime.prepare(replacement)

    runtime.handle({"type": "release", "request": first})

    assert adapter.retired == [key]
    assert not runtime.is_draining(key)


def test_report_result_for_another_dp_is_ignored() -> None:
    runtime, adapter, request = _runtime()
    key = runtime.key(request)
    adapter.report_ready = lambda request, dp_idx: False
    runtime.handle({"type": "prepare", "request": request})
    runtime.note_registered(key)

    runtime.handle(
        {
            "type": "membership_report_result",
            "kind": "membership_ready",
            "request": request,
            "dp_idx": 0,
            "ok": True,
        }
    )

    assert not runtime.is_ready(key)


def test_stale_edge_is_expired_released_and_reported_as_timeout() -> None:
    runtime, adapter, request = _runtime()
    runtime = lwd_cloud_runtime.LwdCloudMembershipRuntime(
        adapter, dp_idx=1, peer_liveness_timeout_s=10.0
    )
    key = runtime.key(request)
    runtime.prepare(request)
    runtime.note_registered(key)
    runtime.poll()
    adapter.stale.add("edge-a")

    runtime.poll()

    assert adapter.retired == [key]
    assert adapter.expired == [key]
    assert adapter.removed == [key]
    assert adapter.revoked == [key]
    assert adapter.timeout_reports == [(request, 1)]
    assert adapter.released_reports == []
    assert not runtime.is_draining(key)


def test_released_session_can_be_replaced_before_its_ack_arrives() -> None:
    runtime, adapter, first = _runtime()
    key = runtime.key(first)
    adapter.report_released = lambda request, dp_idx: False
    current = first

    for restart in range(2):
        replacement = prepare(
            descriptor(),
            edge_boot_id=f"edge-boot-{restart}",
            session=f"session-{restart}",
        )
        runtime.prepare(current)
        runtime.release(current)
        adapter.idle = True
        runtime.poll()
        assert runtime.is_draining(key)

        runtime.prepare(replacement)
        assert adapter.prepared[-1] == (replacement, key)
        runtime.release(replacement)
        runtime.poll()
        assert runtime.is_draining(key)

        runtime.handle(
            {
                "type": "membership_report_result",
                "kind": "membership_released",
                "request": current,
                "dp_idx": 1,
                "ok": True,
            }
        )
        assert runtime.is_draining(key)
        runtime.handle(
            {
                "type": "membership_report_result",
                "kind": "membership_released",
                "request": replacement,
                "dp_idx": 1,
                "ok": True,
            }
        )
        assert not runtime.is_draining(key)
        current = replacement


def test_an_active_session_cannot_be_replaced() -> None:
    runtime, _adapter, request = _runtime()
    runtime.prepare(request)

    with pytest.raises(ValueError, match="cannot change"):
        runtime.prepare(
            prepare(descriptor(), edge_boot_id="edge-boot-new", session="new")
        )


def test_stale_draining_edge_is_expired_on_every_restart() -> None:
    adapter = _Adapter()
    runtime = lwd_cloud_runtime.LwdCloudMembershipRuntime(
        adapter, dp_idx=1, peer_liveness_timeout_s=10.0
    )
    key = runtime.key(prepare(descriptor()))
    current = prepare(descriptor())

    for restart in range(2):
        replacement = prepare(
            descriptor(),
            edge_boot_id=f"edge-boot-{restart}",
            session=f"session-{restart}",
        )
        runtime.prepare(current)
        runtime.release(current)
        adapter.stale.add("edge-a")
        runtime.poll()

        assert adapter.expired[-1] == key
        assert adapter.removed[-1] == key
        assert adapter.revoked[-1] == key
        assert adapter.timeout_reports[-1] == (current, 1)
        assert not runtime.is_draining(key)
        adapter.stale.clear()
        current = replacement


def test_prepare_without_hello_times_out_and_releases_host_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _Adapter()
    monkeypatch.setattr(lwd_cloud_runtime, "time", __import__("time"), raising=False)
    monkeypatch.setattr(lwd_cloud_runtime.time, "monotonic", lambda: 100.0)
    runtime = lwd_cloud_runtime.LwdCloudMembershipRuntime(
        adapter, dp_idx=1, peer_liveness_timeout_s=10.0
    )
    request = prepare(descriptor())
    key = runtime.key(request)
    runtime.prepare(request)

    monkeypatch.setattr(lwd_cloud_runtime.time, "monotonic", lambda: 111.0)
    runtime.poll()

    assert adapter.retired == [key]
    assert adapter.expired == [key]
    assert adapter.removed == [key]
    assert adapter.revoked == [key]
    assert adapter.timeout_reports == [(request, 1)]
    assert not runtime.is_draining(key)
