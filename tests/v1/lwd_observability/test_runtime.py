# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
import threading
import time
import types
from pathlib import Path

from vllm.config.lwd import LwdConnectionId
from vllm.config.lwd.topology import LwdObservabilityConfig
from vllm.v1.lwd_observability.runtime import LwdObservability


def _config(tmp_path, interval=60.0):
    return LwdObservabilityConfig(
        enabled=True,
        state_interval_s=interval,
        snapshot_directory=str(tmp_path),
    )


def test_observability_is_opt_in(tmp_path):
    assert LwdObservabilityConfig().hang_timeout_s == 600.0
    runtime = LwdObservability()
    runtime.configure(
        LwdObservabilityConfig(snapshot_directory=str(tmp_path)),
        role="edge",
        instance_id=0,
    )
    connection = LwdConnectionId(edge_id=0, cloud_id=1, dp_idx=0)
    runtime.count(connection, "UP", "SEND_DONE")
    assert runtime.snapshot("disabled") is None
    assert not list(tmp_path.iterdir())


def test_shutdown_writes_counters_and_stopped_state(tmp_path):
    runtime = LwdObservability()
    connection = LwdConnectionId(edge_id=0, cloud_id=1, dp_idx=0)
    runtime.configure(_config(tmp_path, interval=0.01), role="edge", instance_id=0)
    runtime.heartbeat("engine", progress=True, state="test")
    runtime.count(connection, "UP", "SEND_POSTED", 7)
    incident = runtime.snapshot("TEST_FATAL")
    assert incident is not None

    payload = json.loads(incident.read_text())
    rendered = incident.read_text()
    assert rendered.startswith('{\n  "schema_version"')
    assert rendered.endswith("\n")
    assert payload["reason"] == "TEST_FATAL"
    assert payload["session_id"]
    assert payload["threads"]["engine"]["state"] == "test"
    up = next(item for item in payload["counters"] if item["channel"] == "UP")
    assert up["send_posted_total"] == 1

    state_path = next(tmp_path.glob("edge-0-*/last_state.json"))
    runtime.shutdown()
    stopped = json.loads(state_path.read_text())
    assert stopped["process_state"] == "stopped"
    assert stopped["counters"][0]["send_posted_total"] == 1


def test_late_monitor_write_cannot_overwrite_stopped(tmp_path, monkeypatch):
    runtime = LwdObservability()
    runtime.configure(_config(tmp_path), role="edge", instance_id=0)
    state_path = next(tmp_path.glob("edge-0-*/last_state.json"))
    monkeypatch.setattr(runtime, "_stop_watchdog", lambda: runtime._write_last_state())
    runtime.shutdown()
    assert json.loads(state_path.read_text())["process_state"] == "stopped"


def test_unhandled_exception_hooks_write_incidents_and_restore(tmp_path, monkeypatch):
    previous = []
    main_hook = lambda *args: previous.append(("main", args))
    thread_hook = lambda args: previous.append(("thread", args))
    monkeypatch.setattr(sys, "excepthook", main_hook)
    monkeypatch.setattr(threading, "excepthook", thread_hook)
    runtime = LwdObservability()
    runtime.configure(_config(tmp_path), role="edge", instance_id=0)
    try:
        sys.excepthook(RuntimeError, RuntimeError("main-boom"), None)
        threading.excepthook(
            types.SimpleNamespace(
                thread=types.SimpleNamespace(name="worker-test"),
                exc_type=ValueError,
                exc_value=ValueError("thread-boom"),
                exc_traceback=None,
            )
        )
        incidents = [
            json.loads(path.read_text())
            for path in tmp_path.glob("edge-0-*/incident-*.json")
        ]
        reasons = {payload["reason"] for payload in incidents}
        assert "UNHANDLED_EXCEPTION RuntimeError: main-boom" in reasons
        assert any(
            reason.startswith("UNHANDLED_THREAD_EXCEPTION thread=worker-test")
            for reason in reasons
        )
        assert [item[0] for item in previous] == ["main", "thread"]
    finally:
        runtime.shutdown()
    assert sys.excepthook is main_hook
    assert threading.excepthook is thread_hook


def test_resident_watchdog_automatically_writes_timeout_report(tmp_path):
    runtime = LwdObservability()
    runtime.configure(
        LwdObservabilityConfig(
            enabled=True,
            state_interval_s=60.0,
            hang_timeout_s=0.05,
            snapshot_directory=str(tmp_path),
        ),
        role="edge",
        instance_id=0,
    )
    try:
        deadline = time.monotonic() + 5.0
        reports: list[Path] = []
        while time.monotonic() < deadline and not reports:
            reports = list(tmp_path.glob("edge-0-*/watchdog-*.json"))
            time.sleep(0.05)
        assert reports
        report = json.loads(reports[0].read_text())
        assert report["status"] == "WATCHDOG_HEARTBEAT_TIMEOUT"
        assert report["snapshot_status"] == "stale_last_state"
    finally:
        runtime.shutdown()


def test_seqno_advances_trigger_state_flush(tmp_path):
    runtime = LwdObservability()
    connection = LwdConnectionId(edge_id=0, cloud_id=1, dp_idx=0)
    runtime.configure(_config(tmp_path), role="edge", instance_id=0)
    state_path = next(tmp_path.glob("edge-0-*/last_state.json"))
    try:
        runtime.count(connection, "UP", "SEND_POSTED", 7)
        deadline = time.monotonic() + 3.0
        state = {}
        while time.monotonic() < deadline:
            try:
                state = json.loads(state_path.read_text())
            except OSError:
                time.sleep(0.02)
                continue
            if state["counters"] and state["counters"][0]["last_data_seqno"] == 7:
                break
            time.sleep(0.02)
        assert state["counters"][0]["last_data_seqno"] == 7
        previous_wall_time = state["wall_time_ns"]
        runtime.count(connection, "UP", "SEND_DONE", 7)
        runtime.count(connection, "UP", "SEND_POSTED", 6)
        time.sleep(1.1)
        assert json.loads(state_path.read_text())["wall_time_ns"] == previous_wall_time
    finally:
        runtime.shutdown()


def test_keepalive_updates_timestamp_without_business_progress(tmp_path):
    runtime = LwdObservability()
    runtime.configure(_config(tmp_path, interval=0.05), role="edge", instance_id=0)
    state_path = next(tmp_path.glob("edge-0-*/last_state.json"))
    try:
        first = json.loads(state_path.read_text())["wall_time_ns"]
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            current = json.loads(state_path.read_text())["wall_time_ns"]
            if current > first:
                break
            time.sleep(0.02)
        assert current > first
    finally:
        runtime.shutdown()


def test_periodic_state_and_queued_fatal(tmp_path):
    runtime = LwdObservability()
    connection = LwdConnectionId(edge_id=0, cloud_id=1, dp_idx=0)
    runtime.configure(_config(tmp_path, interval=0.01), role="cloud", instance_id=1)
    state_path = next(tmp_path.glob("cloud-1-*/last_state.json"))
    runtime.count(connection, "UP", "RECV_POSTED")
    runtime.request_snapshot("PRE_RECV_FAILURE")

    deadline = time.monotonic() + 3.0
    payload = {}
    while time.monotonic() < deadline:
        payload = json.loads(state_path.read_text())
        if payload.get("counters") and payload["counters"][0]["recv_posted_total"] == 1:
            break
        time.sleep(0.02)
    runtime.shutdown()

    assert payload["event"] == "LAST_STATE"
    assert payload["counters"][0]["recv_posted_total"] == 1
    incidents = list(state_path.parent.glob("incident-*.json"))
    assert any(
        json.loads(path.read_text())["reason"] == "PRE_RECV_FAILURE"
        for path in incidents
    )
