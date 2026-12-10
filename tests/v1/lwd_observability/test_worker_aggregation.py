# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import threading
import time
from unittest.mock import patch

from tools.lwd_observability.watchdog import (
    PeerStateServer,
    _discover_worker_states,
    fetch_peer_state,
    run_watchdog,
)


def engine_state(process_state="running"):
    return {
        "schema_version": 1,
        "event": "LAST_STATE",
        "snapshot_status": "complete",
        "process_state": process_state,
        "session_id": "engine-session",
        "wall_time_ns": time.time_ns(),
        "role": "edge",
        "instance_id": 1,
        "worker_rank": None,
        "dp_indices": [0],
        "expected_worker_ranks": [0, 1],
        "pid": 100,
        "hang_timeout_s": 0.05,
        "threads": {},
        "counters": [],
        "local_endpoints": [],
        "peer_endpoints": [],
    }


def worker_state(rank, pid, *, process_state="running", wall_time_ns=None):
    return {
        "schema_version": 1,
        "event": "LAST_STATE",
        "snapshot_status": "complete",
        "process_state": process_state,
        "session_id": f"worker-{pid}-session",
        "wall_time_ns": time.time_ns() if wall_time_ns is None else wall_time_ns,
        "role": "edge",
        "instance_id": 1,
        "worker_rank": rank,
        "dp_indices": [0],
        "pid": pid,
        "hang_timeout_s": 0.05,
        "threads": {},
        "counters": [],
    }


def write_state(root, state):
    directory = root / f"edge-1-{state['pid']}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "last_state.json"
    path.write_text(json.dumps(state), encoding="utf-8")
    return path


def read_report(root, prefix):
    path = next(root.glob(f"{prefix}-*.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def test_worker_discovery_ignores_previous_engine_session(tmp_path):
    engine = engine_state()
    engine["session_started_wall_time_ns"] = 100
    engine_path = write_state(tmp_path, engine)
    write_state(tmp_path, worker_state(0, 200, wall_time_ns=99))
    assert _discover_worker_states(engine, engine_path.parent) == {}

    current = worker_state(0, 201, wall_time_ns=101)
    current_path = write_state(tmp_path, current)

    workers = _discover_worker_states(engine, engine_path.parent)

    assert set(workers) == {0}
    assert workers[0][0]["pid"] == 201
    assert workers[0][1] == current_path.parent


def test_aggregate_keeps_only_newest_pid_per_worker_rank(tmp_path):
    engine = engine_state("stopped")
    engine_path = write_state(tmp_path, engine)
    write_state(tmp_path, worker_state(0, 200, wall_time_ns=10))
    newest = worker_state(0, 201, wall_time_ns=20)
    newest_path = write_state(tmp_path, newest)
    write_state(tmp_path, worker_state(1, 300, wall_time_ns=15))

    run_watchdog(engine_path, engine_path.parent, interval_s=0.005)

    aggregate = json.loads(
        (engine_path.parent / "aggregate_state.json").read_text(encoding="utf-8")
    )
    rendered = (engine_path.parent / "aggregate_state.json").read_text(encoding="utf-8")
    assert rendered.startswith('{\n  "schema_version"')
    assert '\n  "workers"' in rendered
    assert rendered.endswith("\n")
    assert [item["worker_rank"] for item in aggregate["workers"]] == [0, 1]
    assert [item["pid"] for item in aggregate["workers"]] == [201, 300]
    assert aggregate["workers"][0]["state"] == newest
    assert aggregate["workers"][0]["state_directory"] == str(newest_path.parent)
    assert aggregate["session_id"] == engine["session_id"]
    assert not list(engine_path.parent.glob("aggregate_state.tmp"))


def test_stale_worker_dumps_engine_and_every_worker(tmp_path):
    engine = engine_state()
    engine["py_spy_enabled"] = True
    engine_path = write_state(tmp_path, engine)
    worker = worker_state(0, 200, wall_time_ns=1)
    write_state(tmp_path, worker)
    write_state(tmp_path, worker_state(1, 300))

    with patch(
        "tools.lwd_observability.watchdog.dump_process_stack",
        return_value={"enabled": True, "path": "worker-stack"},
    ) as dump_mock:
        run_watchdog(engine_path, engine_path.parent, interval_s=0.005)

    report = read_report(engine_path.parent, "watchdog")
    assert report["status"] == "WATCHDOG_THREAD_HEARTBEAT_TIMEOUT"
    timeout = report["worker_heartbeat_timeouts"][0]
    assert timeout["worker_rank"] == 0
    assert timeout["status"] == "WATCHDOG_HEARTBEAT_TIMEOUT"
    assert dump_mock.call_count == 3
    assert {call.args[0]["pid"] for call in dump_mock.call_args_list} == {100, 200, 300}
    incident = read_report(engine_path.parent, "peer-incident")
    assert incident["local_state"]["workers"][0]["pid"] == 200
    assert len(incident["stack_dump"]["targets"]) == 3
    assert len(list(engine_path.parent.glob("watchdog-*.json"))) == 1


def test_stopped_worker_does_not_trigger_alert(tmp_path):
    engine = engine_state()
    engine_path = write_state(tmp_path, engine)
    write_state(tmp_path, worker_state(0, 200, process_state="stopped", wall_time_ns=1))
    write_state(tmp_path, worker_state(1, 300))

    def stop_engine_after_aggregate(output_dir, aggregate):
        destination = output_dir / "aggregate_state.json"
        destination.write_text(json.dumps(aggregate), encoding="utf-8")
        engine["process_state"] = "stopped"
        engine_path.write_text(json.dumps(engine), encoding="utf-8")

    with (
        patch(
            "tools.lwd_observability.watchdog._write_aggregate_state",
            side_effect=stop_engine_after_aggregate,
        ),
        patch("tools.lwd_observability.watchdog.dump_process_stack") as dump_mock,
    ):
        run_watchdog(engine_path, engine_path.parent, interval_s=0.005)

    assert read_report(engine_path.parent, "watchdog")["status"] == "PROCESS_STOPPED"
    assert not list(engine_path.parent.glob("peer-incident-*.json"))
    dump_mock.assert_not_called()


def test_missing_worker_waits_for_startup_grace(tmp_path):
    engine = engine_state()
    engine["hang_timeout_s"] = 60.0
    engine["py_spy_enabled"] = True
    engine_path = write_state(tmp_path, engine)
    worker = worker_state(1, 300)
    worker["hang_timeout_s"] = 60.0
    worker["py_spy_enabled"] = True
    write_state(tmp_path, worker)
    errors = []

    def run():
        try:
            run_watchdog(
                engine_path,
                engine_path.parent,
                interval_s=0.01,
                startup_timeout_s=0.15,
            )
        except Exception as exc:
            errors.append(exc)

    with patch("tools.lwd_observability.watchdog._retention_s", return_value=0.05):
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        time.sleep(0.05)
        assert not list(engine_path.parent.glob("watchdog-*.json"))
        thread.join(timeout=2)
    assert not thread.is_alive()
    assert errors == []

    report = read_report(engine_path.parent, "watchdog")
    assert report["status"] == "WATCHDOG_THREAD_HEARTBEAT_TIMEOUT"
    assert report["worker_heartbeat_timeouts"] == [
        {
            "worker_rank": 0,
            "status": "WATCHDOG_WORKER_STATE_MISSING",
            "age_seconds": report["worker_heartbeat_timeouts"][0]["age_seconds"],
        }
    ]
    assert report["worker_heartbeat_timeouts"][0]["age_seconds"] >= 0.15
    incident = read_report(engine_path.parent, "peer-incident")
    assert incident["stack_dump"]["enabled"] is True
    assert len(incident["stack_dump"]["targets"]) == 2
    assert all("error" in target for target in incident["stack_dump"]["targets"])


def test_aggregate_server_returns_worker_states(tmp_path):
    engine = engine_state()
    engine["hang_timeout_s"] = 60.0
    engine["local_endpoints"] = [
        {
            "role": "edge",
            "instance_id": 1,
            "connection": {"edge_id": 1, "cloud_id": 2, "dp_idx": 0},
            "worker_rank": None,
            "host": "127.0.0.1",
            "port": 0,
        }
    ]
    engine_path = write_state(tmp_path, engine)
    write_state(tmp_path, worker_state(0, 200))
    write_state(tmp_path, worker_state(1, 300))
    servers = []
    errors = []

    def capture_server(*args, **kwargs):
        server = PeerStateServer(*args, **kwargs)
        servers.append(server)
        return server

    def run():
        try:
            run_watchdog(engine_path, engine_path.parent, interval_s=0.01)
        except Exception as exc:
            errors.append(exc)

    with patch(
        "tools.lwd_observability.watchdog.PeerStateServer",
        side_effect=capture_server,
    ):
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 2
        while not servers or not servers[0].bound_endpoints:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        served = fetch_peer_state(servers[0].bound_endpoints[0], 0.2)
        assert [item["pid"] for item in served["workers"]] == [200, 300]
        engine["process_state"] = "stopped"
        engine_path.write_text(json.dumps(engine), encoding="utf-8")
        thread.join(timeout=2)

    assert not thread.is_alive()
    assert errors == []
