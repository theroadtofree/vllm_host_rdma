# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from tools.lwd_observability.watchdog import (
    STALE_STATE_NOTE,
    PeerStateServer,
    StateError,
    analyze_state,
    collect_peer_states,
    fetch_peer_state,
    main,
    run_watchdog,
)


def last_state(process_state="running"):
    return {
        "schema_version": 1,
        "event": "LAST_STATE",
        "snapshot_status": "complete",
        "process_state": process_state,
        "session_id": "test-session",
        "wall_time_ns": 10_000_000_000,
        "role": "edge",
        "worker_rank": None,
        "dp_indices": [0],
        "threads": {"engine": {"state": "waiting"}},
        "counters": [{"channel": "UP", "send_done_total": 2}],
    }


def endpoint(port, *, role="edge", instance_id=1):
    return {
        "role": role,
        "instance_id": instance_id,
        "connection": {"edge_id": 1, "cloud_id": 2, "dp_idx": 0},
        "worker_rank": None,
        "host": "127.0.0.1",
        "port": port,
    }


class WatchdogTest(unittest.TestCase):
    def test_fresh_state_is_healthy(self):
        report = analyze_state(last_state(), now_ns=11_000_000_000)
        self.assertEqual(report["status"], "HEALTHY")
        self.assertEqual(report["snapshot_status"], "fresh")
        self.assertEqual(report["age_seconds"], 1.0)

    def test_stale_state_reports_last_persisted_evidence(self):
        report = analyze_state(last_state(), timeout_s=30.0, now_ns=41_000_000_000)
        self.assertEqual(report["status"], "WATCHDOG_HEARTBEAT_TIMEOUT")
        self.assertEqual(report["snapshot_status"], "stale_last_state")
        self.assertEqual(report["age_seconds"], 31.0)
        self.assertEqual(report["threads"], last_state()["threads"])
        self.assertEqual(report["counters"], last_state()["counters"])
        self.assertEqual(report["note"], STALE_STATE_NOTE)

    def test_stale_engine_thread_is_detected_with_fresh_state_file(self):
        state = last_state()
        state["threads"]["engine"] = {
            "state": "schedule",
            "last_heartbeat_at_ns": 1_000_000_000,
            "last_progress_at_ns": 900_000_000,
        }
        report = analyze_state(
            state,
            timeout_s=1.0,
            now_ns=10_500_000_000,
            monotonic_now_ns=3_000_000_000,
        )
        self.assertEqual(report["status"], "WATCHDOG_THREAD_HEARTBEAT_TIMEOUT")
        self.assertEqual(report["snapshot_status"], "fresh")
        self.assertEqual(report["stale_threads"][0]["component"], "engine")
        self.assertEqual(report["stale_threads"][0]["heartbeat_age_seconds"], 2.0)

    def test_activity_only_component_does_not_false_alarm_when_idle(self):
        state = last_state()
        state["threads"]["ucx_io_activity"] = {"last_heartbeat_at_ns": 0}
        report = analyze_state(
            state,
            now_ns=11_000_000_000,
            monotonic_now_ns=999_000_000_000,
        )
        self.assertEqual(report["status"], "HEALTHY")
        self.assertEqual(report["stale_threads"], [])

    def test_stopped_process_is_not_a_heartbeat_timeout(self):
        report = analyze_state(last_state("stopped"), now_ns=100_000_000_000)
        self.assertEqual(report["status"], "PROCESS_STOPPED")
        self.assertNotEqual(report["snapshot_status"], "stale_last_state")

    def test_malformed_state_and_timeout_are_rejected(self):
        missing_time = last_state()
        del missing_time["wall_time_ns"]
        bad_counters = last_state()
        bad_counters["counters"] = {}
        states: list[Any] = [missing_time, bad_counters, []]
        for state in states:
            with self.subTest(state=state), self.assertRaises(StateError):
                analyze_state(state)
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), self.assertRaises(StateError):
                analyze_state(last_state(), timeout)


class ResidentWatchdogTest(unittest.TestCase):
    def test_alert_writes_joint_incident_and_retains_local_server(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_path = root / "last_state.json"
            peer_path = root / "peer_state.json"
            peer_value = last_state()
            peer_value.update(role="cloud", instance_id=2, worker_rank=None)
            peer_path.write_text(json.dumps(peer_value), encoding="utf-8")

            with PeerStateServer(
                peer_path, [endpoint(0, role="cloud", instance_id=2)]
            ) as peer_server:
                value = last_state()
                value.update(
                    wall_time_ns=1,
                    instance_id=1,
                    worker_rank=None,
                    hang_timeout_s=1.0,
                    peer_state_timeout_s=0.2,
                    local_endpoints=[endpoint(0)],
                    peer_endpoints=peer_server.bound_endpoints,
                )
                state_path.write_text(json.dumps(value), encoding="utf-8")

                created_servers = []
                server_class = PeerStateServer
                real_collect = collect_peer_states

                def capture_server(*args, **kwargs):
                    server = server_class(*args, **kwargs)
                    created_servers.append(server)
                    return server

                def collect_after_local_report(*args, **kwargs):
                    self.assertTrue(list(root.glob("watchdog-*.json")))
                    return real_collect(*args, **kwargs)

                errors: list[Exception] = []
                with (
                    patch(
                        "tools.lwd_observability.watchdog.PeerStateServer",
                        side_effect=capture_server,
                    ),
                    patch(
                        "tools.lwd_observability.watchdog.collect_peer_states",
                        side_effect=collect_after_local_report,
                    ) as collect_mock,
                ):
                    thread = threading.Thread(
                        target=lambda: self._run_watchdog(state_path, root, errors),
                        daemon=True,
                    )
                    thread.start()
                    deadline = time.monotonic() + 2
                    while not list(root.glob("peer-incident-*.json")):
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.01)

                    self.assertTrue(thread.is_alive())
                    self.assertEqual(len(created_servers), 1)
                    local = created_servers[0].bound_endpoints[0]
                    self.assertEqual(
                        fetch_peer_state(local, 0.2), dict(value, workers=[])
                    )
                    thread.join(timeout=3)

                self.assertFalse(thread.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(created_servers[0].bound_addresses, [])
                collect_mock.assert_called_once()
                incident_path = next(root.glob("peer-incident-*.json"))
                incident = json.loads(incident_path.read_text(encoding="utf-8"))
                self.assertEqual(incident["event"], "PEER_STATE_COLLECTION")
                self.assertEqual(incident["trigger"], "WATCHDOG_HEARTBEAT_TIMEOUT")
                self.assertEqual(incident["local_state"], dict(value, workers=[]))
                self.assertEqual(incident["stack_dump"], {"enabled": False})
                self.assertEqual(len(incident["peer_states"]), 1)
                self.assertEqual(incident["peer_states"][0]["collection_status"], "ok")
                self.assertGreater(incident["collected_at_ns"], 0)

    def test_corrupted_state_uses_last_valid_endpoints_for_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_path = root / "last_state.json"
            peer_path = root / "peer.json"
            peer_value = last_state()
            peer_value.update(role="cloud", instance_id=2)
            peer_path.write_text(json.dumps(peer_value), encoding="utf-8")
            with PeerStateServer(
                peer_path, [endpoint(0, role="cloud", instance_id=2)]
            ) as peer_server:
                value = last_state()
                value.update(
                    wall_time_ns=time.time_ns(),
                    hang_timeout_s=0.2,
                    local_endpoints=[],
                    peer_endpoints=peer_server.bound_endpoints,
                )
                state_path.write_text(json.dumps(value), encoding="utf-8")
                thread = threading.Thread(
                    target=lambda: self._run_watchdog(state_path, root, []),
                    daemon=True,
                )
                thread.start()
                time.sleep(0.05)
                state_path.write_text("not json", encoding="utf-8")
                deadline = time.monotonic() + 2
                while not list(root.glob("peer-incident-*.json")):
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)
                incident_path = next(root.glob("peer-incident-*.json"))
                incident = json.loads(incident_path.read_text(encoding="utf-8"))
                self.assertEqual(incident["trigger"], "WATCHDOG_STATE_ERROR")
                self.assertEqual(
                    incident["local_state"]["last_valid_state"]["session_id"],
                    value["session_id"],
                )
                self.assertEqual(incident["peer_states"][0]["collection_status"], "ok")
                thread.join(timeout=2)
                self.assertFalse(thread.is_alive())

    def test_first_read_error_is_retried_before_stopped(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "tools.lwd_observability.watchdog.load_state",
                side_effect=[StateError("temporary read error"), last_state("stopped")],
            ) as load_mock,
        ):
            run_watchdog(
                Path(directory) / "last_state.json",
                Path(directory),
                interval_s=0.01,
            )
        self.assertEqual(load_mock.call_count, 2)

    def test_missing_state_uses_startup_timeout_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch(
                "tools.lwd_observability.watchdog.load_state",
                side_effect=FileNotFoundError("missing"),
            ):
                run_watchdog(
                    root / "last_state.json",
                    root,
                    interval_s=0.01,
                    startup_timeout_s=0.05,
                )
            report = json.loads(next(root.glob("watchdog-*.json")).read_text())
            self.assertEqual(report["status"], "WATCHDOG_STATE_MISSING")

    @staticmethod
    def _run_watchdog(state_path, output_dir, errors):
        try:
            run_watchdog(state_path, output_dir, interval_s=0.02)
        except Exception as exc:  # Surface thread failures in the test thread.
            errors.append(exc)

    def test_stopped_process_exits_without_peer_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_path = root / "last_state.json"
            value = last_state("stopped")
            value.update(
                local_endpoints=[endpoint(0)],
                peer_endpoints=[endpoint(9, role="cloud", instance_id=2)],
            )
            state_path.write_text(json.dumps(value), encoding="utf-8")
            with (
                patch(
                    "tools.lwd_observability.watchdog.collect_peer_states"
                ) as collect_mock,
                patch(
                    "tools.lwd_observability.watchdog.dump_process_stack"
                ) as dump_mock,
            ):
                run_watchdog(state_path, root, interval_s=0.01)
            collect_mock.assert_not_called()
            dump_mock.assert_not_called()
            self.assertFalse(list(root.glob("peer-incident-*.json")))
            report_path = next(root.glob("watchdog-*.json"))
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "PROCESS_STOPPED")


class WatchdogCommandLineTest(unittest.TestCase):
    def test_stale_alert_exits_zero_and_writes_output(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "last_state.json"
            output = Path(directory) / "report.json"
            value = last_state()
            value["wall_time_ns"] = 1
            state.write_text(json.dumps(value), encoding="utf-8")
            result = main(["--state", str(state), "--output", str(output)])
            self.assertEqual(result, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "WATCHDOG_HEARTBEAT_TIMEOUT")

    def test_healthy_cli_uses_wall_clock_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "last_state.json"
            value = last_state()
            value["wall_time_ns"] = time.time_ns()
            state.write_text(json.dumps(value), encoding="utf-8")
            output = Path(directory) / "report.json"
            result = main(["--state", str(state), "--output", str(output)])
            self.assertEqual(result, 0)

    def test_malformed_json_exits_two(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "last_state.json"
            state.write_text("not json", encoding="utf-8")
            self.assertEqual(main(["--state", str(state)]), 2)


if __name__ == "__main__":
    unittest.main()
