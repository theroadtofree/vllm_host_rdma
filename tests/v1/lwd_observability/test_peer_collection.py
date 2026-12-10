# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import socket
import tempfile
import unittest
import urllib.request
from pathlib import Path

from tools.lwd_observability.watchdog import (
    PEER_STATE_PATH,
    PeerStateServer,
    StateError,
    _load_session_history,
    _save_session_history,
    _session_history_path,
    collect_peer_states,
    fetch_peer_state,
)


def endpoint(port, *, role="cloud", instance_id=2, worker_rank=None):
    return {
        "role": role,
        "instance_id": instance_id,
        "connection": {"edge_id": 1, "cloud_id": 2, "dp_idx": 0},
        "worker_rank": worker_rank,
        "host": "127.0.0.1",
        "port": port,
    }


def peer_state():
    return {
        "schema_version": 1,
        "session_id": "test-session",
        "role": "cloud",
        "instance_id": 2,
        "worker_rank": None,
        "dp_indices": [0],
        "process_state": "running",
        "wall_time_ns": 1,
        "threads": {},
        "counters": [],
    }


class PeerCollectionTest(unittest.TestCase):
    def test_local_server_reads_current_state_and_deduplicates_bind(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "last_state.json"
            state_path.write_text(json.dumps(peer_state()), encoding="utf-8")
            local = endpoint(0)
            with PeerStateServer(state_path, [local, dict(local)]) as server:
                self.assertEqual(len(server.bound_addresses), 1)
                served = server.bound_endpoints[0]
                self.assertGreater(served["port"], 0)
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{served['port']}{PEER_STATE_PATH}",
                    timeout=1,
                ) as response:
                    self.assertEqual(json.load(response), peer_state())
                self.assertEqual(fetch_peer_state(served, 1), peer_state())

                updated = peer_state()
                updated["wall_time_ns"] = 2
                state_path.write_text(json.dumps(updated), encoding="utf-8")
                self.assertEqual(fetch_peer_state(served, 1), updated)
            self.assertEqual(server.bound_addresses, [])

    def test_concurrent_collection_includes_successes_and_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "last_state.json"
            state_path.write_text(json.dumps(peer_state()), encoding="utf-8")
            with PeerStateServer(state_path, [endpoint(0)]) as server:
                healthy = server.bound_endpoints[0]
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    unavailable_port = sock.getsockname()[1]
                unavailable = endpoint(unavailable_port, instance_id=3)
                results = collect_peer_states(
                    [healthy, unavailable, healthy], timeout_s=0.2, max_workers=2
                )

                self.assertEqual(len(results), 3)
                self.assertEqual(
                    [result["collection_status"] for result in results],
                    ["ok", "error", "ok"],
                )
                self.assertEqual(results[0]["state"], peer_state())
                self.assertIn("error", results[1])
                self.assertNotIn("state", results[1])
                for result, requested in zip(
                    results, [healthy, unavailable, healthy], strict=True
                ):
                    self.assertEqual(result["endpoint"], requested)
                    self.assertGreater(result["collected_at_ns"], 0)

    def test_session_change_is_marked_not_ok(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "last_state.json"
            state_path.write_text(json.dumps(peer_state()), encoding="utf-8")
            with PeerStateServer(state_path, [endpoint(0)]) as server:
                healthy = server.bound_endpoints[0]
                known_sessions = {
                    (
                        healthy["role"],
                        healthy["instance_id"],
                        healthy["connection"]["dp_idx"],
                        healthy["worker_rank"],
                        healthy["host"],
                        healthy["port"],
                    ): "previous-session"
                }
                result = collect_peer_states(
                    [healthy], timeout_s=0.2, known_sessions=known_sessions
                )[0]
                self.assertEqual(result["collection_status"], "session_changed")
                self.assertEqual(result["session_status"], "changed")
                self.assertEqual(result["previous_session_id"], "previous-session")

    def test_session_history_is_loaded_for_restart_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = peer_state()
            output_dir = root / "cloud-2-99"
            healthy = endpoint(6000)
            _save_session_history(
                state,
                output_dir,
                [
                    {
                        "endpoint": healthy,
                        "session_id": "old-session",
                        "collection_status": "ok",
                    }
                ],
            )
            known = _load_session_history(state, output_dir)
            self.assertEqual(len(known), 1)
            self.assertEqual(next(iter(known.values())), "old-session")
            rendered = _session_history_path(state, output_dir).read_text()
            self.assertTrue(rendered.startswith("[\n  {"))
            self.assertTrue(rendered.endswith("\n"))

    def test_failed_peer_does_not_erase_session_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = peer_state()
            output_dir = root / "cloud-2-99"
            healthy = endpoint(6000)
            _save_session_history(
                state,
                output_dir,
                [
                    {
                        "endpoint": healthy,
                        "session_id": "old-session",
                        "collection_status": "ok",
                    }
                ],
            )
            _save_session_history(
                state,
                output_dir,
                [
                    {
                        "endpoint": healthy,
                        "collection_status": "error",
                        "error": "timeout",
                    }
                ],
            )
            known = _load_session_history(state, output_dir)
            self.assertEqual(next(iter(known.values())), "old-session")

    def test_session_history_is_isolated_by_instance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = peer_state()
            second = peer_state()
            second["instance_id"] = 99
            output_dir = root / "cloud-2-99"
            healthy = endpoint(6000)
            for state, session in (
                (first, "first-session"),
                (second, "second-session"),
            ):
                _save_session_history(
                    state,
                    output_dir,
                    [
                        {
                            "endpoint": healthy,
                            "session_id": session,
                            "collection_status": "ok",
                        }
                    ],
                )
            self.assertEqual(
                next(iter(_load_session_history(first, output_dir).values())),
                "first-session",
            )
            self.assertEqual(
                next(iter(_load_session_history(second, output_dir).values())),
                "second-session",
            )

    def test_fetch_rejects_oversized_or_mismatched_state(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "last_state.json"
            state_path.write_text(json.dumps(peer_state()), encoding="utf-8")
            with PeerStateServer(state_path, [endpoint(0)]) as server:
                served = server.bound_endpoints[0]
                mismatch = dict(served, instance_id=99)
                with self.assertRaisesRegex(StateError, "instance_id"):
                    fetch_peer_state(mismatch, 1)
                wrong_dp = dict(served)
                wrong_dp["connection"] = {
                    "edge_id": 1,
                    "cloud_id": 2,
                    "dp_idx": 1,
                }
                with self.assertRaisesRegex(StateError, "dp_indices"):
                    fetch_peer_state(wrong_dp, 1)
                state_path.write_bytes(b" " * (2 * 1024 * 1024 + 1))
                with self.assertRaises(StateError):
                    fetch_peer_state(served, 1)


if __name__ == "__main__":
    unittest.main()
