# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.lwd_observability.watchdog import dump_process_stack, run_watchdog


def stack_state():
    return {
        "schema_version": 1,
        "process_state": "running",
        "wall_time_ns": 123,
        "pid": 456,
        "threads": {},
        "counters": [],
        "local_endpoints": [],
        "peer_endpoints": [],
        "py_spy_enabled": True,
        "py_spy_timeout_s": 2.5,
    }


class DumpProcessStackTest(unittest.TestCase):
    def test_disabled_does_not_launch_py_spy(self):
        with patch("tools.lwd_observability.watchdog.subprocess.run") as run_mock:
            self.assertEqual(dump_process_stack({}, Path("unused")), {"enabled": False})
        run_mock.assert_not_called()

    def test_enabled_writes_combined_output_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "reports"
            completed = subprocess.CompletedProcess(
                args=[], returncode=0, stdout="stack\n", stderr="warning\n"
            )
            with patch(
                "tools.lwd_observability.watchdog.subprocess.run",
                return_value=completed,
            ) as run_mock:
                metadata = dump_process_stack(stack_state(), output_dir)

            destination = output_dir / "py-spy-456-123.txt"
            self.assertEqual(
                metadata,
                {
                    "enabled": True,
                    "pid": 456,
                    "worker_rank": None,
                    "path": str(destination),
                },
            )
            self.assertEqual(
                destination.read_text(encoding="utf-8"), "stack\nwarning\n"
            )
            self.assertFalse(list(output_dir.glob("*.tmp")))
            run_mock.assert_called_once_with(
                ["py-spy", "dump", "--pid", "456"],
                capture_output=True,
                text=True,
                timeout=2.5,
                check=False,
            )

    def test_nonzero_exit_records_error_without_dump_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            completed = subprocess.CompletedProcess(
                args=[], returncode=1, stdout="partial", stderr="permission denied"
            )
            with patch(
                "tools.lwd_observability.watchdog.subprocess.run",
                return_value=completed,
            ):
                metadata = dump_process_stack(stack_state(), output_dir)

            self.assertTrue(metadata["enabled"])
            self.assertIn("code 1", metadata["error"])
            self.assertIn("permission denied", metadata["error"])
            self.assertNotIn("path", metadata)
            self.assertFalse(list(output_dir.glob("py-spy-*")))

    def test_timeout_records_error(self):
        with tempfile.TemporaryDirectory() as directory:
            failure = subprocess.TimeoutExpired(cmd=["py-spy"], timeout=2.5)
            with patch(
                "tools.lwd_observability.watchdog.subprocess.run", side_effect=failure
            ):
                metadata = dump_process_stack(stack_state(), Path(directory))

            self.assertTrue(metadata["enabled"])
            self.assertIn("timed out", metadata["error"])
            self.assertNotIn("path", metadata)

    def test_launch_error_records_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "tools.lwd_observability.watchdog.subprocess.run",
                side_effect=OSError("py-spy not found"),
            ):
                metadata = dump_process_stack(stack_state(), Path(directory))

            self.assertEqual(
                metadata,
                {
                    "enabled": True,
                    "pid": 456,
                    "worker_rank": None,
                    "error": "py-spy not found",
                },
            )


class WatchdogPySpyTest(unittest.TestCase):
    def test_py_spy_failure_does_not_prevent_peer_collection(self):
        failures = (
            subprocess.CompletedProcess(
                args=[], returncode=1, stdout="", stderr="dump failed"
            ),
            subprocess.TimeoutExpired(cmd=["py-spy"], timeout=2.5),
        )
        for failure in failures:
            with (
                self.subTest(failure=type(failure).__name__),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                state_path = root / "last_state.json"
                value = stack_state()
                value.update(wall_time_ns=1, hang_timeout_s=0.05)
                state_path.write_text(json.dumps(value), encoding="utf-8")
                events: list[str] = []

                def record_dump(
                    *args, root=root, events=events, failure=failure, **kwargs
                ):
                    self.assertTrue(list(root.glob("watchdog-*.json")))
                    events.append("dump")
                    if isinstance(failure, Exception):
                        raise failure
                    return failure

                def record_collection(*args, events=events, **kwargs):
                    events.append("collection")
                    return [{"collection_status": "ok"}]

                with (
                    patch(
                        "tools.lwd_observability.watchdog.subprocess.run",
                        side_effect=record_dump,
                    ) as run_mock,
                    patch(
                        "tools.lwd_observability.watchdog.collect_peer_states",
                        side_effect=record_collection,
                    ) as collect_mock,
                ):
                    run_watchdog(state_path, root, interval_s=0.01)

                run_mock.assert_called_once()
                collect_mock.assert_called_once()
                self.assertEqual(events, ["dump", "collection"])
                incident_path = next(root.glob("peer-incident-*.json"))
                incident = json.loads(incident_path.read_text(encoding="utf-8"))
                self.assertTrue(incident["stack_dump"]["enabled"])
                self.assertIn("error", incident["stack_dump"]["targets"][0])
                self.assertEqual(incident["peer_states"], [{"collection_status": "ok"}])


if __name__ == "__main__":
    unittest.main()
