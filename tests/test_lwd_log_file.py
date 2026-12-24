# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Behaviour of the host-shared LWD file log: rotation, retention, wiring."""

import gzip
import logging
import os
import socket
import time
from pathlib import Path
from typing import Any

import pytest

import vllm.lwd_log_file as log_file
import vllm.lwd_logger as lwd_logger_mod
from vllm.logger import _FORMAT as _VLLM_FORMAT
from vllm.lwd_log_file import (
    LwdLogFileHandler,
    LwdLogFileSink,
    LwdLogFileSpec,
    _drop_old_runs,
)
from vllm.lwd_logger import _FORMAT as _LWD_FORMAT
from vllm.lwd_logger import attach_lwd_log_file_handlers

RUN_STAMP = "20260101T000000"


def _spec(tmp_path: Path, **overrides: Any) -> LwdLogFileSpec:
    params: dict[str, Any] = {
        "log_dir": tmp_path,
        "process_kind": "engine_core",
        "role": "edge",
        "instance_id": 0,
        "run_stamp": RUN_STAMP,
        "max_file_bytes": 1024 * 1024,
    }
    params.update(overrides)
    return LwdLogFileSpec(**params)


def _wait_for(predicate: Any, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _read_gzip(path: Path) -> str:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return handle.read()


def _rotated(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.log.gz"))


def test_all_processes_share_one_file_name(tmp_path: Path) -> None:
    """The name carries role/instance/host, never the pid: one file per host."""
    owner = LwdLogFileSink(_spec(tmp_path), is_owner=True)
    worker = LwdLogFileSink(_spec(tmp_path, process_kind="worker"), is_owner=False)
    try:
        assert owner.start()
        assert worker.start()
        assert owner.path is not None
        assert worker.path == owner.path
        expected = f"lwd-edge-i0-{socket.gethostname()}.log"
        assert owner.path.name == expected
    finally:
        worker.close()
        owner.close()


def test_owner_rotates_and_compresses(tmp_path: Path, monkeypatch: Any) -> None:
    """Past the size limit the owner replaces the file and gzips the segment."""
    monkeypatch.setattr(log_file, "MAINTENANCE_INTERVAL_S", 0.01)
    monkeypatch.setattr(log_file, "COMPRESS_QUIET_S", 0)
    sink = LwdLogFileSink(_spec(tmp_path, max_file_bytes=400), True)
    assert sink.start()
    try:
        for index in range(20):
            sink.write_line(f"record {index:02d} " + "x" * 180, logging.INFO)
        assert _wait_for(lambda: len(_rotated(tmp_path)) >= 1)
    finally:
        sink.close()

    archives = _rotated(tmp_path)
    assert archives
    assert all(
        (parsed := log_file._parse_file_name(path.name)) is not None
        and parsed.timestamp is not None
        for path in archives
    )
    assert sink.path is not None
    assert not list(tmp_path.glob("*.pending"))
    surviving = sink.path.read_text() + "".join(_read_gzip(path) for path in archives)
    assert "record 00 " in surviving
    assert "record 19 " in surviving


def test_run_archives_follow_age_and_size_limits(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Legacy age falls back to mtime; size eviction order uses sequence."""
    base = "lwd-edge-i0-host"
    active = tmp_path / f"{base}.log"
    active.write_text("active")
    now = time.time()
    recent_stamp = log_file._timestamp_compact()
    old = tmp_path / f"{base}.0001.log.gz"
    old.write_bytes(b"x" * 100)
    os.utime(old, (now - log_file.MAX_RUN_FILE_AGE_S - 60,) * 2)
    second = tmp_path / f"{base}.0002.{recent_stamp}.log.gz"
    second.write_bytes(b"x" * 100)
    os.utime(second, (now, now))
    third = tmp_path / f"{base}.0003.{recent_stamp}.log.gz"
    third.write_bytes(b"x" * 100)
    os.utime(third, (now - 60, now - 60))
    monkeypatch.setattr(log_file, "MAX_RUN_ARCHIVE_BYTES", 150)

    log_file._prune_run_archives(tmp_path)

    assert not old.exists()
    assert not second.exists()
    assert third.exists()
    assert active.exists()


def test_archive_age_uses_filename_timestamp(tmp_path: Path, monkeypatch: Any) -> None:
    """Filename completion time overrides mtime for age, old files use mtime."""
    base = "lwd-edge-i0-host"
    now = time.time()
    stale = tmp_path / f"{base}.0001.20200101T000000.log.gz"
    stale.write_bytes(b"x" * 100)
    os.utime(stale, (now, now))
    fresh_stamp = log_file._timestamp_compact()
    fresh = tmp_path / f"{base}.0002.{fresh_stamp}.log.gz"
    fresh.write_bytes(b"x" * 100)
    old_mtime = now - log_file.MAX_RUN_FILE_AGE_S - 60
    os.utime(fresh, (old_mtime, old_mtime))
    legacy = tmp_path / f"{base}.0003.log.gz"
    legacy.write_bytes(b"x" * 100)
    os.utime(legacy, (old_mtime, old_mtime))

    log_file._prune_run_archives(tmp_path)

    assert not stale.exists()
    assert fresh.exists()
    assert not legacy.exists()


def test_run_size_limit_includes_active_file(tmp_path: Path, monkeypatch: Any) -> None:
    """The active log file counts toward the run size budget but is not deleted."""
    base = "lwd-edge-i0-host"
    active = tmp_path / f"{base}.log"
    active.write_bytes(b"a" * 100)
    recent_stamp = log_file._timestamp_compact()
    archive = tmp_path / f"{base}.0001.{recent_stamp}.log.gz"
    archive.write_bytes(b"x" * 100)
    monkeypatch.setattr(log_file, "MAX_RUN_ARCHIVE_BYTES", 150)

    log_file._prune_run_archives(tmp_path)

    assert not archive.exists()
    assert active.exists()


def test_owner_prunes_old_runs_on_interval(tmp_path: Path, monkeypatch: Any) -> None:
    """The maintenance thread also applies the all-run limits at runtime."""
    monkeypatch.setattr(log_file, "MAINTENANCE_INTERVAL_S", 0.01)
    monkeypatch.setattr(log_file, "PRUNE_INTERVAL_S", 0.05)
    monkeypatch.setattr(log_file, "RUN_DIR_MIN_AGE_S", 0)
    sink = LwdLogFileSink(_spec(tmp_path), is_owner=True)
    assert sink.start()
    try:
        stale_run = tmp_path / "20200101T000000"
        stale_run.mkdir()
        stale_file = stale_run / "old.log"
        stale_file.write_text("x")
        old = time.time() - log_file.MAX_RUN_DIR_AGE_S - 60
        os.utime(stale_file, (old, old))
        os.utime(stale_run, (old, old))
        assert _wait_for(lambda: not stale_run.exists())
    finally:
        sink.close()


def test_owner_prunes_on_interval(tmp_path: Path, monkeypatch: Any) -> None:
    """The maintenance thread runs the prune scan on its own period."""
    monkeypatch.setattr(log_file, "MAINTENANCE_INTERVAL_S", 0.01)
    monkeypatch.setattr(log_file, "PRUNE_INTERVAL_S", 0.05)
    sink = LwdLogFileSink(_spec(tmp_path), is_owner=True)
    assert sink.start()
    try:
        old = tmp_path / "lwd-edge-i0-host.0001.20200101T000000.log.gz"
        old.write_bytes(b"x" * 100)
        assert _wait_for(lambda: not old.exists())
    finally:
        sink.close()


def test_non_owner_follows_the_owner_rotation(tmp_path: Path) -> None:
    """A process that does not rotate reopens the new file on its next record."""
    spec = _spec(tmp_path)
    owner = LwdLogFileSink(spec, is_owner=True)
    worker = LwdLogFileSink(spec, is_owner=False)
    assert owner.start()
    assert worker.start()
    try:
        owner.write_line("owner before rotation", logging.WARNING)
        worker.write_line("worker before rotation", logging.WARNING)
        assert owner.path is not None
        assert _wait_for(lambda: "worker before rotation" in owner.path.read_text())

        segment = log_file._rotate_active(spec, socket.gethostname())

        owner.write_line("owner after rotation", logging.WARNING)
        worker.write_line("worker after rotation", logging.WARNING)
        assert _wait_for(
            lambda: "worker after rotation" in owner.path.read_text()
            and "owner after rotation" in owner.path.read_text()
        )
        assert "worker before rotation" in segment.read_text()
    finally:
        worker.close()
        owner.close()


def test_second_owner_gives_up_the_file(tmp_path: Path) -> None:
    """Only one process per host may rotate; the other one just appends."""
    first = LwdLogFileSink(_spec(tmp_path), is_owner=True)
    second = LwdLogFileSink(_spec(tmp_path), is_owner=True)
    try:
        assert first.start()
        assert first.is_owner
        assert second.start()
        assert not second.is_owner
    finally:
        second.close()
        first.close()


def test_run_directories_older_than_limit_are_deleted(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A new service start deletes start directories past the age limit."""
    monkeypatch.setattr(log_file, "RUN_DIR_MIN_AGE_S", 0)
    old_time = time.time() - log_file.MAX_RUN_DIR_AGE_S - 60
    for stamp in (
        "20260101T000000",
        "20260102T000000",
        "20260103T000000",
        "20260104T000000",
    ):
        run = tmp_path / stamp
        run.mkdir()
        log = run / "lwd-edge-i0-host.log"
        log.write_text("x")
        if stamp < "20260103T000000":
            os.utime(log, (old_time, old_time))
            os.utime(run, (old_time, old_time))

    _drop_old_runs(tmp_path, "20260104T000000")

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "20260103T000000",
        "20260104T000000",
    ]


def test_recent_run_directory_is_never_deleted(tmp_path: Path) -> None:
    """A directory another process may still write to is left alone."""
    for stamp in (
        "20260101T000000",
        "20260102T000000",
        "20260103T000000",
        "20260104T000000",
    ):
        run = tmp_path / stamp
        run.mkdir()
        (run / "lwd-edge-i0-host.log").write_text("x")

    _drop_old_runs(tmp_path, "20260104T000000")

    assert len(list(tmp_path.iterdir())) == 4


def test_run_directories_over_total_size_drop_oldest(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Past the total size limit the oldest start directories are removed."""
    monkeypatch.setattr(log_file, "RUN_DIR_MIN_AGE_S", 0)
    monkeypatch.setattr(log_file, "MAX_RUN_DIRS_TOTAL_BYTES", 150)
    old_time = time.time() - 3600
    for stamp in (
        "20260101T000000",
        "20260102T000000",
        "20260103T000000",
        "20260104T000000",
    ):
        run = tmp_path / stamp
        run.mkdir()
        log = run / "lwd-edge-i0-host.log"
        log.write_bytes(b"x" * 100)
        os.utime(log, (old_time, old_time))
        os.utime(run, (old_time, old_time))

    _drop_old_runs(tmp_path, "20260104T000000")

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "20260104T000000",
    ]


def test_lwd_level_gates_console_and_file(tmp_path: Path, monkeypatch: Any) -> None:
    """VLLM_LWD_LOG_LEVEL sets the console and file level of `lwd_logger`."""
    monkeypatch.setenv("VLLM_LWD_LOG_LEVEL", "INFO")
    sink = LwdLogFileSink(_spec(tmp_path), is_owner=True)
    assert sink.start()
    vllm_logger = logging.getLogger("vllm")
    lwd_logger = logging.getLogger("lwd")
    handlers = [
        LwdLogFileHandler(sink, logging.INFO, _LWD_FORMAT),
        LwdLogFileHandler(sink, log_file.VLLM_FILE_LEVEL, _VLLM_FORMAT),
    ]
    previous_levels = (
        vllm_logger.level,
        lwd_logger.level,
        [(handler, handler.level) for handler in lwd_logger.handlers],
    )
    attach_lwd_log_file_handlers(*handlers)
    try:
        assert lwd_logger.level == logging.INFO
        assert handlers[0].level == logging.INFO
        assert [
            handler.level for handler in lwd_logger.handlers if handler not in handlers
        ] == [logging.INFO]

        vllm_logger.info("vllm info must stay out")
        vllm_logger.warning("vllm warning must land")
        lwd_logger.debug("lwd debug must stay out")
        lwd_logger.info("lwd info must land")
        lwd_logger.warning("lwd warning must land")
        assert sink.path is not None
        assert _wait_for(
            lambda: "lwd info must land" in sink.path.read_text()
            and "lwd warning must land" in sink.path.read_text()
            and "vllm warning must land" in sink.path.read_text()
        )
        content = sink.path.read_text()
        assert "vllm info must stay out" not in content
        assert "lwd debug must stay out" not in content
    finally:
        lwd_logger_mod._file_handlers.pop("lwd", None)
        lwd_logger_mod._file_handlers.pop("vllm", None)
        for handler in handlers:
            vllm_logger.removeHandler(handler)
            lwd_logger.removeHandler(handler)
        vllm_logger.setLevel(previous_levels[0])
        lwd_logger.setLevel(previous_levels[1])
        for handler, level in previous_levels[2]:
            handler.setLevel(level)
        sink.close()


def test_configure_is_a_no_op_without_lwd_config(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A plain vLLM deployment writes no file."""
    monkeypatch.setattr(log_file, "LOG_DIR", str(tmp_path))
    log_file.configure_lwd_log_file(None, process_kind="worker")
    assert log_file.lwd_log_file_path() is None
    assert not list(tmp_path.iterdir())


def test_configure_rejects_unknown_process_kind(
    tmp_path: Path, monkeypatch: Any
) -> None:
    class _Config:
        role = "edge"
        instance_id = 0

    monkeypatch.setattr(log_file, "LOG_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        log_file.configure_lwd_log_file(_Config(), process_kind="frontend")


def test_rotated_file_name_round_trips() -> None:
    parsed = log_file._parse_file_name("lwd-edge-i0-host.0003.log.gz")
    assert parsed is not None
    assert parsed.sequence == 3
    assert parsed.state == ".gz"
    assert parsed.timestamp is None
    stamped = log_file._parse_file_name("lwd-edge-i0-host.0003.20261222T093012.log.gz")
    assert stamped is not None
    assert stamped.sequence == 3
    assert stamped.state == ".gz"
    assert stamped.timestamp == "20261222T093012"
    active = log_file._parse_file_name("lwd-edge-i0-host.log")
    assert active is not None
    assert active.sequence is None
