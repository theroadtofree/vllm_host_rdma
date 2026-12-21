# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Behaviour of the host-shared LWD file log: rotation, retention, wiring."""

import gzip
import logging
import socket
import time
from pathlib import Path
from typing import Any

import pytest

import vllm.lwd_log_file as log_file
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
        "max_files": 10,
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
    sink = LwdLogFileSink(_spec(tmp_path, max_file_bytes=400, max_files=100), True)
    assert sink.start()
    try:
        for index in range(20):
            sink.write_line(f"record {index:02d} " + "x" * 180, logging.INFO)
        assert _wait_for(lambda: len(_rotated(tmp_path)) >= 1)
    finally:
        sink.close()

    assert sink.path is not None
    assert not list(tmp_path.glob("*.pending"))
    surviving = sink.path.read_text() + "".join(
        _read_gzip(path) for path in _rotated(tmp_path)
    )
    assert "record 00 " in surviving
    assert "record 19 " in surviving


def test_only_the_newest_files_survive(tmp_path: Path, monkeypatch: Any) -> None:
    """Past `max_files` rotations the oldest sequences are deleted."""
    monkeypatch.setattr(log_file, "MAINTENANCE_INTERVAL_S", 0.01)
    monkeypatch.setattr(log_file, "COMPRESS_QUIET_S", 0)
    sink = LwdLogFileSink(_spec(tmp_path, max_file_bytes=300, max_files=2), True)
    assert sink.start()
    try:
        for index in range(40):
            sink.write_line(f"record {index:02d} " + "x" * 180, logging.INFO)
        assert _wait_for(lambda: len(_rotated(tmp_path)) >= 2)
    finally:
        sink.close()

    assert sink.path is not None
    assert len(_rotated(tmp_path)) <= 2
    surviving = sink.path.read_text() + "".join(
        _read_gzip(path) for path in _rotated(tmp_path)
    )
    assert "record 39 " in surviving
    assert "record 00 " not in surviving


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


def test_run_directories_keep_the_newest_three(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A new service start prunes older start directories past the limit."""
    monkeypatch.setattr(log_file, "RUN_DIR_MIN_AGE_S", 0)
    for stamp in (
        "20260101T000000",
        "20260102T000000",
        "20260103T000000",
        "20260104T000000",
    ):
        run = tmp_path / stamp
        run.mkdir()
        (run / "lwd-edge-i0-host.log").write_text("x")

    _drop_old_runs(tmp_path, "20260104T000000", keep=3)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "20260102T000000",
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

    _drop_old_runs(tmp_path, "20260104T000000", keep=3)

    assert len(list(tmp_path.iterdir())) == 4


def test_file_holds_lwd_and_vllm_warnings_only(tmp_path: Path) -> None:
    """`lwd_file_logger` records always land in the file, INFO does not."""
    sink = LwdLogFileSink(_spec(tmp_path), is_owner=True)
    assert sink.start()
    vllm_logger = logging.getLogger("vllm")
    lwd_logger = logging.getLogger("lwd")
    lwd_file_logger = logging.getLogger("lwd.file")
    handlers = [
        LwdLogFileHandler(sink, log_file.LWD_FILE_LEVEL, _LWD_FORMAT),
        LwdLogFileHandler(sink, log_file.VLLM_FILE_LEVEL, _VLLM_FORMAT),
        LwdLogFileHandler(sink, log_file.LWD_FILE_LOGGER_LEVEL, _LWD_FORMAT),
    ]
    previous = (vllm_logger.level, lwd_logger.level, lwd_file_logger.level)
    attach_lwd_log_file_handlers(*handlers)
    try:
        vllm_logger.info("vllm info must stay out")
        vllm_logger.warning("vllm warning must land")
        lwd_logger.info("lwd info must stay out")
        lwd_logger.warning("lwd warning must land")
        lwd_file_logger.info("call site record must land")
        assert sink.path is not None
        assert _wait_for(
            lambda: "call site record must land" in sink.path.read_text()
            and "lwd warning must land" in sink.path.read_text()
            and "vllm warning must land" in sink.path.read_text()
        )
        content = sink.path.read_text()
        assert "vllm info must stay out" not in content
        assert "lwd info must stay out" not in content
    finally:
        for handler in handlers:
            vllm_logger.removeHandler(handler)
            lwd_logger.removeHandler(handler)
            lwd_file_logger.removeHandler(handler)
        vllm_logger.setLevel(previous[0])
        lwd_logger.setLevel(previous[1])
        lwd_file_logger.setLevel(previous[2])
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
    active = log_file._parse_file_name("lwd-edge-i0-host.log")
    assert active is not None
    assert active.sequence is None
