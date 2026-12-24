# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One LWD log file per host, kept on top of the console log.

Console output only keeps what reached stdout, so a hung engine core or worker
loses its last seconds. This module mirrors the records worth keeping into a
single file per host: every record `lwd_logger` passes at VLLM_LWD_LOG_LEVEL,
and every WARNING and above from `vllm`.

Every process of one service run appends to that file. One engine core process
owns rotation, compression and expiry of the rotated segments; the other
processes only follow the active file. The business thread formats the record
and puts the text on a bounded queue, so no caller waits for the disk.
"""

import atexit
import contextlib
import fcntl
import gzip
import logging
import os
import queue
import shutil
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING

import regex as re

from vllm.logging_utils.formatter import NewLineFormatter

if TYPE_CHECKING:
    from vllm.config.lwd import LwdConfig

LOG_FILE_ENABLED = True
"""Engine core and worker processes write the file; the frontend never does."""

LOG_DIR = "/root/lwd/logs"
"""Root directory; every service start gets a timestamped subdirectory."""

MAX_FILE_SIZE_MB = 20
"""Size at which the owner rotates the active file."""

COMPRESS = True
"""gzip rotated files in the background; off keeps them plain, still capped."""

MAX_RUN_FILE_AGE_S = 7 * 24 * 60 * 60
"""Rotated files inside a run directory older than this are deleted."""

MAX_RUN_ARCHIVE_BYTES = 200 * 1024 * 1024
"""Total rotated file size of one run directory; oldest files go first."""

MAX_RUN_DIR_AGE_S = 7 * 24 * 60 * 60
"""Run directories below `LOG_DIR` older than this are deleted."""

MAX_RUN_DIRS_TOTAL_BYTES = 600 * 1024 * 1024
"""Total size of all run directories; oldest directories go first."""

VLLM_FILE_LEVEL = logging.WARNING
"""Level of the vLLM records written to the same file."""

CONSOLE_DATE_FORMAT = "%m-%d %H:%M:%S"
"""Timestamp shape of the console formatter, so a file line reads the same."""

QUEUE_SIZE = 8192
"""Bounded queue between the business threads and the writer thread."""

FLUSH_INTERVAL_S = 1.0
"""Idle poll interval of the writer; records are flushed as each one is written."""

GZIP_LEVEL = 3
"""Compression level: favour speed, the files are read by humans."""

JOIN_TIMEOUT_S = 5.0
"""How long shutdown waits for the background threads."""

MAINTENANCE_INTERVAL_S = 1.0
"""How often the owner checks the active file size."""

PRUNE_INTERVAL_S = 30 * 60
"""How often the owner scans the run directory for expired or oversized files."""

COMPRESS_QUIET_S = 0.2
"""A rotated segment is compressed only after its size stopped changing.

Another process may still hold the segment open at rotation time; this window
covers the record it is writing while the rename happens.
"""

COMPRESS_MAX_WAIT_S = 5.0
"""Never wait longer than this for a stalled writer before compressing."""

RUN_DIR_MIN_AGE_S = 5 * 60
"""A run directory younger than this is never deleted, even past the limit."""

RUN_STAMP_ENV = "LWD_LOG_RUN_STAMP"
"""Carries the service start stamp from the frontend down to every child."""

PROCESS_KINDS = ("engine_core", "worker")
"""Which processes write the file; the frontend never does."""

_FILE_NAME_RE = re.compile(
    r"^lwd-(?P<role>[a-z]+)-i(?P<instance>\d+)-(?P<host>.+?)"
    r"(?:\.(?P<sequence>\d+)(?:\.(?P<timestamp>\d{8}T\d{6}))?)?"
    r"\.log(?P<state>\.gz\.tmp|\.gz|\.pending)?$"
)

_LWD_MARK = "[Lwd] "

_RUN_STAMP_RE = re.compile(r"^\d{8}T\d{6}$")
"""Shape of a service start directory; anything else below `LOG_DIR` is left."""

_IN_FLIGHT_STATES = (".pending", ".gz.tmp")
"""Rotated files still waiting for the compressor; never counted or deleted."""


@dataclass(frozen=True)
class LwdLogFileSpec:
    """Where the host writes, and how that one file is rotated."""

    log_dir: Path
    process_kind: str
    role: str
    instance_id: int
    run_stamp: str = field(default_factory=lambda: _run_stamp())
    max_file_bytes: int = MAX_FILE_SIZE_MB * 1024 * 1024
    compress: bool = COMPRESS
    queue_size: int = QUEUE_SIZE
    gzip_level: int = GZIP_LEVEL

    @property
    def run_directory(self) -> Path:
        """The directory of this service start; it holds every process of it."""
        return self.log_dir / self.run_stamp

    @property
    def directory(self) -> Path:
        """Where the host writes: all processes share this one file."""
        return self.run_directory

    def file_base(self, host: str) -> str:
        return f"lwd-{self.role}-i{self.instance_id}-{host}"


@dataclass(frozen=True)
class _LwdLogFileName:
    """The parts of a file name this module has to reason about."""

    sequence: int | None
    state: str
    timestamp: str | None = None


def _parse_file_name(name: str) -> _LwdLogFileName | None:
    match = _FILE_NAME_RE.match(name)
    if match is None:
        return None
    sequence = match["sequence"]
    return _LwdLogFileName(
        sequence=int(sequence) if sequence is not None else None,
        state=match["state"] or "",
        timestamp=match["timestamp"],
    )


def _archive_completed_at(parsed: _LwdLogFileName, mtime: float) -> float:
    """Completion time from the archive name, or mtime for legacy files."""
    if parsed.timestamp is not None:
        try:
            return datetime.strptime(parsed.timestamp, "%Y%m%dT%H%M%S").timestamp()
        except ValueError:
            pass
    return mtime


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _short_timestamp() -> str:
    """Timestamp of the console layout, for lines this module writes itself."""
    return datetime.now().strftime(CONSOLE_DATE_FORMAT)


def _timestamp_compact() -> str:
    """Second-resolution start stamp: sortable and safe inside a file name."""
    return datetime.now().strftime("%Y%m%dT%H%M%S")


def _run_stamp() -> str:
    """The stamp of this service start, shared by every process it launches."""
    return os.environ.get(RUN_STAMP_ENV) or _timestamp_compact()


def init_lwd_run_stamp() -> str:
    """Stamp the service start once, before any engine core or worker exists.

    The frontend calls this and the children inherit the variable, so one
    service run writes into one directory. A later call keeps the first stamp,
    which is what an engine restarted inside the same frontend needs: it lands
    in the same directory as the run it replaced leaves untouched.

    Returns:
        The stamp, in `%Y%m%dT%H%M%S` form.

    """
    stamp = os.environ.get(RUN_STAMP_ENV)
    if stamp is None:
        stamp = _timestamp_compact()
        os.environ[RUN_STAMP_ENV] = stamp
    return stamp


def _warn_console(message: str) -> None:
    """Report a file log failure where the file log cannot reach.

    Logging through a logger here would recurse into the handler that just
    failed, so this writes to stderr and lets the process carry on.
    """
    print(f"[LWD] {message}", file=sys.stderr)


class LwdLogFileFormatter(NewLineFormatter):
    """The console line, with its header repeated on every continued line.

    A record reads the same in the terminal and in the file, so the format
    string of the logger it belongs to is reused. The one difference is the
    line break: the console formatter joins continued lines with "\\r\\n" so a
    terminal redraws the header, while a file keeps "\\n".
    """

    def __init__(self, fmt: str) -> None:
        super().__init__(fmt=fmt, datefmt=CONSOLE_DATE_FORMAT)

    def format(self, record: logging.LogRecord) -> str:
        # A record made before configure_logging installed the factory carries
        # no process name; the multiprocessing name holds the same text.
        record.__dict__.setdefault("vllm_process_name", record.processName)
        return super().format(record).replace("\r\n", "\n")


class LwdLogFileWriter:
    """The host file this process appends to.

    Only the owner process replaces the file when it rotates, so this writer
    just has to notice that the inode changed and reopen before the next record.
    """

    def __init__(self, spec: LwdLogFileSpec) -> None:
        self._spec = spec
        self._host = socket.gethostname()
        self._path = spec.directory / f"{spec.file_base(self._host)}.log"
        self._file: IO[str] | None = None
        self._inode = -1

    @property
    def path(self) -> Path:
        return self._path

    def open(self) -> None:
        self._file = open(self._path, "a", encoding="utf-8")  # noqa: SIM115
        self._inode = os.fstat(self._file.fileno()).st_ino
        self._write_header()

    def write(self, text: str) -> None:
        self._follow_rotation()
        assert self._file is not None
        self._file.write(text + "\n")

    def flush(self) -> None:
        if self._file is not None:
            self._file.flush()

    def close(self) -> None:
        if self._file is None:
            return
        try:
            self._file.flush()
        finally:
            self._file.close()
            self._file = None

    def _follow_rotation(self) -> None:
        try:
            stat = os.stat(self._path)
        except OSError:
            return
        if stat.st_ino == self._inode:
            return
        previous = self._file
        self._file = open(self._path, "a", encoding="utf-8")  # noqa: SIM115
        self._inode = os.fstat(self._file.fileno()).st_ino
        if previous is not None:
            previous.close()

    def _write_header(self) -> None:
        self.write(
            f"# lwd file log process={self._spec.process_kind} "
            f"role={self._spec.role}-i{self._spec.instance_id} "
            f"pid={os.getpid()} host={self._host} opened={_timestamp()} "
            f"max_file_size={self._spec.max_file_bytes} "
            f"max_archive_bytes={MAX_RUN_ARCHIVE_BYTES} "
            f"compress={self._spec.compress}"
        )


def _rotation_target(spec: LwdLogFileSpec, host: str) -> Path:
    base = spec.file_base(host)
    highest = 0
    for path in spec.directory.iterdir():
        if not path.name.startswith(f"{base}."):
            continue
        parsed = _parse_file_name(path.name)
        if parsed is not None and parsed.sequence is not None:
            highest = max(highest, parsed.sequence)
    return spec.directory / f"{base}.{highest + 1:04d}.log.pending"


def _rotate_active(spec: LwdLogFileSpec, host: str) -> Path:
    """Move the active file to a pending segment and recreate the active path."""
    active = spec.directory / f"{spec.file_base(host)}.log"
    pending = _rotation_target(spec, host)
    os.replace(active, pending)
    # Recreate the path so every other process follows on its next record.
    with open(active, "a", encoding="utf-8"):
        pass
    return pending


def _prune_run_archives(
    directory: Path,
    max_age_s: float | None = None,
    max_bytes: int | None = None,
) -> None:
    """Keep one run directory within the age/size limits.

    Age uses the compression completion time embedded in the file name, falling
    back to mtime for legacy files without one. Files older than `max_age_s` go
    first. The size budget counts finalized rotated files plus active `.log`
    files; in-flight segments are transient and excluded. If the remaining
    files still exceed `max_bytes`, the oldest rotated files by sequence are
    deleted until the total fits; active files are never deleted.
    """
    if max_age_s is None:
        max_age_s = MAX_RUN_FILE_AGE_S
    if max_bytes is None:
        max_bytes = MAX_RUN_ARCHIVE_BYTES
    now = time.time()
    kept: list[tuple[int, str, Path, int]] = []
    active_bytes = 0
    for path in directory.iterdir():
        parsed = _parse_file_name(path.name)
        if parsed is None or parsed.state in _IN_FLIGHT_STATES:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        if parsed.sequence is None:
            if parsed.state == "":
                active_bytes += stat.st_size
            continue
        completed_at = _archive_completed_at(parsed, stat.st_mtime)
        if now - completed_at > max_age_s:
            path.unlink(missing_ok=True)
            continue
        kept.append((parsed.sequence, path.name, path, stat.st_size))
    total = active_bytes + sum(size for _, _, _, size in kept)
    if total <= max_bytes:
        return
    kept.sort(key=lambda item: (item[0], item[1]))
    for _, _, path, size in kept:
        if total <= max_bytes:
            return
        path.unlink(missing_ok=True)
        total -= size


def _pending_segments(spec: LwdLogFileSpec, host: str) -> list[Path]:
    """Segments a previous owner renamed but did not get to compress."""
    base = spec.file_base(host)
    pending: list[Path] = []
    for path in spec.directory.iterdir():
        if not path.name.startswith(f"{base}."):
            continue
        parsed = _parse_file_name(path.name)
        if parsed is not None and parsed.state == ".pending":
            pending.append(path)
    return sorted(pending)


class LwdLogFileCompressor:
    """Give rotated files their final form.

    With compression on, that means gzip into
    `<base>.<seq>.<finish-time>.log.gz`; with it off, the rotated file is only
    renamed to `<base>.<seq>.log`.
    """

    def __init__(self, spec: LwdLogFileSpec, host: str) -> None:
        self._spec = spec
        self._host = host
        self._queue: queue.Queue[Path | None] = queue.Queue()
        self._thread = threading.Thread(
            target=self._loop, name="LwdLogFileCompressor", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def submit(self, pending: Path) -> None:
        self._queue.put(pending)

    def close(self) -> None:
        if not self._thread.is_alive():
            return
        self._queue.put(None)
        self._thread.join(timeout=JOIN_TIMEOUT_S)

    def _loop(self) -> None:
        while True:
            pending = self._queue.get()
            if pending is None:
                return
            try:
                self._wait_quiet(pending)
                self._finish(pending)
            except OSError as exc:
                _warn_console(f"cannot finish rotated file {pending}: {exc}")

    def _wait_quiet(self, pending: Path) -> None:
        """Wait until no process appends to the rotated segment any more.

        A process that still held the file open when the owner renamed it can
        append one in-flight record to it. Compressing before that record lands
        would drop it into an unlinked file, so wait for the size to settle.
        """
        started = time.monotonic()
        quiet_since = started
        last_size = -1
        while True:
            try:
                size = pending.stat().st_size
            except OSError:
                return
            now = time.monotonic()
            if size != last_size:
                last_size = size
                quiet_since = now
            elif now - quiet_since >= COMPRESS_QUIET_S:
                return
            if now - started >= COMPRESS_MAX_WAIT_S:
                return
            time.sleep(0.05)

    def _finish(self, pending: Path) -> None:
        if not self._spec.compress:
            os.replace(
                pending, pending.with_name(pending.name.removesuffix(".pending"))
            )
            return
        self._compress(pending)

    def _compress(self, pending: Path) -> None:
        name = pending.name.removesuffix(".pending")
        stem = pending.name.removesuffix(".log.pending")
        partial = pending.with_name(f"{name}.gz.tmp")
        with (
            open(pending, "rb") as source,
            gzip.open(partial, "wb", compresslevel=self._spec.gzip_level) as compressed,
        ):
            shutil.copyfileobj(source, compressed)
        target = pending.with_name(f"{stem}.{_timestamp_compact()}.log.gz")
        os.replace(partial, target)
        pending.unlink()


class LwdLogFileQueue:
    """Bounded hand-off between the business threads and the writer thread.

    A record that arrives when the queue is full is dropped and counted instead
    of waiting, so a slow disk never blocks the caller and the writer can still
    report how many records were lost.
    """

    def __init__(self, capacity: int) -> None:
        self._queue: queue.Queue[tuple[int, str]] = queue.Queue(capacity)
        self._lock = threading.Lock()
        self._dropped = 0

    def put(self, levelno: int, text: str) -> None:
        try:
            self._queue.put_nowait((levelno, text))
        except queue.Full:
            with self._lock:
                self._dropped += 1

    def get(self, timeout: float) -> tuple[int, str]:
        return self._queue.get(timeout=timeout)

    def get_nowait(self) -> tuple[int, str]:
        return self._queue.get_nowait()

    def take_dropped(self) -> int:
        with self._lock:
            dropped, self._dropped = self._dropped, 0
        return dropped


class LwdLogFileSink:
    """Queue, writer thread and, in the owner, rotation and compression.

    `write_line` is what the handlers call: it never touches the disk. The disk
    work happens in the daemon threads started by `start`.
    """

    def __init__(self, spec: LwdLogFileSpec, is_owner: bool) -> None:
        self._spec = spec
        self._is_owner = is_owner
        self._host = socket.gethostname()
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._enabled = False
        self._queue = LwdLogFileQueue(spec.queue_size)
        self._stop = threading.Event()
        self._writer: LwdLogFileWriter | None = None
        self._writer_thread: threading.Thread | None = None
        self._maintenance_thread: threading.Thread | None = None
        self._compressor = LwdLogFileCompressor(spec, self._host)
        self._lock_fd: int | None = None

    @property
    def path(self) -> Path | None:
        return self._writer.path if self._writer is not None else None

    @property
    def is_owner(self) -> bool:
        return self._is_owner

    def start(self) -> bool:
        """Open the file and start the threads; False leaves file logging off."""
        self._enabled = False
        if not self._prepare_directory():
            return False
        if self._is_owner and not self._acquire_rotation_ownership():
            # Another engine core of this host already rotates the file.
            self._is_owner = False
        self._writer = LwdLogFileWriter(self._spec)
        try:
            self._writer.open()
        except OSError as exc:
            _warn_console(f"file log disabled, cannot open {self._writer.path}: {exc}")
            self._release_rotation_ownership()
            return False
        if self._is_owner:
            self._compressor.start()
            # Finish segments a previous owner left behind before compressing.
            for pending in _pending_segments(self._spec, self._host):
                self._compressor.submit(pending)
            self._maintenance_thread = threading.Thread(
                target=self._maintenance_loop,
                name="LwdLogFileMaintenance",
                daemon=True,
            )
            self._maintenance_thread.start()
        self._writer_thread = threading.Thread(
            target=self._writer_loop, name="LwdLogFileWriter", daemon=True
        )
        self._writer_thread.start()
        self._enabled = True
        return True

    def write_line(self, text: str, levelno: int) -> None:
        if not self._enabled:
            return
        if os.getpid() != self._pid:
            self._restart_after_fork()
        self._queue.put(levelno, text)

    def close(self) -> None:
        with self._lock:
            if not self._enabled:
                return
            self._enabled = False
            self._stop.set()
        if self._writer_thread is not None:
            self._writer_thread.join(timeout=JOIN_TIMEOUT_S)
        if self._maintenance_thread is not None:
            self._maintenance_thread.join(timeout=JOIN_TIMEOUT_S)
        self._compressor.close()
        self._release_rotation_ownership()

    def _prepare_directory(self) -> bool:
        try:
            self._spec.directory.mkdir(parents=True, exist_ok=True)
            if self._is_owner:
                _discard_partial_files(self._spec.directory)
                _prune_run_archives(self._spec.directory)
                _drop_old_runs(self._spec.log_dir, self._spec.run_stamp)
        except OSError as exc:
            _warn_console(
                f"file log disabled, cannot use {self._spec.directory}: {exc}"
            )
            return False
        return True

    def _acquire_rotation_ownership(self) -> bool:
        base = self._spec.file_base(self._host)
        lock_path = self._spec.directory / f".{base}.rotate.lock"
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(lock_fd)
            return False
        self._lock_fd = lock_fd
        return True

    def _release_rotation_ownership(self) -> None:
        if self._lock_fd is not None:
            with contextlib.suppress(OSError):
                os.close(self._lock_fd)
            self._lock_fd = None

    def _maintenance_loop(self) -> None:
        next_prune = time.monotonic() + PRUNE_INTERVAL_S
        while not self._stop.is_set():
            time.sleep(MAINTENANCE_INTERVAL_S)
            try:
                self._maintain_once()
            except OSError as exc:
                _warn_console(f"cannot rotate the log file: {exc}")
            if time.monotonic() >= next_prune:
                try:
                    _prune_run_archives(self._spec.directory)
                except OSError as exc:
                    _warn_console(f"cannot drop old log files: {exc}")
                try:
                    _drop_old_runs(self._spec.log_dir, self._spec.run_stamp)
                except OSError as exc:
                    _warn_console(f"cannot drop old run directories: {exc}")
                next_prune = time.monotonic() + PRUNE_INTERVAL_S

    def _maintain_once(self) -> None:
        active = self._spec.directory / f"{self._spec.file_base(self._host)}.log"
        try:
            size = active.stat().st_size
        except OSError:
            return
        if size >= self._spec.max_file_bytes:
            self._compressor.submit(_rotate_active(self._spec, self._host))

    def _restart_after_fork(self) -> None:
        with self._lock:
            if os.getpid() == self._pid:
                return
            self._pid = os.getpid()
            self._discard_inherited_state()
            self.start()

    def _discard_inherited_state(self) -> None:
        """A forked child inherits the handle, the threads and the owner lock."""
        if self._writer is not None:
            with contextlib.suppress(OSError):
                self._writer.close()
        self._writer = None
        self._writer_thread = None
        self._maintenance_thread = None
        self._compressor = LwdLogFileCompressor(self._spec, self._host)
        self._queue = LwdLogFileQueue(self._spec.queue_size)
        self._stop = threading.Event()
        self._release_rotation_ownership()
        self._is_owner = False

    def _writer_loop(self) -> None:
        writer = self._writer
        assert writer is not None
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=FLUSH_INTERVAL_S)
            except queue.Empty:
                if not self._flush(writer):
                    return
                continue
            if not self._write_item(writer, item):
                return
        self._drain(writer)

    def _write_item(self, writer: LwdLogFileWriter, item: tuple[int, str]) -> bool:
        _, text = item
        try:
            self._report_dropped(writer)
            writer.write(text)
            # Flush every record: a record still buffered when the owner rotates
            # the file would be appended to the segment after it was compressed.
            writer.flush()
        except OSError as exc:
            self._disable(exc)
            return False
        return True

    def _flush(self, writer: LwdLogFileWriter) -> bool:
        try:
            writer.flush()
        except OSError as exc:
            self._disable(exc)
            return False
        return True

    def _drain(self, writer: LwdLogFileWriter) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if not self._write_item(writer, item):
                return
        try:
            writer.close()
        except OSError as exc:
            _warn_console(f"closing {writer.path} failed: {exc}")

    def _report_dropped(self, writer: LwdLogFileWriter) -> None:
        """Write how many records the full queue lost since the last report."""
        dropped = self._queue.take_dropped()
        if not dropped:
            return
        writer.write(
            f"WARNING {_short_timestamp()} {_LWD_MARK}file log queue full, "
            f"dropped {dropped} records (pid={self._pid})"
        )

    def _disable(self, exc: BaseException) -> None:
        self._enabled = False
        self._stop.set()
        _warn_console(f"file log disabled after write failure: {exc}")
        if self._writer is not None:
            with contextlib.suppress(OSError):
                self._writer.close()


class LwdLogFileHandler(logging.Handler):
    """Format a record in the business thread and queue the text.

    The record itself is not kept: the queue holds the finished line, so no
    object of the calling code stays referenced while the writer is busy.
    """

    def __init__(self, sink: LwdLogFileSink, level: int, fmt: str) -> None:
        super().__init__(level)
        self._sink = sink
        self.setFormatter(LwdLogFileFormatter(fmt))

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "_lwd_log_file_emitted", False):
            return
        record._lwd_log_file_emitted = True
        try:
            self._sink.write_line(self.format(record), record.levelno)
        except Exception:
            self.handleError(record)


def _discard_partial_files(directory: Path) -> None:
    """Drop half-written compressed files; they can never be read back."""
    for path in directory.iterdir():
        parsed = _parse_file_name(path.name)
        if parsed is not None and parsed.state == ".gz.tmp":
            path.unlink(missing_ok=True)


def _newest_mtime(directory: Path) -> float:
    newest = 0.0
    with contextlib.suppress(OSError):
        newest = os.stat(directory).st_mtime
    for root, _dirs, files in os.walk(directory):
        for name in files:
            with contextlib.suppress(OSError):
                newest = max(newest, os.stat(os.path.join(root, name)).st_mtime)
    return newest


def _directory_size(directory: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(directory):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.stat(os.path.join(root, name)).st_size
    return total


def _drop_old_runs(
    log_dir: Path,
    current: str,
    max_age_s: float | None = None,
    max_total_bytes: int | None = None,
) -> None:
    """Keep the start directories below `LOG_DIR` within the age/size limits.

    Directories past the age limit are removed first. If all remaining
    directories together still exceed `max_total_bytes`, the oldest ones are
    deleted until the total fits. The current run directory and any directory
    touched recently are skipped: another process of that run may still be
    writing there.
    """
    if max_age_s is None:
        max_age_s = MAX_RUN_DIR_AGE_S
    if max_total_bytes is None:
        max_total_bytes = MAX_RUN_DIRS_TOTAL_BYTES
    runs = sorted(
        path
        for path in log_dir.iterdir()
        if path.is_dir() and _RUN_STAMP_RE.match(path.name)
    )
    now = time.time()
    deadline = now - RUN_DIR_MIN_AGE_S
    remaining: list[Path] = []
    for path in runs:
        if path.name == current:
            remaining.append(path)
            continue
        newest = _newest_mtime(path)
        if newest <= deadline and now - newest > max_age_s:
            shutil.rmtree(path, ignore_errors=True)
            continue
        remaining.append(path)

    total = sum(_directory_size(path) for path in remaining)
    if total <= max_total_bytes:
        return
    for path in remaining:
        if total <= max_total_bytes:
            return
        if path.name == current or _newest_mtime(path) > deadline:
            continue
        size = _directory_size(path)
        shutil.rmtree(path, ignore_errors=True)
        total -= size


_sink: LwdLogFileSink | None = None


def configure_lwd_log_file(lwd_config: "LwdConfig | None", process_kind: str) -> None:
    """Start the file log of this process and register its shutdown.

    Args:
        lwd_config: Resolved LWD config of this process, or None for a plain
            vLLM deployment, which writes no file.
        process_kind: "engine_core" or "worker". The process entry passes its
            own kind, so no code has to guess it.

    Raises:
        ValueError: If `process_kind` is not a known process kind.

    """
    global _sink
    if not LOG_FILE_ENABLED or lwd_config is None or _sink is not None:
        return
    if process_kind not in PROCESS_KINDS:
        raise ValueError(
            f"Unknown LWD log process kind {process_kind!r}; "
            f"expected one of {PROCESS_KINDS}."
        )
    sink = LwdLogFileSink(
        LwdLogFileSpec(
            log_dir=Path(LOG_DIR),
            process_kind=process_kind,
            role=str(lwd_config.role),
            instance_id=int(lwd_config.instance_id),
        ),
        is_owner=process_kind == "engine_core",
    )
    if not sink.start():
        return
    _sink = sink
    from vllm.logger import _FORMAT as vllm_console_format
    from vllm.lwd_logger import _FORMAT as lwd_console_format
    from vllm.lwd_logger import (
        _env_level,
        attach_lwd_log_file_handler,
        attach_lwd_log_file_handlers,
    )

    # Each handler formats with the layout of the logger it serves, so a line in
    # the file matches the line the console printed. The LWD file handler uses
    # the same VLLM_LWD_LOG_LEVEL as its console handler.
    attach_lwd_log_file_handlers(
        LwdLogFileHandler(sink, _env_level(), lwd_console_format),
        LwdLogFileHandler(sink, VLLM_FILE_LEVEL, vllm_console_format),
    )
    # Native loggers outside vLLM, including vLLM-Ascend and third-party
    # libraries, keep their own levels; their WARNING/ERROR records also land
    # in the single file whenever their own level lets them through.
    attach_lwd_log_file_handler(
        "vllm_ascend",
        LwdLogFileHandler(sink, VLLM_FILE_LEVEL, vllm_console_format),
    )
    attach_lwd_log_file_handler(
        "root",
        LwdLogFileHandler(sink, VLLM_FILE_LEVEL, vllm_console_format),
    )
    atexit.register(shutdown_lwd_log_file)


def lwd_log_file_path() -> str | None:
    """Path of the host file this process appends to, or None when it is off.

    Later DFX means (thread stacks, state snapshots) can drop their output next
    to the log file with this.
    """
    if _sink is None:
        return None
    path = _sink.path
    return str(path) if path is not None else None


def shutdown_lwd_log_file() -> None:
    """Drain the queue, flush, close the file and stop the background threads."""
    global _sink
    sink, _sink = _sink, None
    if sink is not None:
        sink.close()
