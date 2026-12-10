# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SPSC ring tests of the daemon shared-memory segment (data_comm/ucx_shm.py).

The cmd/cpl rings are the whole daemon-mode control channel: the producer
writes only the tail, the consumer only the head, full is a modular distance
of at least ``slots`` and empty is ``head == tail``. Indices wrap after two
laps so full and empty remain distinct.

memfd_create is Linux-only, so the ring tests use a temp file: same shared
mapping and rings, with a development-only index-accessor shim on Windows.
The daemon/port integration cases require Linux and use real constructors;
only the external UCX channel and control-socket transport are isolated.
"""

from __future__ import annotations

import array
import ctypes
import json
import multiprocessing
import os
import socket
import sys
import threading
import time

import pytest

from vllm.v1.lwd_comm.data_comm import ucx_port as port_module
from vllm.v1.lwd_comm.data_comm import ucx_shm as shm
from vllm.v1.lwd_comm.data_comm.ucx_channel import LwdUcxConfig
from vllm.v1.lwd_comm.data_comm.ucx_daemon import LwdUcxDaemon, _Session
from vllm.v1.lwd_comm.data_comm.ucx_port import LwdUcxDaemonPort


@pytest.fixture(autouse=True)
def _dev_ring_atomics(monkeypatch):
    """Provide the index accessors on the Windows development host only."""
    if os.name != "nt":
        return

    def load(address: int, _order: int) -> int:
        return ctypes.c_uint32.from_address(address).value

    def store(address: int, value: int, _order: int) -> None:
        ctypes.c_uint32.from_address(address).value = value

    monkeypatch.setattr(shm, "_ring_atomics", lambda: (load, store))


class _ExternalCompletion:
    def __init__(self, size: int, error: BaseException | None = None) -> None:
        self.size = size
        self.error = error


class _ExternalUcxChannel:
    """External UCX boundary; all daemon/port objects remain real."""

    def __init__(self) -> None:
        self.ready = False
        self.broken = False
        self.block_sends = False
        self._send_gate = threading.Event()
        self._condition = threading.Condition()
        self._sends = []
        self._recvs = []
        self._discards = []

    @property
    def recv_count(self) -> int:
        with self._condition:
            return len(self._recvs)

    def send(self, tag: int, addr: int, size: int, *, cb) -> None:
        with self._condition:
            self._sends.append((tag, addr, size, cb))
            self._condition.notify_all()
        if self.block_sends and not self._send_gate.wait(timeout=5):
            raise TimeoutError("external send gate timed out")

    def recv_into(self, tag: int, addr: int, cap: int, *, cb) -> None:
        with self._condition:
            self._recvs.append((tag, addr, cap, cb))
            self._condition.notify_all()

    def recv(self, tag: int, *, cb) -> None:
        del cb
        with self._condition:
            self._discards.append(tag)
            self._condition.notify_all()

    def fail(self, reason: BaseException) -> None:
        del reason
        self.broken = True

    def close(self, timeout: float = 2.0) -> None:
        del timeout

    def wait_for_send(self, index: int) -> None:
        with self._condition:
            if not self._condition.wait_for(lambda: len(self._sends) > index, 5):
                raise TimeoutError(f"send {index} was not posted")

    def complete_send(
        self, index: int, size: int, error: BaseException | None = None
    ) -> None:
        with self._condition:
            if not self._condition.wait_for(lambda: len(self._sends) > index, 5):
                raise TimeoutError(f"send {index} was not posted")
            cb = self._sends[index][3]
        cb(_ExternalCompletion(size, error))

    def complete_recv(
        self, index: int, size: int, error: BaseException | None = None
    ) -> None:
        with self._condition:
            if not self._condition.wait_for(lambda: len(self._recvs) > index, 5):
                raise TimeoutError(f"receive {index} was not posted")
            cb = self._recvs[index][3]
        cb(_ExternalCompletion(size, error))

    def wait_for_discard(self) -> None:
        with self._condition:
            if not self._condition.wait_for(lambda: bool(self._discards), 5):
                raise TimeoutError("discard barrier was not processed")

    def release_sends(self) -> None:
        self._send_gate.set()


class _ExternalUcxDaemon(LwdUcxDaemon):
    def __init__(self, sock_path: str, channel: _ExternalUcxChannel) -> None:
        super().__init__(sock_path)
        self._external_channel = channel

    def open_channel(self, cfg, req, sess) -> _ExternalUcxChannel:
        del cfg, req, sess
        return self._external_channel


class _ExternalCtl:
    """Control-socket boundary carrying the real session's fds to the port."""

    def __init__(self, session: _Session) -> None:
        self._reply = session.attach_reply()
        self._fds = [os.dup(fd) for fd in session.fds_for_engine()]

    def sendall(self, data: bytes) -> None:
        del data

    def recvmsg(self, _size: int, _ancbufsize: int):
        data = json.dumps(self._reply).encode() + b"\n"
        rights = array.array("i", self._fds).tobytes()
        return data, [(socket.SOL_SOCKET, socket.SCM_RIGHTS, rights)], 0, None

    def close(self) -> None:
        pass


@pytest.fixture
def transport_factory(tmp_path, monkeypatch):
    """Build real daemon sessions and ports with only UCX/ctl isolated."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the production daemon transport requires Linux")

    resources = []

    def build(*, pool_staging: bool, n_blocks: int = 2):
        channel = _ExternalUcxChannel()
        daemon = _ExternalUcxDaemon(str(tmp_path / "unused.sock"), channel)
        request = {
            "block_mb": 1,
            "n_blocks": n_blocks,
            "token": 7,
            "role": "connect",
            "host": "127.0.0.1",
            "port": 1,
            "pool_staging": pool_staging,
        }
        session = _Session(request, daemon)
        ctl = _ExternalCtl(session)
        monkeypatch.setattr(port_module, "_ctl_connect_or_spawn", lambda _path: ctl)
        config = LwdUcxConfig(
            block_mb=1,
            n_blocks=n_blocks,
            token=7,
            pool_staging=pool_staging,
        )
        port = LwdUcxDaemonPort(
            config,
            serve=False,
            host="127.0.0.1",
            port=1,
            ctl_sock=str(tmp_path / "ctl.sock"),
        )
        resources.append((port, session, daemon, channel))
        return port, channel, session

    yield build

    for port, session, daemon, channel in reversed(resources):
        channel.release_sends()
        port.close()
        session.request_stop()
        session.wait_closed(timeout=5)
        daemon._srv.close()


def _wait_until(predicate) -> None:
    deadline = time.monotonic() + 5
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError("condition was not satisfied")
        time.sleep(0.001)


@pytest.fixture
def segment(tmp_path, monkeypatch):
    """A creator-side segment whose "memfd" is a plain temp file."""
    fd = os.open(tmp_path / "shm.bin", os.O_RDWR | os.O_CREAT, 0o600)
    monkeypatch.setattr(shm, "_memfd_create", lambda: fd)
    seg = shm.LwdUcxShmSegment(
        block_bytes=4096,
        n_staging=2,
        n_recv=2,
        creator=True,
        cmd_slots=4,
        cpl_slots=4,
    )
    yield seg
    seg.close()


@pytest.fixture
def peer(segment):
    """Second mapping of the same fd: the other side of every ring."""
    other = shm.LwdUcxShmSegment(
        block_bytes=4096,
        n_staging=2,
        n_recv=2,
        fd=segment.fd,
        creator=False,
        cmd_slots=4,
        cpl_slots=4,
    )
    yield other
    other._mm.close()


@pytest.mark.parametrize("err", [0, 1])
def test_send_completion_recycles_only_its_lease(transport_factory, err):
    port, channel, _session = transport_factory(pool_staging=True)
    first = port.acquire_staging()
    completed = threading.Event()

    def on_completed(op) -> None:
        del op
        # Match Ascend: its send callback returns the same handle again.
        port.release_staging(first)
        completed.set()

    op = port.send(10, first.addr, 4, ref=first, cb=on_completed)
    channel.complete_send(0, 4, RuntimeError("send failed") if err else None)
    assert completed.wait(timeout=5)
    assert op.done()
    assert op.size == 4
    assert (op.error is not None) == bool(err)

    second = port.acquire_staging()
    assert second.index == first.index
    first.release()  # A stale lease cannot return the new owner's block.
    third = port.acquire_staging()
    assert third.index != second.index
    second.release()
    third.release()


def test_failed_send_submission_keeps_the_lease_with_the_caller(transport_factory):
    port, channel, session = transport_factory(pool_staging=True)
    channel.block_sends = True
    try:
        block = port.acquire_staging()
        port.send(0, block.addr, 4, ref=block)
        channel.wait_for_send(0)
        # Keep the daemon in its first external send, then fill the real
        # command ring through its public producer interface.
        for _ in range(session.seg.cmd_slots):
            session.seg.cmd_put(shm.CMD_RECV_DISCARD)

        failed = port.acquire_staging()
        ops_before = len(port._ops)
        with pytest.raises(RuntimeError, match="ring full"):
            port.send(1, failed.addr, 4, ref=failed)
        assert len(port._ops) == ops_before

        failed.release()
        reacquired = port.acquire_staging()
        assert reacquired.index == failed.index
        reacquired.release()
    finally:
        channel.release_sends()


def test_polling_send_returns_its_block_without_a_callback(transport_factory):
    port, channel, _session = transport_factory(pool_staging=True)
    block = port.acquire_staging()
    op = port.send(10, block.addr, 4)
    channel.complete_send(0, 4)
    _wait_until(op.done)

    reacquired = port.acquire_staging()
    assert reacquired.index == block.index
    other = port.acquire_staging()
    assert other.index != reacquired.index
    reacquired.release()
    other.release()


def test_receive_failure_returns_the_block_once(transport_factory):
    port, channel, _session = transport_factory(pool_staging=False, n_blocks=1)
    first = port.recv(10)
    channel.complete_recv(0, 0, RuntimeError("receive failed"))
    _wait_until(first.done)
    assert first.error is not None

    second = port.recv(11)
    _wait_until(lambda: channel.recv_count == 2)
    port.recv(12)
    port.recv_discard(99)
    channel.wait_for_discard()

    # One physical block supports the failed first and the live second receive.
    # A double return would incorrectly post the third receive on that same block.
    assert channel.recv_count == 2
    assert second.error is None


def test_cmd_ring_delivers_entries_in_order(segment, peer) -> None:
    segment.cmd_put(shm.CMD_SEND, tag=7, block_idx=1, size=4096, op_id=11)
    segment.cmd_put(shm.CMD_RECV, tag=9, op_id=12)

    first = peer.cmd_get()
    second = peer.cmd_get()
    assert first == (shm.CMD_SEND, 0, 7, 1, 0, 4096, 11)
    assert second == (shm.CMD_RECV, 0, 9, 0, 0, 0, 12)


def test_ring_reads_empty_once_drained(segment, peer) -> None:
    assert segment.cmd_get() is None
    segment.cmd_put(shm.CMD_CLOSE)
    assert peer.cmd_get() == (shm.CMD_CLOSE, 0, 0, 0, 0, 0, 0)
    assert peer.cmd_get() is None


def test_ring_rejects_a_fifth_entry_instead_of_overwriting(segment) -> None:
    for op_id in range(4):
        segment.cmd_put(shm.CMD_RECV, op_id=op_id)
    with pytest.raises(RuntimeError, match="ring full"):
        segment.cmd_put(shm.CMD_RECV, op_id=99)


def test_released_slot_is_reused_and_indices_wrap(segment) -> None:
    slots = segment.cmd_slots
    for op_id in range(slots):
        segment.cmd_put(shm.CMD_RECV, op_id=op_id)
    assert segment.cmd_get()[6] == 0

    # one slot free again: the tail keeps growing past the slot count
    segment.cmd_put(shm.CMD_RECV, op_id=1000)
    drained = [segment.cmd_get()[6] for _ in range(slots)]

    assert drained == [1, 2, 3, 1000]
    assert segment.cmd_get() is None


def _publish_sequence(path, count):
    writer = shm.LwdUcxShmSegment(
        block_bytes=4096,
        n_staging=2,
        n_recv=2,
        fd=os.open(path, os.O_RDWR),
        cmd_slots=4,
        cpl_slots=4,
    )
    try:
        for i in range(count):
            while True:
                try:
                    writer.cmd_put(shm.CMD_SEND, tag=i, size=i, op_id=i)
                    break
                except RuntimeError as exc:
                    if "ring full" not in str(exc):
                        raise
    finally:
        writer.close()


@pytest.mark.skipif(os.name == "nt", reason="the production daemon requires Linux")
def test_command_ring_orders_entries_across_processes(segment, tmp_path):
    count = 50_000
    producer = multiprocessing.get_context("spawn").Process(
        target=_publish_sequence, args=(tmp_path / "shm.bin", count)
    )
    producer.start()
    try:
        deadline = time.monotonic() + 30
        for i in range(count):
            while (cmd := segment.cmd_get()) is None:
                assert time.monotonic() < deadline, f"timed out at command {i}"
            assert cmd == (shm.CMD_SEND, 0, i, 0, 0, i, i)
        producer.join(timeout=5)
        assert producer.exitcode == 0
    finally:
        if producer.is_alive():
            producer.terminate()
            producer.join()


def test_cpl_ring_carries_block_index_error_and_size(segment, peer) -> None:
    segment.cpl_put(shm.CPL_RECV_DONE, op_id=5, size=2048, err=0, block_idx=3)
    segment.cpl_put(shm.CPL_SEND_DONE, op_id=6, size=4096, err=12)

    assert peer.cpl_get() == (shm.CPL_RECV_DONE, 0, 5, 2048, 0, 3)
    assert peer.cpl_get() == (shm.CPL_SEND_DONE, 0, 6, 4096, 12, 0)
    assert peer.cpl_get() is None


@pytest.mark.parametrize("ready,broken", [(False, False), (True, False), (True, True)])
def test_status_words_are_visible_to_the_peer(segment, peer, ready, broken) -> None:
    segment.set_status(ready=ready, broken=broken)
    assert peer.get_status() == (ready, broken)


def test_block_areas_are_shared_between_the_two_mappings(segment, peer) -> None:
    payload = b"uhc1-block-payload"
    segment.staging_view(1)[: len(payload)] = payload
    assert peer.staging_view(1)[: len(payload)] == payload

    segment.recv_view(0)[: len(payload)] = payload
    assert peer.recv_view(0, len(payload))[:] == payload

    assert segment.staging_addr(1) != segment.staging_addr(0)
    assert peer.staging_addr(1) - peer.staging_addr(0) == segment.block_bytes
    assert segment.recv_addr(1) - segment.recv_addr(0) == segment.block_bytes


def test_engine_side_rejects_a_foreign_segment(tmp_path, monkeypatch) -> None:
    fd = os.open(tmp_path / "foreign.bin", os.O_RDWR | os.O_CREAT, 0o600)
    os.ftruncate(fd, shm.segment_size(4096, 2, 2, cmd_slots=4, cpl_slots=4))
    with pytest.raises(RuntimeError, match="magic mismatch|version mismatch"):
        shm.LwdUcxShmSegment(
            block_bytes=4096,
            n_staging=2,
            n_recv=2,
            fd=fd,
            creator=False,
            cmd_slots=4,
            cpl_slots=4,
        )
    os.close(fd)
