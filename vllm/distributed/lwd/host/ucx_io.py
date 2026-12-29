# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""LWD UCX host transport with accelerator device orchestration.

Generic host-host transport (the vLLM repo's ``vllm.v1.lwd_comm.data_comm``
UHC1 channel family) plus NPU device orchestration (D2H/H2D) and future/callback
wiring, on top of ``LwdTransferFuture``.

Layering and responsibilities:
  * transport: LwdUcxChannel -- seqno is the tag, zero frame header, zero
    software CRC; the receive block pool is built in. Transport-layer
    supervise/reconnect is kept, and ``on_peer_restart`` IS wired (embedded
    mode): the host-channel builder registers the seqno re-baseline and the
    cloud's early-recv ledger drop, so a peer process restart recovers without
    restarting the deployment (sidecar/daemon mode keeps the
    whole-deployment-restart semantics — the daemon protocol has no restart
    event).
  * send: sender thread + library-pool staging -- ``ch.acquire_staging()`` takes
    a pool block (pool_staging: the channel's pool blocks are not attached to
    the wildcard, they serve purely as D2H staging), one D2H copy writes
    directly into it, then ``ch.send(tag, blk.addr)``; the completion callback
    releases the staging back. Pool depth = in-flight cap = backpressure.
  * recv: ``ch.recv(tag, cb)`` callback (library IO thread) submits an async
    H2D + descramble and records an NPU event, then ``future._bind``; with
    stage_segments it further D2H-copies per segment into each request's pinned
    buffer and records staged_event.
  * aux: packed contiguously (payload then aux) into ONE message; the receiver
    splits it back into two H2D copies sized by the buffers the control plane
    already knows.
  * skip: aborted seqnos get a pre-armed discard recv; peer-restart resets
    the baseline lazily (the first arriving seqno of the new stream wins).

Deployment: both peers must use the same transport; UCX 1.22 + pinned TLS. The
RMA-put large-frame path stays off (LwdUcxConfig.put_thresh default 0). Block
capacity is per direction and comes from the topology
(``deployment.data_plane_host.up_buffer_size`` / ``down_buffer_size``):
identical on both peers and verified per link at handshake.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch

from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_comm.data_comm.ucx_channel import (
    LwdHostDoneEvent,
    LwdUcxListener,
    make_cfg,
)
from vllm.v1.lwd_comm.data_comm.ucx_port import LwdUcxTransportPort, open_transport
from vllm.v1.lwd_observability import lwd_observability

from ..lwd_types import (
    LwdChannelType,
    LwdLinkError,
    LwdSeqnoDiscarded,
    LwdSeqnoError,
)

# Blocks per channel moved to the topology yaml:
# ``deployment.data_plane_host.up_buffer_count`` / ``down_buffer_count``
# (role defaults: edge up 2 / cloud up 4, down 1; see LwdHostDataPlane).
# Early frames that arrived before their receive was pre-posted. The old
# branch allowed 4096; leaving this at LwdUcxConfig's default caps the store
# at the channel's block count and silently drops the oldest frame on
# overflow.
_EARLY_MAX = 4096
_HS_TIMEOUT_S = 600.0
# Poll tick of the submit-time reconnect wait (hot path cost when healthy:
# one attribute read; only a broken link ever enters the loop).
_RECONNECT_POLL_S = 0.05
_RECV_RETRY_MIN_S = 0.01
_RECV_RETRY_MAX_S = 0.5


# Reserved tag for frames without a seqno (production request streams all
# carry seqnos; only defends the queue's non-sequenced path — at most one
# such frame in flight at a time).
_NO_SEQNO_TAG = 1 << 60


@dataclass(frozen=True)
class LwdBaseUcxChannelIoConfig:
    """Static settings of one host data-plane IO object."""

    op: Literal["send", "recv"]
    device: torch.device | str
    up_block_mb: int
    down_block_mb: int
    up_buffer_count: int = 4
    """Blocks of this role's UP channel: the edge's D2H staging depth /
    the cloud's slot headroom. The wiring layer resolves the role default
    (edge 2, cloud 4) from ``data_plane_host.up_buffer_count``."""
    down_buffer_count: int = 4
    """Blocks of this role's DOWN channel; ``data_plane_host
    .down_buffer_count`` (role default 1 on both peers)."""
    host: str = ""
    port: int = 0
    serve: bool = False
    token: int = 0
    listener: LwdUcxListener | None = None
    transport_mode: Literal["embedded", "daemon"] = "embedded"
    transport_backend: Literal["uct", "ucp"] = "uct"
    """Data-plane kernel: 'uct' = direct-UCT (UHC3, default) or 'ucp' =
    classic UCP (UHC1). Both peers of a link must match."""
    traffic_class: int | None = None
    sl: int | None = None
    bind_host: str = ""
    """Explicit source IP for the handshake TCP (connect side). Empty:
    derived from the selected RDMA device (UCT backend) or the first
    UCX_NET_DEVICES entry (UCP backend), keeping the handshake on the
    data-plane egress under source-based routing."""
    dp_addr: str = ""
    """The yaml edges.dp[].addr of this connection's edge DP. Watchdog
    only, never bound: a device-derived source that differs from it
    triggers the vllm-logger WARNING mismatch warning."""
    submit_wait_ready_s: float = 5.0
    """Bounded submit-time wait for the link to leave a reconnect window
    (the shared code constant ``LWD_SUBMIT_WAIT_READY_S`` flows in from the
    channel wiring; identical on both peers by construction); beyond it the
    submit proceeds and fails fast like any broken-link op."""
    recv_pairing_timeout_s: float = 60.0
    """Bounded posted-receive wait, independent of peer liveness."""
    seqno_gap_timeout_s: float = 5.0
    """Grace for reordering before a later early frame shortens that wait."""


class LwdBaseUcxChannelIo:
    """One (channel, op) LWD IO: LwdUcxChannel + sender thread + recv H2D.

    Roles: the edge connects (host, port); the cloud serves (serve=True,
    host, port) — i.e. the RECEIVER of a (channel, op) link serves.
    """

    def __init__(
        self,
        channel: LwdChannelType,
        stream: Any,
        config: LwdBaseUcxChannelIoConfig,
    ) -> None:
        self._channel = channel
        self._op = config.op
        self._device = torch.device(config.device)
        self._device_index = self._device.index
        if self._device_index is None and self._device.type != "cpu":
            self._device_index = torch.accelerator.current_device_index()
        self._stream = stream
        self.tag = f"{channel.value}/{config.op}"
        self._stopped = False
        if not config.token:
            raise RuntimeError(
                f"{self.tag}: UCX handshake token is 0; ucx_channels must "
                "pass a non-zero token derived from (dp_idx, channel, op)"
            )
        # Per-direction block capacity (see the file header); identical on
        # both peers and verified per link at handshake.
        _is_up = channel is LwdChannelType.UP
        _block_mb = int(config.up_block_mb if _is_up else config.down_block_mb)
        _block_env = (
            "data_plane_host.up_buffer_size"
            if _is_up
            else "data_plane_host.down_buffer_size"
        )
        if _block_mb <= 0:
            raise RuntimeError(
                f"{self.tag}: {_block_env} must be positive, got {_block_mb}MiB"
            )
        self._block_bytes = _block_mb << 20
        self._block_env = _block_env
        # Per-direction pool depth (data_plane_host.up/down_buffer_count;
        # the wiring layer resolved the role defaults already): the UP
        # channel takes up_buffer_count, the DOWN channel down_buffer_count
        self._n_blocks = (
            config.up_buffer_count
            if channel is LwdChannelType.UP
            else config.down_buffer_count
        )
        if int(self._n_blocks) < 1:
            raise RuntimeError(
                f"{self.tag}: buffer count must be >= 1, got {self._n_blocks}"
            )
        # info, not error: a config echo, not a fault. Since the
        # lwd_logger unification, visibility is gated by
        # VLLM_LWD_LOG_LEVEL (default: disable) regardless of level, so
        # error only landed this line among real errors.
        lwd_logger.info(
            "[LWD] host data plane %s: blocks-per-channel=%d "
            "(up_buffer_count=%d, down_buffer_count=%d)",
            self.tag,
            self._n_blocks,
            config.up_buffer_count,
            config.down_buffer_count,
        )
        cfg = make_cfg(
            config.transport_backend,
            block_mb=self._block_bytes >> 20,
            n_blocks=self._n_blocks,
            early_max=_EARLY_MAX,
            hs_timeout_s=_HS_TIMEOUT_S,
            token=config.token,
            # Send-only link: pool blocks are not attached to the
            # wildcard; they serve purely as D2H staging (cycled via
            # acquire_staging/release_staging).
            pool_staging=(config.op == "send"),
            traffic_class=config.traffic_class,
            sl=config.sl,
            bind_host=config.bind_host,
            dp_addr=config.dp_addr,
        )
        # Transport executor: embedded = in-process direct LwdUcxChannel
        # (default); daemon = dedicated transport daemon (ucx_daemon +
        # shm ring). The factory assembles by mode; this layer only faces
        # the LwdUcxTransportPort protocol.
        self._ch: LwdUcxTransportPort = open_transport(
            cfg,
            mode=config.transport_mode,
            serve=config.serve,
            host=config.host,
            port=config.port,
            listener=config.listener,
        )
        self._submit_wait_ready_s = config.submit_wait_ready_s
        # One error line per not-ready episode: the sender thread blocking
        # in _wait_reconnect_window is invisible otherwise (submits crawl
        # to the budget and then fail fast).
        self._wait_episode_logged = False
        # Peer-restart recovery (embedded): the port IS the channel in
        # embedded mode, so the session-fingerprint restart event reaches
        # the queue/ledger resets registered by lwd_host_channels. The
        # daemon protocol has no cross-process restart event yet, so the
        # registration below no-ops there (sidecar keeps the
        # whole-deployment-restart semantics).
        # Send direction: task queue + sender thread (staging blocks come
        # from the library pool via ch.acquire_staging; this layer never
        # allocates its own memory/MR).
        self._sq: queue.Queue[tuple | None] = queue.Queue()
        self._send_thread: threading.Thread | None = None
        self._budget_lock = threading.Lock()
        self._snapshot_epoch = 0
        self._snapshot_batches = 0
        self._snapshot_bytes = 0
        self._send_tombstones: set[int] = set()
        self._send_active: dict[int, int] = {}
        self._recv_pairing_timeout_s = config.recv_pairing_timeout_s
        self._seqno_gap_timeout_s = config.seqno_gap_timeout_s
        self._recv_cond = threading.Condition()
        self._recv_deadlines: dict[int, tuple[float, int, int]] = {}
        self._recv_gap_evidence: dict[int, tuple[int, float, int]] = {}
        self._recv_watchdog: threading.Thread | None = None
        self._broken_callbacks: list[Callable[[BaseException], None]] = []
        if config.op == "send":
            self._send_thread = threading.Thread(
                target=self._sender_loop, name=f"lwd-ucx-send-{self.tag}", daemon=True
            )
            self._send_thread.start()
        else:
            self._recv_watchdog = threading.Thread(
                target=self._recv_watchdog_loop,
                name=f"lwd-ucx-recv-timeout-{self.tag}",
                daemon=True,
            )
            self._recv_watchdog.start()
        on_broken = getattr(self._ch, "on_broken", None)
        if on_broken is not None:
            on_broken(self._on_transport_broken)
        on_early = getattr(self._ch, "on_early", None)
        if config.op == "recv" and on_early is not None:
            on_early(self._on_early_frame)
        # skip arming (only meaningful on the recv side)
        self._skip_armed: set[int] = set()
        self._skip_peer_session: int | None = getattr(self._ch, "peer_session", None)
        self._skip_lock = threading.Lock()
        # Dedicated copy stream for segmented D2H (built at recv-side
        # construction to avoid creating streams on the lib IO thread)
        self._copy_stream: Any = (
            torch.Stream(device=self._device) if config.op == "recv" else None
        )
        # First-frame delimitation traces (lwd_logger INFO, silent by default:
        # VLLM_LWD_LOG_LEVEL=info turns them on), once per IO each
        self._tr_submit_send = True
        self._tr_send_done = True
        self._tr_d2h = True
        self._tr_submit_recv = True
        self._tr_recv_done = True

    # ------------------------------------------------------------------ #
    # Queue call surface                                                  #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _nbytes(tensor: Any) -> int:
        # symbolic-meta-ok: host-side frame size in bytes, not a meta shape
        return tensor.numel() * tensor.element_size()

    @classmethod
    def _frame_nbytes(cls, tensor: Any, aux_tensor: Any) -> int:
        aux_bytes = cls._nbytes(aux_tensor) if aux_tensor is not None else 0
        return cls._nbytes(tensor) + aux_bytes

    def _raise_if_frame_too_large(
        self, seqno: int | None, tensor: Any, aux_tensor: Any
    ) -> None:
        """Fail at submit time, before queueing a frame the peer cannot hold."""
        total = self._frame_nbytes(tensor, aux_tensor)
        if total <= self._block_bytes:
            return
        raise RuntimeError(
            f"[lwd-ucx] {self.tag} seqno={seqno}: frame "
            f"{total / 2**20:.1f}MiB ({total} B) > "
            f"{self._block_env}={self._block_bytes >> 20}MiB; "
            f"increase {self._block_env} on both edge and cloud "
            "(or reduce max_num_batched_tokens/chunk size)"
        )

    def _wait_reconnect_window(self) -> None:
        """Bounded submit-time wait for the link to leave a broken/reconnect
        window. ``wait_ready`` only reflects the FIRST link, so poll the
        transport's live ``ready`` state (set at adopt, dropped while
        broken); past the budget proceed and fail fast like any broken-link
        op. The daemon port has no ``ready``: no wait, matching its no
        cross-process recovery semantics."""
        waited = False
        deadline = time.monotonic() + self._submit_wait_ready_s
        while not getattr(self._ch, "ready", True):
            waited = True
            if time.monotonic() >= deadline:
                break
            time.sleep(_RECONNECT_POLL_S)
        if waited:
            # error level, once per not-ready episode: this submit (and the
            # whole sender thread behind it) is parking inside the budget
            # while the channel is not ready -- the recovery must show it,
            # but a submit loop under a sustained outage must not flood.
            if not self._wait_episode_logged:
                lwd_logger.error(
                    "[lwd-ucx] %s submit waited out a reconnect window "
                    "(channel not ready; submits fail fast past the "
                    "%.1fs budget)",
                    self.tag,
                    self._submit_wait_ready_s,
                )
                self._wait_episode_logged = True
        else:
            self._wait_episode_logged = False

    @property
    def stopped(self) -> bool:
        """Whether shutdown() has begun on this IO: its threads are gone or
        leaving, so a queued task would silently vanish (a send's future
        never resolves and nobody errors). Submitters must fail fast."""
        return self._stopped

    def reserve_snapshot(self, tensor: Any, aux_tensor: Any) -> tuple[int, int]:
        """Attach the current epoch and retain usage accounting without a quota."""
        size = self._frame_nbytes(tensor, aux_tensor)
        with self._budget_lock:
            if self._stopped:
                raise RuntimeError(f"{self.tag}: host IO is shut down")
            self._snapshot_batches += 1
            self._snapshot_bytes += size
            return self._snapshot_epoch, size

    def release_snapshot(self, size: int) -> None:
        with self._budget_lock:
            if self._snapshot_batches == 0:
                return
            self._snapshot_batches -= 1
            self._snapshot_bytes = max(0, self._snapshot_bytes - size)

    def _discard_queued_snapshots(self) -> None:
        discarded: list[tuple] = []
        while True:
            try:
                task = self._sq.get_nowait()
            except queue.Empty:
                break
            if task is None:
                self._sq.put(None)
                break
            discarded.append(task)
        for seqno, _tensor, _aux, future, epoch, size, _transport_epoch in discarded:
            if seqno is not None:
                with self._budget_lock:
                    if self._send_active.get(seqno) == epoch:
                        self._send_active.pop(seqno, None)
            self.release_snapshot(size)
            future._finalize(
                error=LwdSeqnoDiscarded(f"{self.tag}: old epoch discarded")
            )

    def advance_snapshot_epoch(self) -> None:
        with self._budget_lock:
            self._snapshot_epoch += 1
            self._send_tombstones.clear()
        self._discard_queued_snapshots()
        with self._recv_cond:
            self._recv_gap_evidence.clear()
            self._recv_cond.notify_all()

    def on_broken(self, callback: Callable[[BaseException], None]) -> None:
        self._broken_callbacks.append(callback)

    def _on_early_frame(self, tag: int, epoch: int) -> None:
        updated = False
        with self._recv_cond:
            for op_id, (
                _deadline,
                expected_tag,
                _attempts,
            ) in self._recv_deadlines.items():
                if expected_tag >= tag:
                    continue
                previous = self._recv_gap_evidence.get(op_id)
                if previous is not None and previous[0] == epoch:
                    continue
                self._recv_gap_evidence[op_id] = (epoch, time.monotonic(), tag)
                updated = True
            if updated:
                self._recv_cond.notify_all()

    def _on_transport_broken(self, error: BaseException) -> None:
        self.advance_snapshot_epoch()
        with self._recv_cond:
            self._recv_deadlines.clear()
            self._recv_cond.notify_all()
        for callback in tuple(self._broken_callbacks):
            try:
                callback(error)
            except Exception:
                lwd_logger.exception("[LWD] %s broken callback failed", self.tag)

    def _recv_watchdog_loop(self) -> None:
        while not self._stopped:
            with self._recv_cond:
                if not self._recv_deadlines:
                    self._recv_cond.wait(timeout=0.5)
                    continue
                now = time.monotonic()
                current_epoch = getattr(self._ch, "epoch", self._snapshot_epoch)

                def effective_deadline(
                    item: tuple[int, tuple[float, int, int]],
                    current_epoch: int = current_epoch,
                ) -> float:
                    op_id, (pairing_deadline, _tag, _attempts) = item
                    evidence = self._recv_gap_evidence.get(op_id)
                    if evidence is not None and evidence[0] == current_epoch:
                        return min(
                            pairing_deadline,
                            evidence[1] + self._seqno_gap_timeout_s,
                        )
                    return pairing_deadline

                op_id, (deadline, tag, attempts) = min(
                    self._recv_deadlines.items(), key=effective_deadline
                )
                deadline = effective_deadline((op_id, (deadline, tag, attempts)))
                if deadline > now:
                    self._recv_cond.wait(timeout=min(0.5, deadline - now))
                    continue
                evidence = self._recv_gap_evidence.get(op_id)
                gap_confirmed = (
                    evidence is not None
                    and evidence[0] == current_epoch
                    and evidence[1] + self._seqno_gap_timeout_s <= now
                )
                if gap_confirmed:
                    lwd_logger.warning(
                        "[LWD] %s data gap confirmed: seqno=%d later_seqno=%d "
                        "epoch=%d grace=%.1fs; discarding",
                        self.tag,
                        tag,
                        evidence[2],
                        current_epoch,
                        self._seqno_gap_timeout_s,
                    )
                attempts += 1
                # Reserve this attempt while the ring write runs outside the
                # lock. Completion can still disarm the op concurrently.
                reserved = (now + _RECV_RETRY_MAX_S, tag, attempts)
                self._recv_deadlines[op_id] = reserved
            discard = getattr(self._ch, "discard_recv", None)
            if discard is None:
                with self._recv_cond:
                    if self._recv_deadlines.get(op_id) == reserved:
                        self._recv_deadlines.pop(op_id, None)
                        self._recv_gap_evidence.pop(op_id, None)
                self._ch.fail(RuntimeError(f"{self.tag}: recv timeout unsupported"))
                continue
            with self._budget_lock:
                epoch = self._snapshot_epoch
            try:
                discard(tag, op_id, epoch=epoch)
            except Exception as exc:  # noqa: BLE001
                # A full/broken shm ring is a local transient, not proof that
                # the network link is broken. Keep this op armed with bounded
                # backoff; never kill the watchdog or force a reconnect here.
                delay = min(
                    _RECV_RETRY_MAX_S, _RECV_RETRY_MIN_S * (1 << min(attempts - 1, 20))
                )
                with self._recv_cond:
                    if self._recv_deadlines.get(op_id) == reserved:
                        self._recv_deadlines[op_id] = (
                            time.monotonic() + delay,
                            tag,
                            attempts,
                        )
                        self._recv_cond.notify_all()
                if attempts == 1 or attempts % 16 == 0:
                    lwd_logger.warning(
                        "[LWD] %s recv discard seqno=%s attempt=%d failed: %r; "
                        "retrying",
                        self.tag,
                        tag,
                        attempts,
                        exc,
                    )
            else:
                with self._recv_cond:
                    if self._recv_deadlines.get(op_id) == reserved:
                        self._recv_deadlines.pop(op_id, None)
                        self._recv_gap_evidence.pop(op_id, None)

    def _arm_recv_timeout(self, tag: int, op: Any) -> None:
        with self._recv_cond:
            self._recv_deadlines[op.op_id] = (
                time.monotonic() + self._recv_pairing_timeout_s,
                tag,
                0,
            )
            self._recv_cond.notify_all()

    def _disarm_recv_timeout(self, op: Any) -> None:
        with self._recv_cond:
            self._recv_deadlines.pop(op.op_id, None)
            self._recv_gap_evidence.pop(op.op_id, None)

    def submit_send(
        self,
        seqno: int | None,
        tensor: Any,
        aux_tensor: Any,
        req: Any,
        future: Any,
    ) -> None:
        if self._stopped:
            # shutdown() put the sentinel in _sq and the sender thread is
            # gone: queueing here is a silent void (the future would never
            # resolve). This IO belongs to a released connection; the
            # queue layer re-resolves the rebuilt connection's fresh IO.
            raise RuntimeError(f"{self.tag}: IO is stopped (connection released)")
        # Fast fail on the edge: a frame larger than the negotiated block
        # can never reach the cloud. Queueing it would leave the request
        # awaiting forever because _do_send only finalizes the future.
        self._raise_if_frame_too_large(seqno, tensor, aux_tensor)
        # Absorb the reconnect window (peer restart / network break): a
        # send landing inside the gap would fail its op fail-fast.
        self._wait_reconnect_window()
        # Snapshot epochs belong to the upper-layer queue and may advance
        # without a transport break. Capture the transport generation too;
        # the channel validates it again at the real UCX commit point.
        transport_epoch = getattr(self._ch, "epoch", req.snapshot_epoch)
        # The caller enqueues the snapshot clone asynchronously on the
        # producer stream, while the sender thread D2Hs on this channel
        # stream. Order the D2H after that producer work or it can read
        # half-written bytes under back-to-back submits.
        producer = torch.accelerator.current_stream()
        self._stream.wait_stream(producer)
        if self._tr_submit_send:
            self._tr_submit_send = False
            lwd_logger.info(
                "[ucx-trace] %s SUBMIT_SEND seqno=%s payload=%dB aux=%dB sq=%d",
                self.tag,
                seqno,
                self._nbytes(tensor),
                (self._nbytes(aux_tensor) if aux_tensor is not None else 0),
                self._sq.qsize(),
            )
        # Serialize the final admission check with shutdown's sentinel. A task
        # admitted after the sender exits would never release its snapshot or
        # finalize its future.
        with self._budget_lock:
            if self._stopped:
                raise RuntimeError(f"{self.tag}: host IO is shut down")
            if req.snapshot_epoch != self._snapshot_epoch:
                raise LwdSeqnoDiscarded(f"{self.tag}: stale snapshot epoch")
            if seqno is not None:
                self._send_active[seqno] = req.snapshot_epoch
            self._sq.put(
                (
                    seqno,
                    tensor,
                    aux_tensor,
                    future,
                    req.snapshot_epoch,
                    req.snapshot_bytes,
                    transport_epoch,
                )
            )

    def submit_recv(
        self,
        seqno: int | None,
        req: Any,
        buffer: Any,
        aux_buffer: Any,
        future: Any,
        *,
        post_h2d: Any = None,
        wire_event: threading.Event | None = None,
    ) -> None:
        if self._stopped:
            # Symmetric with submit_send: the released connection's channel
            # would raise "closed" at the transport anyway -- fail here so
            # the caller sees a request-level error instead of a stuck
            # future.
            raise RuntimeError(f"{self.tag}: IO is stopped (connection released)")
        tag = seqno if seqno is not None else _NO_SEQNO_TAG
        if self._tr_submit_recv:
            self._tr_submit_recv = False
            lwd_logger.info(
                "[ucx-trace] %s SUBMIT_RECV seqno=%s tag=%d "
                "numel=%s aux_numel=%s stage=%s",
                self.tag,
                seqno,
                tag,
                buffer.numel(),  # symbolic-meta-ok: log-only size, not a meta shape
                aux_buffer.numel()
                if aux_buffer is not None
                else 0,  # symbolic-meta-ok: log-only size
                req.stage_segments is not None,
            )
        op = self._ch.recv(
            tag, cb=self._recv_cb(buffer, aux_buffer, future, req, post_h2d, wire_event)
        )
        self._arm_recv_timeout(tag, op)

    def _sync_skip_peer_session(self) -> None:
        """Drop old-session dedup entries; caller holds ``_skip_lock``."""
        peer_session = getattr(self._ch, "peer_session", None)
        if peer_session == self._skip_peer_session:
            return
        # Session zero means no peer has been adopted yet. The first adopt
        # keeps queued discard receives, so it only advances the baseline.
        if self._skip_peer_session:
            self._skip_armed.clear()
        self._skip_peer_session = peer_session

    def add_skipped(self, seqno: int) -> None:
        """Silently drop this seqno's frame on the recv side: a pre-armed
        discard recv (dedup within one peer session)."""
        if seqno is None or self._op != "recv":
            return
        if self._stopped:
            # A released connection's channel is closed: arming a wire
            # discard is pointless (the frames will never arrive) and the
            # channel would raise "closed" up through the skip chain into
            # the caller (the cloud's pre-recv drain paths). The queue-side
            # skip bookkeeping -- the FIFO advance -- already ran.
            return
        with self._skip_lock:
            self._sync_skip_peer_session()
            if seqno in self._skip_armed:
                return
            self._skip_armed.add(seqno)
        add_tombstone = getattr(self._ch, "add_recv_tombstone", None)
        if add_tombstone is not None:
            with self._budget_lock:
                epoch = self._snapshot_epoch
            add_tombstone(seqno, epoch=epoch)
        else:
            # Daemon fallback retains its existing discard-receive protocol.
            discard = getattr(self._ch, "recv_discard", None)
            if discard is not None:
                discard(seqno)
            else:
                self._ch.recv(seqno, cb=lambda op: None)
        # The skipped frame may have been dropped before its normal doorbell
        # ACK was sent.  Release the sender's slot lease explicitly; otherwise
        # its next frame on that slot waits forever.
        ack_skipped = getattr(self._ch, "ack_recv_skipped", None)
        if ack_skipped is not None:
            ack_skipped(seqno)

    def wait_ready(self, timeout: float | None = None) -> bool:
        return self._ch.wait_ready(timeout=timeout)

    def reset_peer_state(self) -> None:
        """Clear per-incarnation receive dedup without breaking a healthy link."""
        with self._skip_lock:
            self._skip_armed.clear()
            self._skip_peer_session = getattr(self._ch, "peer_session", None)

    def discard_send(self, seqno: int) -> None:
        with self._budget_lock:
            self._send_tombstones.add(seqno)
            active = seqno in self._send_active
            epoch = self._snapshot_epoch
        if not active:
            self._retire_send_tombstone(seqno, epoch)

    def _retire_send_tombstone(self, seqno: int | None, epoch: int) -> None:
        if seqno is None:
            return
        with self._budget_lock:
            if self._send_active.get(seqno) == epoch:
                self._send_active.pop(seqno, None)
        retire = getattr(self._ch, "retire_recv_tombstone", None)
        if retire is None:
            return
        try:
            retire(seqno, epoch)
        except Exception:
            # A missing notice is safe: the peer keeps the tombstone until reset.
            lwd_logger.exception("[LWD] %s failed to retire seqno=%s", self.tag, seqno)

    def reset_epoch(self, reason: str) -> None:
        self.advance_snapshot_epoch()
        self._ch.fail(reason)

    def force_teardown(self, reason: str) -> None:
        """Fail the current link and let the transport supervisor rebuild it."""
        with self._skip_lock:
            self._skip_armed.clear()
        self.reset_epoch(reason)

    def on_peer_restart(self, cb: Callable[[], None]) -> None:
        """Register the peer-restart hook (fires on the transport IO thread
        when the handshake session changes at link adopt). Embedded mode
        only: the port IS the channel there; the daemon protocol has no
        cross-process restart event yet, so registration no-ops there."""
        register = getattr(self._ch, "on_peer_restart", None)
        if register is None:
            return

        def on_restart() -> None:
            with self._skip_lock:
                # add_skipped can observe the new session first. In that case
                # this (possibly stale) callback must not erase its new arm.
                self._sync_skip_peer_session()
            cb()

        register(on_restart)

    def shutdown(self, timeout: float = 2.0) -> None:
        with self._budget_lock:
            if not self._stopped:
                self._stopped = True
                if self._send_thread is not None:
                    self._sq.put(None)
        with self._recv_cond:
            self._recv_cond.notify_all()
        if self._send_thread is not None:
            self._send_thread.join(timeout=timeout)
        # The channel close MUST run even when the sender thread missed the
        # join budget: close() unregisters the serve channel from the
        # shared listener FIRST. The old order (raise before close) left
        # the token registered on a stale half-dead channel -- every later
        # rebuild of the connection then died on "duplicate UHC3 token"
        # while the stale channel kept accepting the peer's new links,
        # wedging the recovery forever. close() itself does its full
        # cleanup before any raise, so it is safe to call here.
        self._ch.close(timeout=timeout)
        if self._send_thread is not None and self._send_thread.is_alive():
            # Diagnostics-only loud exit, AFTER the cleanup above.
            raise TimeoutError(
                f"{self.tag}: sender thread still running after {timeout}s shutdown"
            )
        with self._skip_lock:
            self._skip_armed.clear()

    # ------------------------------------------------------------------ #
    # Send: pool block (acquire_staging) -> direct D2H -> ch.send        #
    # ------------------------------------------------------------------ #
    def _sender_loop(self) -> None:
        assert self._device_index is not None
        torch.accelerator.set_device_index(self._device_index)
        while True:
            if lwd_observability.enabled:
                lwd_observability.heartbeat("ucx_sender", state=f"{self.tag} waiting")
            try:
                task = (
                    self._sq.get(timeout=1.0)
                    if lwd_observability.enabled
                    else self._sq.get()
                )
            except queue.Empty:
                continue
            if task is None:
                break
            seqno, tensor, aux_tensor, future, epoch, size, transport_epoch = task
            posted = False
            try:
                with self._budget_lock:
                    stale = epoch != self._snapshot_epoch or (
                        seqno is not None and seqno in self._send_tombstones
                    )
                if stale:
                    future._finalize(
                        error=LwdSeqnoDiscarded(
                            f"{self.tag}: send seqno={seqno} discarded"
                        )
                    )
                    continue
                posted = self._do_send(
                    seqno, tensor, aux_tensor, future, epoch, transport_epoch
                )
            except Exception as exc:  # noqa: BLE001
                lwd_logger.exception(
                    "[ucx-trace] %s SEND_FAILED seqno=%s err=%r", self.tag, seqno, exc
                )
                with contextlib.suppress(Exception):
                    future._finalize(error=exc)
            finally:
                if not posted:
                    self._retire_send_tombstone(seqno, epoch)
                self.release_snapshot(size)
                if lwd_observability.enabled:
                    lwd_observability.heartbeat(
                        "ucx_sender",
                        progress=True,
                        state=f"{self.tag} completed seqno={seqno}",
                    )

    def _do_send(
        self,
        seqno: int | None,
        tensor: Any,
        aux_tensor: Any,
        future: Any,
        epoch: int,
        transport_epoch: int,
    ) -> bool:
        payload_bytes = self._nbytes(tensor)
        aux_bytes = self._nbytes(aux_tensor) if aux_tensor is not None else 0
        total = payload_bytes + aux_bytes
        if total > self._block_bytes:
            # Defensive: submit_send already rejects this; keep the sender
            # path consistent if a frame is enqueued by another caller.
            self._raise_if_frame_too_large(seqno, tensor, aux_tensor)
            return
        # Library-pool staging block (pool depth = in-flight cap, i.e.
        # backpressure; blocks until one frees — the completion callback
        # releases it back; registration/rcache handled by the library).
        stg = self._ch.acquire_staging()
        sent = False
        try:
            with self._budget_lock:
                if epoch != self._snapshot_epoch or (
                    seqno is not None and seqno in self._send_tombstones
                ):
                    raise LwdSeqnoDiscarded(f"{self.tag}: stale send seqno={seqno}")
            tag = seqno if seqno is not None else _NO_SEQNO_TAG
            t0 = time.monotonic()
            with torch.inference_mode(), self._stream:
                mv = memoryview(stg.buf)
                dst = torch.frombuffer(mv[:payload_bytes], dtype=tensor.dtype)
                dst.copy_(tensor.reshape(dst.shape))
                if aux_bytes:
                    adst = torch.frombuffer(
                        mv[payload_bytes:total], dtype=aux_tensor.dtype
                    )
                    adst.copy_(aux_tensor.reshape(adst.shape))
            if self._tr_d2h:
                self._tr_d2h = False
                lwd_logger.info(
                    "[ucx-trace] %s SEND_D2H seqno=%s dur=%.1fms "
                    "(copy returned means host-readable; no such line = "
                    "stuck in D2H or staging acquire)",
                    self.tag,
                    seqno,
                    (time.monotonic() - t0) * 1000,
                )
            event = LwdHostDoneEvent()
            # bind BEFORE send: the handle must be in place before the
            # completion callback (IO thread) sets the event.
            future._bind(handles=[], done_event=event)
            future._mark_posted()
            self._ch.send(
                tag,
                stg.addr,
                total,
                ref=stg,
                cb=self._send_done(event, stg, future, epoch),
                epoch=transport_epoch,
            )
            sent = True
        finally:
            if not sent:
                self._ch.release_staging(stg)
        return sent

    def _send_done(
        self, event: LwdHostDoneEvent, stg: Any, future: Any, epoch: int
    ) -> Callable[[Any], None]:
        def cb(op) -> None:  # noqa: ANN001 - LwdUcxOp (lib IO thread)
            if lwd_observability.enabled:
                lwd_observability.heartbeat(
                    "ucx_io_activity",
                    progress=True,
                    state=f"{self.tag} SEND_DONE tag={op.tag}",
                )
            if self._tr_send_done:
                self._tr_send_done = False
                lwd_logger.info(
                    "[ucx-trace] %s SEND_DONE tag=%d size=%s err=%r",
                    self.tag,
                    op.tag,
                    op.size,
                    op.error,
                )
            # op completion = data handed over: return the staging block
            # to the library pool.
            try:
                self._ch.release_staging(stg)
                self._retire_send_tombstone(op.tag, epoch)
                if op.cancelled:
                    with contextlib.suppress(Exception):
                        future._finalize(
                            error=LwdSeqnoDiscarded(
                                f"{self.tag} send seqno={op.tag} discarded: "
                                f"{op.error!r}"
                            )
                        )
                elif op.error is not None:
                    with contextlib.suppress(Exception):
                        error_type = (
                            LwdLinkError
                            if getattr(op, "link_broken", False)
                            else LwdSeqnoError
                        )
                        future._finalize(
                            error=error_type(f"{self.tag} send failed: {op.error!r}")
                        )
                else:
                    future._finalize()
            finally:
                # Publish completion only after the terminal state is fixed.
                event.set()

        return cb

    # ------------------------------------------------------------------ #
    # Recv: lib IO thread callback -> H2D + descramble + staging -> bind  #
    # ------------------------------------------------------------------ #
    def _copy_stream_or_create(self) -> Any:
        if self._copy_stream is None:
            self._copy_stream = torch.Stream(device=self._device)
        return self._copy_stream

    def _recv_cb(
        self,
        buffer: Any,
        aux_buffer: Any,
        future: Any,
        req: Any,
        post_h2d: Any = None,
        wire_event: threading.Event | None = None,
    ) -> Callable[[Any], None]:
        stream = self._stream
        tag_str = self.tag

        def cb(op) -> None:  # noqa: ANN001 - LwdUcxOp (lib IO thread)
            if wire_event is not None:
                wire_event.set()
            self._disarm_recv_timeout(op)
            if op.cancelled:
                future._finalize(
                    error=LwdSeqnoDiscarded(f"{tag_str} recv seqno={op.tag} discarded")
                )
                return
            if self._device_index is not None:
                torch.accelerator.set_device_index(self._device_index)
            if lwd_observability.enabled:
                lwd_observability.heartbeat(
                    "ucx_io_activity",
                    progress=True,
                    state=f"{tag_str} RECV_DONE tag={op.tag}",
                )
            if self._tr_recv_done:
                self._tr_recv_done = False
                lwd_logger.info(
                    "[ucx-trace] %s RECV_DONE tag=%d len=%s err=%r",
                    tag_str,
                    op.tag,
                    len(op.data) if op.data is not None else None,
                    op.error,
                )
            if op.error is not None:
                with contextlib.suppress(Exception):
                    error_type = (
                        LwdLinkError
                        if getattr(op, "link_broken", False)
                        else LwdSeqnoError
                    )
                    future._finalize(
                        error=error_type(f"{tag_str} recv failed: {op.error!r}")
                    )
                return
            data = op.data
            try:
                payload_len = self._nbytes(buffer)
                aux_len = self._nbytes(aux_buffer) if aux_buffer is not None else 0
                if payload_len + aux_len != len(data):
                    err = ConnectionError(
                        f"payload size mismatch on {tag_str}: got {len(data)}B "
                        f"expect {payload_len}+{aux_len}"
                    )
                    future._finalize(error=err)
                    self._ch.fail(err)
                    return
                with torch.inference_mode(), stream:
                    mv = memoryview(data)
                    buffer.copy_(
                        torch.frombuffer(mv[:payload_len], dtype=buffer.dtype),
                        non_blocking=True,
                    )
                    if aux_buffer is not None:
                        aux_buffer.copy_(
                            torch.frombuffer(mv[payload_len:], dtype=aux_buffer.dtype),
                            non_blocking=True,
                        )
                    # The HCCL queue descrambles after _bridge_and_record;
                    # UCX must run the same logic after H2D and before
                    # recording done_event.
                    if post_h2d is not None:
                        post_h2d(buffer, req)
                    done_event = torch.Event()
                    done_event.record()
                staged_event = None
                if req.stage_segments is not None:
                    staged_event = self._stage_to_buffers(buffer, req, done_event)
                future._bind(
                    handles=[],
                    done_event=done_event,
                    tensor=buffer,
                    keepalive=(data,),
                    aux_tensor=aux_buffer,
                    staged_event=staged_event,
                )
                # daemon mode: data is a shm-block view — register the H2D
                # completion event so the port reaper can return the recv
                # block (embedded's LwdUcxOp has no such method; skip).
                recycle = getattr(op, "mark_recycle", None)
                if recycle is not None:
                    recycle(done_event)
            except Exception as exc:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    future._finalize(error=exc)

        return cb

    def _stage_to_buffers(self, buffer: Any, req: Any, done_event: Any) -> Any:
        """D2H-copy the main frame per stage_segment into each request's
        pinned buffer.

        Same semantics as the HCCL queue's staging path: the copy stream
        first waits done_event (descramble included), segments stay FIFO
        on one stream, staged_event is recorded after the last segment.
        """
        copy_stream = self._copy_stream_or_create()
        copy_stream.wait_event(done_event)
        with copy_stream:
            for dst, src_off, n in req.stage_segments:
                dst.copy_(buffer[src_off : src_off + n], non_blocking=True)
            staged_event = torch.Event()
            staged_event.record()
        return staged_event
