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

from ..lwd_types import LwdChannelType, LwdLinkError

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
        if config.op == "send":
            self._send_thread = threading.Thread(
                target=self._sender_loop, name=f"lwd-ucx-send-{self.tag}", daemon=True
            )
            self._send_thread.start()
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
                return
            time.sleep(_RECONNECT_POLL_S)
        if waited:
            lwd_logger.info(
                "[lwd-ucx] %s submit waited out a reconnect window", self.tag
            )

    @property
    def stopped(self) -> bool:
        """Whether shutdown() has begun on this IO: its threads are gone or
        leaving, so a queued task would silently vanish (a send's future
        never resolves and nobody errors). Submitters must fail fast."""
        return self._stopped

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
        self._sq.put((seqno, tensor, aux_tensor, future))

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
        self._ch.recv(
            tag, cb=self._recv_cb(buffer, aux_buffer, future, req, post_h2d, wire_event)
        )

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
        # daemon mode goes through recv_discard (occupies no recv block,
        # produces no completion); embedded falls back to the generic path
        # (a cb that discards).
        discard = getattr(self._ch, "recv_discard", None)
        if discard is not None:
            discard(seqno)
        else:
            self._ch.recv(seqno, cb=lambda op: None)

    def wait_ready(self, timeout: float | None = None) -> bool:
        return self._ch.wait_ready(timeout=timeout)

    def reset_peer_state(self) -> None:
        """Clear per-incarnation receive dedup without breaking a healthy link."""
        with self._skip_lock:
            self._skip_armed.clear()
            self._skip_peer_session = getattr(self._ch, "peer_session", None)

    def force_teardown(self, reason: str) -> None:
        """Fail the current link and let the transport supervisor rebuild it."""
        with self._skip_lock:
            self._skip_armed.clear()
        self._ch.fail(reason)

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
        self._stopped = True
        if self._send_thread is not None:
            self._sq.put(None)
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
            seqno, tensor, aux_tensor, future = task
            try:
                self._do_send(seqno, tensor, aux_tensor, future)
            except Exception as exc:  # noqa: BLE001
                lwd_logger.exception(
                    "[ucx-trace] %s SEND_FAILED seqno=%s err=%r", self.tag, seqno, exc
                )
                with contextlib.suppress(Exception):
                    future._finalize(error=exc)
            finally:
                if lwd_observability.enabled:
                    lwd_observability.heartbeat(
                        "ucx_sender",
                        progress=True,
                        state=f"{self.tag} completed seqno={seqno}",
                    )

    def _do_send(
        self, seqno: int | None, tensor: Any, aux_tensor: Any, future: Any
    ) -> None:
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
                tag, stg.addr, total, ref=stg, cb=self._send_done(event, stg, future)
            )
            sent = True
        finally:
            if not sent:
                self._ch.release_staging(stg)

    def _send_done(
        self, event: LwdHostDoneEvent, stg: Any, future: Any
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
            self._ch.release_staging(stg)
            event.set()
            if op.error is not None:
                with contextlib.suppress(Exception):
                    # Transport op errors are link-class: the consumers
                    # classify LwdLinkError as transient (peer restart /
                    # network outage) instead of a permanent failure.
                    future._finalize(
                        error=LwdLinkError(f"{self.tag} send failed: {op.error!r}")
                    )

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
                    # Transport op errors are link-class: the consumers
                    # classify LwdLinkError as transient (peer restart /
                    # network outage) instead of a permanent failure.
                    future._finalize(
                        error=LwdLinkError(f"{tag_str} recv failed: {op.error!r}")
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
