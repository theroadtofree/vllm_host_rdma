# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generic host-to-host transport library (UHC3 protocol family, UCT kernel).

Entry points: ``LwdUcxChannel.connect`` on the client side,
``LwdUcxChannel.serve`` for a dedicated port and
``LwdUcxChannel.serve_via`` to share an existing ``LwdUcxListener``;
data moves through ``send``/``send_bytes`` and ``recv``/``recv_into``,
while ``on_broken``/``on_peer_restart`` report asynchronous state.

Positioning: a tagged byte pipe. Channel creation (any number of
channels, not bound to up/down), send (host address in), recv
(standalone bytes or a caller buffer out), memory registration, the IO
thread, automatic reconnect on a broken link and peer-restart detection
are all internal. Device copies (D2H/H2D) and seqno/aux orchestration
belong to the caller -- this file imports no torch.

Connection model (UHC3, replaces UCP wireup): every UCX connection lands
on the yaml ``data_port``. The cloud binds a raw TCP listener; the edge
connects and stays connected (the TCP persists for the channel's
lifetime, doubling as the keepalive liveness channel). The UCT-level
exchange (device/iface/ep addresses + per-block rkeys) rides this same
TCP as the UHC3 handshake; ``uct_ep_connect_to_ep`` then connects the RC
QP pair directly -- no UCP wireup, no per-worker internal listener, no
extra TCP connection anywhere (the "app owns the exchange channel"
pattern shared by CANN hcomm and libfabric).

Data path on ONE UCT ep (rc_verbs is full-duplex):
  * small frames + doorbells + ACKs: UCT active messages (am_bcopy
    for control, am_zcopy from registered staging blocks for eager);
  * large frames: ``uct_ep_put_zcopy`` into the peer's pre-published
    slots, followed by a doorbell AM -- the same put/doorbell/ACK
    protocol UHC1 ran over UCP.

Composition:
    * reuses the uct.py bindings, the uct_link.py link object, the
      sock.py TCP helpers and the ucx_pool.py block pool;
    * the wire protocol is the UHC3 family: a byte stream where the tag
      travels in the AM header (8 bytes) and the length is the
      message body size. RoCE FCS/ICRC plus RC retransmission cover the
      wire end to end. Rollout unit is one whole channel pair.

Interface contract (same as UHC1, unchanged):
  * send(tag, addr, size) / recv(tag) / recv_into(tag, addr, cap)
  * broken link: every in-flight op ends with ERROR; connect side
    reconnects, serve side accepts the next connection
  * peer restart: session fingerprint change reported via
    on_peer_restart
  * tag range [0, 2^61): top bits reserved for doorbell/ACK markers

Deployment prerequisites: both peers point LD_LIBRARY_PATH at UCX 1.22;
the (dev,tl) resource comes from the topology (e.g.
rocep131s0f1/rc_verbs). QoS (traffic class / SL) is injected into the
iface config via uct_config_modify(IB_TRAFFIC_CLASS / IB_SL) before
uct_iface_open -- the same keys UCP's ucp_apply_uct_config_list writes.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import queue
import socket as _pysock
import struct
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vllm.logger import init_logger
from vllm.lwd_logger import lwd_file_logger, lwd_logger
from vllm.v1.lwd_comm.data_comm import sock as _sock
from vllm.v1.lwd_comm.data_comm.uct import (
    _UCS_OK,
    _dev_addr_ipv4,
    _dev_to_bind_ip,
    warn_source_mismatch,
)
from vllm.v1.lwd_comm.data_comm.uct_link import (
    _ADDR_HDR as _ADDR_HDR_MIN,
)
from vllm.v1.lwd_comm.data_comm.uct_link import (
    UctLink,
    addrs_blob_len,
    pack_caps_mtu,
    parse_caps_mtu,
)
from vllm.v1.lwd_comm.data_comm.ucx_pool import LwdUcxBlock, LwdUcxBlockPool

logger = init_logger(__name__)


class LwdHostDoneEvent:
    """Completion event for a send future (host side, device-agnostic).

    query() serves LwdCommFuture's done()/wait()/_finalize polling path;
    wait/wait_event are no-ops, because the IO thread already serialises
    frame order on the send link.
    """

    # Marker consulted by LwdTransferFuture.wait_on_current_stream:
    # a host event has no device ordering semantics, so ordering a
    # stream after it must be skipped.
    is_host_event = True

    def __init__(self) -> None:
        self._flag = threading.Event()

    def set(self) -> None:
        self._flag.set()

    def query(self) -> bool:
        return self._flag.is_set()

    def wait_event(self, _event_or_stream: Any) -> None:  # no-op
        pass

    def wait(self, _stream: Any = None) -> None:  # no-op
        """Reverse path of torch Stream.wait_event: a host event carries
        no device ordering semantics."""


# --------------------------------------------------------------------- #
# TCP keepalive (SO_KEEPALIVE, 5s idle / 1s interval / 3 probes)         #
# --------------------------------------------------------------------- #
_TCP_LEVEL = _pysock.IPPROTO_TCP
_TCP_KEEPIDLE = getattr(_pysock, "TCP_KEEPIDLE", 4)
_TCP_KEEPINTVL = getattr(_pysock, "TCP_KEEPINTVL", 5)
_TCP_KEEPCNT = getattr(_pysock, "TCP_KEEPCNT", 6)


def _set_keepalive(fd: int, idle: int = 5, intvl: int = 1, cnt: int = 3) -> None:
    """Enable TCP keepalive on a raw fd: the persistent handshake
    connection doubles as the liveness channel (peer death surfaces as
    a broken TCP within ~8s without any application-level heartbeat)."""
    opts = [
        (_pysock.SOL_SOCKET, _pysock.SO_KEEPALIVE, 1, "SO_KEEPALIVE"),
        (_TCP_LEVEL, _TCP_KEEPIDLE, idle, "TCP_KEEPIDLE"),
        (_TCP_LEVEL, _TCP_KEEPINTVL, intvl, "TCP_KEEPINTVL"),
        (_TCP_LEVEL, _TCP_KEEPCNT, cnt, "TCP_KEEPCNT"),
    ]
    for level, optname, value, what in opts:
        with contextlib.suppress(Exception):
            _sock.c_setsockopt_int(fd, level, optname, value, what=what)


# --------------------------------------------------------------------- #
# Configuration                                                          #
# --------------------------------------------------------------------- #
@dataclass
class LwdUcxConfig:
    """Transport configuration for one channel.

    Both peers must use the same block_mb: the larger sender truncates
    on the smaller receiver.

    block_mb:       per-block capacity (receive side ceiling; staging
                    side per-send ceiling).
    n_blocks:       number of receive/staging blocks.
    hs_timeout_s:   TCP handshake timeout (connect and accept sides).
    token:          channel identity, cross-checked in the handshake.
    early_max:      bound on stored early frames.
    traffic_class:  IB TC / RoCEv2 DSCP (rides UCT env IB_TRAFFIC_CLASS).
    sl:             IB SL / RoCEv2 PCP (rides UCT env IB_SL).
    dev_name / tl_name: the UCT resource to open (e.g.
                    "rocep131s0f1" / "rc_verbs"). Empty tl_name selects
                    rc_verbs; empty dev_name requires the caller to set
                    it (the edge derives it from the topology).
    bind_host:      explicit source IP for the handshake TCP (connect
                    side). Empty derives it from the SELECTED device's
                    GID netdev (uct._dev_to_bind_ip), so the handshake
                    egress follows the data-plane device under
                    source-based policy routing. Never bound on the
                    serve side.
    dp_addr:       the yaml edges.dp[].addr of this link's edge DP --
                    mismatch-only watchdog, never bound: when the
                    device-derived source differs from it, a WARNING
                    fires through the standard vllm logger (see
                    uct.warn_source_mismatch).
    """

    block_mb: int = 64
    n_blocks: int = 4
    hs_timeout_s: float = 5.0
    token: int = 0
    early_max: int = 0
    traffic_class: int | None = None
    sl: int | None = None
    backend: str = "uct"  # transport selector tag
    dev_name: str = ""
    tl_name: str = "rc_verbs"
    pool_staging: bool = False
    bind_host: str = ""
    dp_addr: str = ""


# --------------------------------------------------------------------- #
# Tag / control message constants (UHC1 wire, unchanged)                  #
# --------------------------------------------------------------------- #
_TAG_ACK = 1 << 61
_TAG_DOORBELL = 1 << 62
_TAG_USER_MAX = (1 << 61) - 1

# doorbell: tag, size, flags (bit0 = targeted -- the data was put straight
# into the receiver's pre-published consumer buffer, no slot involved)
_DB = struct.Struct("!QQB")
_DB_TARGETED = 1
_AKP = struct.Struct("!Q")

# --------------------------------------------------------------------- #
# Pre-published receive targets (UCP-rndv zero-copy scheme) over the     #
# persistent data_port TCP: the receiver registers its recv_into buffer  #
# and frames (tag, addr, rkey); the sender put_zcopy's directly into it. #
# Slot delivery remains the fallback (publish not yet arrived / failed). #
# --------------------------------------------------------------------- #
_TGT_MAGIC = b"TGT\0"
_TGT_FMT = "!4sQQI"  # magic, tag, addr, rkey_len
_TGT_HDR = struct.calcsize(_TGT_FMT)


def _tgt_pack(tag: int, addr: int, rkey: bytes) -> bytes:
    return struct.pack(_TGT_FMT, _TGT_MAGIC, tag, addr, len(rkey)) + rkey


def _tgt_hdr_parse(buf: bytes) -> tuple[int, int, int]:
    """Validate a target-publish header; return (tag, addr, rkey_len)."""
    magic, tag, addr, rkey_len = struct.unpack_from(_TGT_FMT, buf, 0)
    if magic != _TGT_MAGIC:
        raise ConnectionError(f"bad target-frame magic {magic!r}")
    if rkey_len > 256:
        raise ConnectionError(f"bad target rkey_len {rkey_len}")
    return tag, addr, rkey_len


# --------------------------------------------------------------------- #
# Handshake (UHC3): UCT addresses + caps, over the persistent TCP         #
# --------------------------------------------------------------------- #
_HS_MAGIC = b"UHC3\0\0\0\0"
_HS_FMT = "!8sQQQIII"  # magic, max_msg, session, token, n_slots, caps_len, am_max
_HS_HEADER = struct.Struct(_HS_FMT)
_HS_SESSION = int.from_bytes(os.urandom(8), "little")

# Peer-not-ready-yet failures (deployment start-sequence overlap, peer
# restart): the listener is not up yet, the route is not ready, or a
# half-started peer stalls/resets mid-handshake. The connect supervisor
# retries these BY DESIGN, so they never get a traceback (see
# _build_link/_build_from_fd): its every-10th one-line warning is the
# operator signal, and a full dump per retry during the normal startup
# overlap would bury real problems in noise.
_TRANSIENT_HS_ERRNOS = frozenset(
    (
        errno.ECONNREFUSED,
        errno.ETIMEDOUT,
        errno.EHOSTUNREACH,
        errno.ENETUNREACH,
        errno.ECONNRESET,
        errno.ECONNABORTED,
        errno.EAGAIN,
        errno.EPIPE,
    )
)


def _is_transient_hs_exc(exc: BaseException) -> bool:
    """Whether a handshake failure is peer-not-ready-yet. TimeoutError
    covers the socket timeouts of a half-started peer (SO_RCVTIMEO fires
    with errno unset). Deliberately errno-based beyond that: a token
    mismatch raised as a bare ConnectionError (errno None) is a REAL
    error and stays loud."""
    if isinstance(exc, TimeoutError):
        return True
    return isinstance(exc, OSError) and exc.errno in _TRANSIENT_HS_ERRNOS


_STATE_SNAPSHOT_S = 10.0
_EXPECTS_STUCK_S = 5.0

# default TL if the config does not pin one
_DEFAULT_TL = "rc_verbs"


def _hs_pack(max_msg: int, token: int, n_slots: int, am_max: int, caps: bytes) -> bytes:
    return (
        _HS_HEADER.pack(
            _HS_MAGIC, max_msg, _HS_SESSION, token, n_slots, len(caps), am_max
        )
        + caps
    )


def _hs_parse_header(
    hdr: bytes,
    local_max: int | None = None,
    expect_token: int | None = None,
) -> tuple[int, int, int, int, int, int]:
    """Validate the UHC3 header; return (max_msg, session, token, n_slots,
    caps_len, am_max). am_max is the peer's AM payload bound: a sender
    must keep every AM frame within min(local, peer) -- an AM larger than
    the RECEIVER's pre-posted buffer completes with 'local length error'
    and kills the receiver's QP and process."""
    magic, max_msg, session, token, n_slots, caps_len, am_max = _HS_HEADER.unpack(hdr)
    if magic != _HS_MAGIC:
        raise ConnectionError(
            f"bad handshake magic {magic!r}: the peer is not UHC3 "
            f"(ucx_channel); both ends must run the same library"
        )
    if caps_len > (1 << 24) or n_slots > 64:
        raise ConnectionError(f"bad handshake caps {caps_len}/{n_slots}")
    if am_max > (1 << 24):
        raise ConnectionError(f"bad handshake am_max {am_max}")
    if expect_token is not None and token != expect_token:
        raise ConnectionError(
            f"handshake token mismatch {token:#x} != {expect_token:#x}"
        )
    if local_max is not None and max_msg > local_max:
        raise ConnectionError(
            f"peer max_msg {max_msg} > local {local_max}: block_mb must match"
        )
    return max_msg, session, token, n_slots, caps_len, am_max


def _hs_recv_exact(fd: int, n: int) -> bytes:
    buf = ctypes.create_string_buffer(n)
    got = 0
    base = ctypes.addressof(buf)
    while got < n:
        m = _sock.c_recv_ptr(fd, base + got, n - got)
        if m == 0:
            raise ConnectionError("peer closed during UHC3 handshake")
        got += m
    return buf.raw


# --------------------------------------------------------------------- #
# Completion handle (UHC1, unchanged)                                     #
# --------------------------------------------------------------------- #
class LwdUcxOp:
    """Completion handle for one send/recv.

    Completion is signalled on the IO thread; done/wait may be called
    from any thread. On success: send -> size is valid; recv -> data
    (bytes) is valid; recv_into -> size is valid and the data is already
    in the caller buffer. On failure: wait raises RuntimeError and error
    is set. The user callback (cb) runs on the IO thread, so it may only
    submit asynchronous work -- it must never block.
    """

    __slots__ = (
        "tag",
        "size",
        "data",
        "error",
        "_ev",
        "_cb",
        "_ref",
        "_into_addr",
        "_into_cap",
    )

    def __init__(
        self,
        tag: int,
        cb: Callable[[LwdUcxOp], None] | None = None,
        ref: Any = None,
        into_addr: int = 0,
        into_cap: int = 0,
    ):
        self.tag = tag
        self.size = 0
        self.data: bytes | None = None
        self.error: BaseException | None = None
        self._ev = threading.Event()
        self._cb = cb
        self._ref = ref
        self._into_addr = into_addr
        self._into_cap = into_cap

    def _finish(
        self,
        *,
        data: bytes | None = None,
        size: int | None = None,
        error: BaseException | None = None,
    ) -> None:
        if self._ev.is_set():
            return
        self.data = data
        self.size = size if size is not None else (len(data) if data is not None else 0)
        self.error = error
        self._ref = None
        self._ev.set()
        cb = self._cb
        if cb is not None:
            try:
                cb(self)
            except Exception:  # noqa: BLE001
                logger.exception("[ucx-chan] op cb error tag=%s", self.tag)

    def done(self) -> bool:
        return self._ev.is_set()

    def wait(self, timeout: float | None = None) -> LwdUcxOp:
        if not self._ev.wait(timeout):
            raise TimeoutError(
                f"ucx channel op tag={self.tag} wait timed out ({timeout}s)"
            )
        if self.error is not None:
            raise RuntimeError(f"ucx channel op tag={self.tag} failed: {self.error}")
        return self

    def __repr__(self) -> str:  # pragma: no cover
        state = "ERR" if self.error else ("OK" if self._ev.is_set() else "PEND")
        return f"<LwdUcxOp tag={self.tag} {state} size={self.size}>"


# --------------------------------------------------------------------- #
# Channel                                                                 #
# --------------------------------------------------------------------- #
class LwdUcxChannel:
    """One bidirectional host-to-host channel: one UCT ep, one IO thread
    and one set of receive/staging blocks.

    Threading model: send/recv may be submitted from any thread and never
    block (an internal task queue absorbs them); completion callbacks and
    the user cb all fire on the IO thread, the same thread that
    dispatches tasks and drives uct_iface_progress. Link setup runs on
    the supervisor thread (connect side) or the accept thread (serve
    side); the resulting link reaches the IO thread through _linkq.
    """

    def __init__(self, cfg: LwdUcxConfig | None = None, *, name: str = "") -> None:
        c = cfg or LwdUcxConfig()
        self._block_bytes = max(1, int(c.block_mb)) << 20
        # floor 1 (was 2): a single-block channel is a valid configured
        # depth (data_plane_host.up/down_buffer_count, role default edge
        # up=1) and must not be silently raised, or the [ucx-mr] logs lie
        # about the MR count
        self._n_blocks = max(1, int(c.n_blocks))
        self._cfg_traffic_class = c.traffic_class
        self._cfg_sl = c.sl
        self._cfg_bind_host = c.bind_host
        self._cfg_dp_addr = c.dp_addr
        self._dev_name = c.dev_name
        self._tl_name = c.tl_name or _DEFAULT_TL
        self._hs_timeout_s = max(1.0, float(c.hs_timeout_s))
        self._token = int(c.token)
        self._early_max = c.early_max or self._n_blocks
        self._pool_staging = bool(c.pool_staging)
        self._name = name or "ucx-chan"
        self._role = ""

        self._pool = LwdUcxBlockPool(self._n_blocks, self._block_bytes)
        if self._pool_staging:
            for blk in self._pool.blocks:
                self._pool.release(blk)

        # recv pairing / early store
        self._expects: dict[int, deque[LwdUcxOp]] = {}
        self._expects_t0 = 0.0
        self._early: dict[int, deque[bytes]] = {}
        self._early_count = 0
        # slot leases released by the consumer: (gen, tag) pairs
        # ACKed from the IO loop (UCT posts must stay single-threaded)
        self._ack_todo: deque[int] = deque()

        # link lifecycle
        self._q: queue.Queue[Any | None] = queue.Queue()
        self._linkq: queue.Queue[_Link] = queue.Queue()
        self._ready = threading.Event()
        self._broken_event = threading.Event()
        self._stopped = False
        self._broken = False
        self._ep_err: int | None = None
        self._link: _Link | None = None
        self._gen = 0
        self._peer_session = 0
        self._peer_max_msg = 0

        # put-path state (IO thread)
        self._put_armed = False
        self._slot_last: dict[int, int] = {}
        self._slot_acked: dict[int, int] = {}

        # [ucx-mr] diagnostics (ERROR lines): channel-lifetime max MR usage,
        # "how many MRs does one channel use at peak during inference".
        # Survive link rebuilds (every new link re-registers the pool MRs
        # and starts target MRs from zero); the peaks only grow.
        self._mr_pool_n = 0  # pool MRs on the current link (= _n_blocks)
        self._mr_target_peak = 0  # peak target MRs held on one link
        self._mr_total_peak = 0  # peak pool + target MRs
        self._mr_inflight_peak = 0  # peak concurrent un-ACKed put slots
        self._mr_slots_used: set[int] = set()  # distinct peer slots ever used
        self._mr_targeted_used = False  # targeted (zero-copy) put seen
        # contention counters (the MR-count probe): a slot wait = the put
        # found its ACK-gated slot still busy; a staging wait = the D2H
        # producer found no free block. Zero waits at N blocks means N is
        # NOT the bottleneck; the event count is the demand above N.
        self._mr_slot_wait_n = 0
        self._mr_slot_wait_s = 0.0
        self._mr_slot_wait_max = 0.0
        self._mr_slot_wait_log_t = 0.0
        self._mr_stage_wait_n = 0
        self._mr_stage_wait_s = 0.0
        self._mr_stage_wait_max = 0.0
        self._mr_stage_wait_log_t = 0.0
        # online pressure gauge (rolling window): fed from the wait paths;
        # a sustained high blocked fraction means the MR count (or the
        # peer's consumption rate) is gating this channel -- the runtime
        # signal for automated action, not something to read from logs
        self._mr_press_lock = threading.Lock()
        self._mr_pressure_cb: Callable[[dict], None] | None = None
        self._mr_win_s = 10.0
        self._mr_press_th = 0.5
        self._mr_press_t = 0.0
        self._mr_press_base = (0, 0.0, 0, 0.0)  # (slot_n, slot_s, stage_n, stage_s)

        # user callbacks
        self._broken_cb: Callable[[BaseException], None] | None = None
        self._restart_cb: Callable[[], None] | None = None

        # threads
        self._sup_thread: threading.Thread | None = None
        self._acc_thread: threading.Thread | None = None
        self._srv_fd: int | None = None
        self._listener: LwdUcxListener | None = None
        self._thread = threading.Thread(
            target=self._run, name=f"ucx-chan-io-{self._name}", daemon=True
        )
        self._thread.start()

    # ------------------------------------------------------------------ #
    # Channel creation                                                   #
    # ------------------------------------------------------------------ #
    @classmethod
    def connect(
        cls,
        host: str,
        port: int,
        *,
        cfg: LwdUcxConfig | None = None,
        auto_reconnect: bool = True,
        label: str = "",
    ) -> LwdUcxChannel:
        """Client side: connect in the background (retry with backoff);
        rebuild the link automatically after a break. ``label`` is appended
        to the channel name (the wiring layer passes the channel direction,
        e.g. 'lwd_up', so the log lines are attributable per direction)."""
        ch = cls(cfg, name=f"cli:{host}:{port}" + (f"/{label}" if label else ""))
        ch._role = "connect"
        logger.warning(
            "[ucx-chan] %s connect token=%#x hs=%ss",
            ch._name,
            ch._token,
            ch._hs_timeout_s,
        )
        ch._sup_thread = threading.Thread(
            target=ch._supervise,
            args=(host, port, auto_reconnect),
            name=f"ucx-chan-sup-{ch._name}",
            daemon=True,
        )
        ch._sup_thread.start()
        return ch

    @classmethod
    def serve(
        cls, host: str, port: int, *, cfg: LwdUcxConfig | None = None, label: str = ""
    ) -> LwdUcxChannel:
        """Server side on a dedicated port: accept, handshake, adopt.
        ``label`` is appended to the channel name (channel direction)."""
        ch = cls(cfg, name=f"srv:{port}" + (f"/{label}" if label else ""))
        ch._role = "serve"
        ch._srv_fd = _sock.c_open()
        if ch._cfg_traffic_class is not None:
            _sock.c_set_tos(ch._srv_fd, ch._cfg_traffic_class)
        _sock.c_setsockopt_int(
            ch._srv_fd,
            _sock._SOL_SOCKET,
            _sock._SO_REUSEADDR,
            1,
            what="SO_REUSEADDR",
        )
        _sock.c_bind(ch._srv_fd, host, port)
        _sock.c_listen(ch._srv_fd, 1)
        ch._acc_thread = threading.Thread(
            target=ch._accept_loop,
            args=(port,),
            name=f"ucx-chan-acc-{port}",
            daemon=True,
        )
        ch._acc_thread.start()
        logger.warning(
            "[ucx-chan] %s handshake listening on %s:%d", ch._name, host, port
        )
        return ch

    @classmethod
    def serve_via(
        cls, listener: LwdUcxListener, *, cfg: LwdUcxConfig | None = None, label: str = ""
    ) -> LwdUcxChannel:
        """Shared-listener form: the channel does not bind, the listener
        hands it connections by token. ``label`` is appended to the channel
        name (channel direction)."""
        c = cfg or LwdUcxConfig()
        ch = cls(
            c, name=f"srv:{listener.port}:{c.token:x}" + (f"/{label}" if label else "")
        )
        ch._role = "serve"
        ch._listener = listener
        try:
            listener.register(ch._token, ch, name=ch._name)
        except Exception:
            ch.close()
            raise
        return ch

    # ------------------------------------------------------------------ #
    # Public API (UHC1, unchanged)                                        #
    # ------------------------------------------------------------------ #
    def send(
        self,
        tag: int,
        addr: int,
        size: int,
        *,
        ref: Any = None,
        cb: Callable[[LwdUcxOp], None] | None = None,
    ) -> LwdUcxOp:
        self._check_open()
        _check_tag(tag)
        if size < 0:
            raise ValueError(f"size {size} < 0")
        if not addr:
            raise ValueError(f"addr {addr!r} invalid")
        op = LwdUcxOp(tag, cb=cb, ref=ref)
        self._q.put(("send", tag, addr, size, op))
        return op

    def send_bytes(
        self, tag: int, data: bytes, *, cb: Callable[[LwdUcxOp], None] | None = None
    ) -> LwdUcxOp:
        self._check_open()
        _check_tag(tag)
        addr = ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p).value
        op = LwdUcxOp(tag, cb=cb, ref=data)
        self._q.put(("send", tag, addr, len(data), op))
        return op

    def acquire_staging(self) -> LwdUcxBlock:
        if not self._pool_staging:
            raise RuntimeError(f"acquire_staging on non-staging channel {self._name}")
        # t0 before the first get: the poll timeout IS the wait (the queue's
        # condition blocks inside get), so the measured duration covers the
        # first 50ms poll too -- starting the clock only after a failed poll
        # would undercount every event by up to one poll cycle
        t0 = time.monotonic()
        waited = False
        while True:
            blk = self._pool.get(timeout=0.05)
            if blk is not None:
                if waited:
                    now = time.monotonic()
                    self._mr_stage_wait_n += 1
                    self._mr_stage_wait_s += now - t0
                    if now - t0 > self._mr_stage_wait_max:
                        self._mr_stage_wait_max = now - t0
                    # first event + every 100th + at most one line per minute
                    # with new events (same policy as the slot-wait log)
                    if (
                        self._mr_stage_wait_n == 1
                        or self._mr_stage_wait_n % 100 == 0
                        or now - self._mr_stage_wait_log_t >= 60.0
                    ):
                        self._mr_stage_wait_log_t = now
                        logger.error(
                            "[ucx-mr] %s staging-wait: events=%d total=%.3fs "
                            "max=%.1fms mean=%.2fms (D2H producer blocked on "
                            "the %d-block staging pool; demand exceeds the "
                            "current MR count)",
                            self._name,
                            self._mr_stage_wait_n,
                            self._mr_stage_wait_s,
                            self._mr_stage_wait_max * 1e3,
                            self._mr_stage_wait_s / self._mr_stage_wait_n * 1e3,
                            len(self._pool),
                        )
                    self._mr_pressure_tick(now)
                return blk
            waited = True
            if self._stopped:
                raise RuntimeError(f"staging wait aborted (shutdown) on {self._name}")

    def release_staging(self, blk: LwdUcxBlock) -> None:
        self._pool.release(blk)

    def set_mr_pressure_callback(
        self,
        cb: Callable[[dict], None] | None,
        window_s: float = 10.0,
        threshold: float = 0.5,
    ) -> None:
        """Register the online MR-pressure signal: fired from the wait
        paths when this channel's thread(s) spent >= ``threshold`` of the
        last ``window_s`` blocked on the staging pool or ACK-gated slots.
        The payload is the mr_stats() dict plus the window's blocked
        fraction. The 0.5 default is calibrated as "demand ≈ 2x the
        current pipeline capacity" (queueing-delay cliff territory);
        lower it for earlier warning, raise it for fewer alarms."""
        self._mr_pressure_cb = cb
        self._mr_win_s = max(1.0, float(window_s))
        self._mr_press_th = min(1.0, max(0.05, float(threshold)))

    def mr_stats(self) -> dict:
        """Point-in-time MR usage counters (observability poll point)."""
        link = self._link
        return {
            "name": self._name,
            "n_blocks": self._n_blocks,
            "peer_n_slots": link.peer_n_slots if link is not None else 0,
            "inflight_peak": self._mr_inflight_peak,
            "slot_wait_n": self._mr_slot_wait_n,
            "slot_wait_s": round(self._mr_slot_wait_s, 3),
            "stage_wait_n": self._mr_stage_wait_n,
            "stage_wait_s": round(self._mr_stage_wait_s, 3),
        }

    def _mr_pressure_tick(self, now: float) -> None:
        """Rolling-window pressure check, fed from both wait paths: it is
        only ever called when a wait happened (no waits == no pressure by
        definition), at most once per window. Fires the registered callback
        (and one ERROR line) when >= 50% of the window was blocked."""
        with self._mr_press_lock:
            if now - self._mr_press_t < self._mr_win_s:
                return
            if not self._mr_press_t:
                # first call: take the baseline, no signal yet
                self._mr_press_t = now
                self._mr_press_base = (
                    self._mr_slot_wait_n,
                    self._mr_slot_wait_s,
                    self._mr_stage_wait_n,
                    self._mr_stage_wait_s,
                )
                return
            elapsed = now - self._mr_press_t
            _sn0, ss0, _gn0, gs0 = self._mr_press_base
            blocked = min(
                1.0,
                ((self._mr_slot_wait_s - ss0) + (self._mr_stage_wait_s - gs0))
                / elapsed,
            )
            self._mr_press_t = now
            self._mr_press_base = (
                self._mr_slot_wait_n,
                self._mr_slot_wait_s,
                self._mr_stage_wait_n,
                self._mr_stage_wait_s,
            )
            fired = blocked >= self._mr_press_th
        if not fired:
            return
        stats = self.mr_stats()
        stats["window_s"] = round(self._mr_win_s, 1)
        stats["window_blocked"] = round(blocked, 3)
        logger.error(
            "[ucx-mr] %s pressure: %.0f%% of the last %.0fs the data plane "
            "made its thread wait (MR count or peer consumption is gating "
            "this channel); stats=%r",
            self._name,
            blocked * 100,
            self._mr_win_s,
            stats,
        )
        cb = self._mr_pressure_cb
        if cb is not None:
            with contextlib.suppress(Exception):
                cb(stats)

    def recv(
        self, tag: int, *, cb: Callable[[LwdUcxOp], None] | None = None
    ) -> LwdUcxOp:
        self._check_open()
        _check_tag(tag)
        op = LwdUcxOp(tag, cb=cb)
        self._q.put(("recv", tag, op))
        return op

    def recv_into(
        self,
        tag: int,
        addr: int,
        cap: int,
        *,
        cb: Callable[[LwdUcxOp], None] | None = None,
    ) -> LwdUcxOp:
        self._check_open()
        _check_tag(tag)
        if cap <= 0:
            raise ValueError(f"cap {cap} <= 0")
        op = LwdUcxOp(tag, cb=cb, into_addr=addr, into_cap=cap)
        self._q.put(("recv", tag, op))
        return op

    def on_broken(self, cb: Callable[[BaseException], None]) -> None:
        self._broken_cb = cb

    def on_peer_restart(self, cb: Callable[[], None]) -> None:
        self._restart_cb = cb

    def fail(self, reason: BaseException | str) -> None:
        if self._stopped or self._link is None:
            return
        err = reason if isinstance(reason, BaseException) else RuntimeError(str(reason))
        self._fail_all_pending(err)

    def wait_ready(self, timeout: float | None = None) -> bool:
        return self._ready.wait(timeout)

    @property
    def ready(self) -> bool:
        return self._ready.is_set() and not self._broken

    @property
    def broken(self) -> bool:
        return self._broken

    @property
    def name(self) -> str:
        return self._name

    @property
    def max_msg(self) -> int:
        return self._block_bytes

    @property
    def peer_max_msg(self) -> int:
        return self._peer_max_msg

    @property
    def peer_session(self) -> int:
        return self._peer_session

    def close(self, timeout: float = 2.0) -> None:
        self._stopped = True
        if self._listener is not None:
            self._listener.unregister(self._token, self)
        self._ready.set()
        self._broken_event.set()
        with contextlib.suppress(queue.Full):
            self._q.put_nowait(None)
        if self._srv_fd is not None:
            with contextlib.suppress(Exception):
                _sock.c_close(self._srv_fd)
            self._srv_fd = None
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        for th in (self._sup_thread, self._acc_thread):
            if th is not None:
                th.join(timeout=timeout)
        threads = (self._thread, self._sup_thread, self._acc_thread)
        if any(th is not None and th.is_alive() for th in threads):
            raise TimeoutError(
                f"ucx channel {self._name} threads still running during close"
            )
        while True:
            try:
                link = self._linkq.get_nowait()
            except queue.Empty:
                break
            link.close()
        if self._link is not None:
            self._link.close()
            self._link = None
        err = RuntimeError("channel closed")
        while True:
            try:
                task = self._q.get_nowait()
            except queue.Empty:
                break
            if task is not None:
                with contextlib.suppress(Exception):
                    task[-1]._finish(error=err)
        for q in self._expects.values():
            for op in q:
                with contextlib.suppress(Exception):
                    op._finish(error=err)
        self._expects.clear()
        self._early.clear()
        self._early_count = 0

    def __enter__(self) -> LwdUcxChannel:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._stopped:
            raise RuntimeError(f"ucx channel {self._name} closed")

    # ------------------------------------------------------------------ #
    # Link setup (connect supervisor / serve accept thread)              #
    # ------------------------------------------------------------------ #
    def _supervise(self, host: str, port: int, auto_reconnect: bool) -> None:
        import errno as _errno

        backoff = 0.2
        tries = 0
        while not self._stopped:
            if self._ready.is_set() and not self._broken:
                self._broken_event.wait(timeout=1.0)
                continue
            if self._ready.is_set() and self._broken and not auto_reconnect:
                break
            try:
                link = self._build_link(host, port)
            except OSError as exc:
                tries += 1
                hint = (
                    " [peer listener not ready]"
                    if exc.errno == _errno.ECONNREFUSED
                    else ""
                )
                if tries % 10 == 1:
                    logger.warning(
                        "[ucx-chan] %s connect %s:%d deferred (%r), retrying "
                        "(backoff %.1fs)%s",
                        self._name,
                        host,
                        port,
                        exc,
                        backoff,
                        hint,
                    )
                time.sleep(backoff)
                backoff = min(backoff * 2, 5.0)
                continue
            except Exception as exc:  # noqa: BLE001
                tries += 1
                if tries % 10 == 1:
                    logger.warning(
                        "[ucx-chan] %s connect failed (%r), backoff %.1fs",
                        self._name,
                        exc,
                        backoff,
                    )
                time.sleep(backoff)
                backoff = min(backoff * 2, 5.0)
                continue
            tries = 0
            backoff = 0.2
            self._linkq.put(link)
            link.adopted.wait(timeout=10.0)

    def _accept_loop(self, port: int) -> None:
        while not self._stopped:
            try:
                srv_fd = self._srv_fd
                if srv_fd is None:
                    return
                fd, peer = _sock.c_accept(srv_fd)
            except OSError as exc:
                if self._stopped:
                    break
                logger.error(
                    "[ucx-chan] %s accept failed on port %d: %r",
                    self._name,
                    port,
                    exc,
                )
                time.sleep(0.2)
                continue
            try:
                self._linkq.put(self._build_from_fd(fd))
                logger.warning(
                    "[ucx-chan] %s accepted from %s port %d",
                    self._name,
                    peer,
                    port,
                )
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "[ucx-chan] %s handshake with %s failed: %r",
                    self._name,
                    peer,
                    exc,
                )

    def _build_link(self, host: str, port: int) -> _Link:
        """Connect side: TCP connect to data_port, exchange UHC3, connect
        the UCT ep, return a link ready for the IO thread to adopt.
        The TCP fd stays open for the channel's lifetime (keepalive)."""
        # every stage below logs its own completion, and the except logs
        # the full traceback: the supervisor retries silently otherwise
        # and a half-built link leaves no trace of WHY
        lwd_file_logger.info(
            "[ucx-chan][hs] %s: building link towards %s:%d",
            self._name,
            host,
            port,
        )
        try:
            link = _Link(self)
        except Exception:
            logger.exception(
                "[ucx-chan][hs] %s: UCT link construction failed",
                self._name,
            )
            raise
        fd = _sock.c_open()
        try:
            # Source-IP bind BEFORE connect: the route lookup then carries
            # this address, so a "from <ip>" policy rule (ip rule) matches
            # instead of falling through to main's default route. Priority:
            # explicit cfg, else the DEVICE ADDRESS's selected GID (the
            # exact source UCX's QPs use -- the address bytes are already
            # in hand, zero cost; multi-IP netdevs included), else the
            # sysfs ndev fallback. A derivation failure only skips the
            # bind (kernel routing, today's behavior), never the link.
            bind_ip = self._cfg_bind_host
            if not bind_ip:
                bind_ip = _dev_addr_ipv4(
                    bytes(link._link._dev_addr)
                ) or _dev_to_bind_ip(link._link.dev_name)
                if bind_ip:
                    # Typical deployment: the yaml edges.dp[].addr IS this
                    # device's IP; a mismatch means policy routing keyed on
                    # the yaml address will not match the real egress.
                    warn_source_mismatch(
                        bind_ip, self._cfg_dp_addr, link._link.dev_name
                    )
            if bind_ip:
                try:
                    _sock.c_bind(fd, bind_ip, 0)
                    lwd_logger.info(
                        "[ucx-chan][hs] %s: handshake TCP bound to source %s"
                        " (selected device %r)",
                        self._name,
                        bind_ip,
                        link._link.dev_name,
                    )
                except OSError as exc:
                    logger.warning(
                        "[ucx-chan][hs] %s: bind source %s failed %s;"
                        " connecting with kernel-chosen source",
                        self._name,
                        bind_ip,
                        exc,
                    )
            if self._cfg_traffic_class is not None:
                _sock.c_set_tos(fd, self._cfg_traffic_class)
            _sock.c_connect_timeout(fd, host, port, self._hs_timeout_s)
            lwd_file_logger.info(
                "[ucx-chan][hs] %s: TCP connected to %s:%d",
                self._name,
                host,
                port,
            )
            _sock.c_set_sock_timeouts(fd, self._hs_timeout_s)
            _set_keepalive(fd)
            # send our UHC3 hello (UCT addresses + caps + our AM bound)
            mine = _hs_pack(
                self._block_bytes,
                self._token,
                link.caps_n_slots,
                link.am_max,
                link.caps_blob,
            )
            _sock.c_send_bytes(fd, mine)
            lwd_file_logger.info(
                "[ucx-chan][hs] %s: hello sent (%d bytes, %d slots)",
                self._name,
                len(mine),
                link.caps_n_slots,
            )
            # receive the peer's UHC3 reply
            hdr = _hs_recv_exact(fd, _HS_HEADER.size)
            max_msg, session, token, n_slots, caps_len, peer_am = _hs_parse_header(
                hdr, self._block_bytes, self._token
            )
            caps = _hs_recv_exact(fd, caps_len) if caps_len else b""
            lwd_file_logger.info(
                "[ucx-chan][hs] %s: peer hello parsed (max_msg=%d "
                "session=%d n_slots=%d caps_len=%d am_max %d->%d)",
                self._name,
                max_msg,
                session,
                n_slots,
                caps_len,
                link.am_max,
                peer_am,
            )
            link.peer_session = session
            link.peer_max_msg = max_msg
            link.peer_am_max = peer_am
            link.set_peer_caps(n_slots, caps)
            # the body starts after the fixed header: the peer's
            # pack_addresses() blob is the first part of the caps
            link.connect_peer(caps)
            lwd_file_logger.info(
                "[ucx-chan][hs] %s: uct_ep_connect_to_ep done -- link up",
                self._name,
            )
            link.tcp_fd = fd  # the channel owns the fd (keepalive)
        except Exception as exc:
            # Split by failure class: peer-not-ready-yet (refused/timeout/
            # unreachable, or a half-started peer stalling the hello) is
            # transient -- the connect supervisor retries it by design and
            # its every-10th one-line warning is the operator signal, so
            # these carry no traceback and only a debug trace per attempt.
            # Anything else is a real half-built-link error: full detail,
            # because a silently-retrying supervisor must leave a trace.
            if _is_transient_hs_exc(exc):
                lwd_logger.debug(
                    "[ucx-chan][hs] %s: %s:%d not ready yet (%r); supervisor retries",
                    self._name,
                    host,
                    port,
                    exc,
                )
            else:
                lwd_logger.warning(
                    "[ucx-chan][hs] %s: handshake with %s:%d failed",
                    self._name,
                    host,
                    port,
                    exc_info=True,
                )
            with contextlib.suppress(Exception):
                _sock.c_close(fd)
            link.close()
            raise
        return link

    def _build_from_fd(self, fd: int, hdr: bytes | None = None) -> _Link:
        """Serve side: finish the handshake on an accepted fd, connect the
        UCT ep. The fd stays open (keepalive)."""
        try:
            link = _Link(self)
        except Exception:
            logger.exception(
                "[ucx-chan][hs] %s: UCT link construction failed (serve)",
                self._name,
            )
            raise
        try:
            _sock.c_set_sock_timeouts(fd, self._hs_timeout_s)
            _set_keepalive(fd)
            if hdr is None:
                hdr = _hs_recv_exact(fd, _HS_HEADER.size)
            max_msg, session, token, n_slots, caps_len, peer_am = _hs_parse_header(
                hdr, self._block_bytes, self._token
            )
            caps = _hs_recv_exact(fd, caps_len) if caps_len else b""
            lwd_file_logger.info(
                "[ucx-chan][hs] %s: peer hello parsed (serve: max_msg=%d "
                "session=%d n_slots=%d caps_len=%d am_max %d->%d)",
                self._name,
                max_msg,
                session,
                n_slots,
                caps_len,
                link.am_max,
                peer_am,
            )
            # reply with our UHC3 (addresses + caps + our AM bound)
            mine = _hs_pack(
                self._block_bytes,
                self._token,
                link.caps_n_slots,
                link.am_max,
                link.caps_blob,
            )
            _sock.c_send_bytes(fd, mine)
            link.peer_session = session
            link.peer_max_msg = max_msg
            link.peer_am_max = peer_am
            link.set_peer_caps(n_slots, caps)
            link.connect_peer(caps)
            lwd_file_logger.info(
                "[ucx-chan][hs] %s: uct_ep_connect_to_ep done -- link up (serve)",
                self._name,
            )
            link.tcp_fd = fd
        except Exception as exc:
            # Same split as _build_link: a restarting peer's half-handshake
            # (recv timeout, reset) is transient -- the accept loop moves on
            # to the next connection, so no traceback, debug trace only.
            # Real errors (token mismatch, caps parse, ep connect) keep the
            # full detail: this is the standard logger, they are visible in
            # default deployments and MUST stay loud.
            if _is_transient_hs_exc(exc):
                lwd_logger.debug(
                    "[ucx-chan][hs] %s: accepted peer went away mid-handshake "
                    "(%r); accepting next",
                    self._name,
                    exc,
                )
            else:
                logger.exception(
                    "[ucx-chan][hs] %s: handshake on accepted fd failed",
                    self._name,
                )
            with contextlib.suppress(Exception):
                _sock.c_close(fd)
            link.close()
            raise
        return link

    def _accept_fd(self, fd: int, hdr: bytes, peer: str) -> None:
        """After the shared listener routed a connection here."""
        link = self._build_from_fd(fd, hdr)
        self._linkq.put(link)
        logger.warning(
            "[ucx-chan] %s accepted from %s port %d",
            self._name,
            peer,
            self._listener.port if self._listener is not None else -1,
        )

    # ------------------------------------------------------------------ #
    # IO main loop                                                       #
    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        last_log = 0.0
        while True:
            # slot leases released by the consumer: ACK from THIS thread
            # (UCT serialized mode forbids posting AMs elsewhere)
            while True:
                try:
                    gen, tag = self._ack_todo.popleft()
                except IndexError:
                    break
                if gen == self._gen and not self._broken:
                    self._send_ack(tag)
            with contextlib.suppress(queue.Empty):
                link = self._linkq.get_nowait()
                if link is not None:
                    self._adopt_link(link)
            task = None
            if self._ready.is_set() or self._broken or self._stopped:
                with contextlib.suppress(queue.Empty):
                    task = self._q.get(timeout=0.005)
            else:
                time.sleep(0.005)
            if task is None and self._stopped:
                break
            if task is not None:
                if not self._ready.is_set() or self._broken:
                    task[-1]._finish(
                        error=RuntimeError(
                            f"ucx channel {self._name} not available ("
                            + (
                                "first connect pending)"
                                if not self._ready.is_set()
                                else "reconnecting)"
                            )
                        )
                    )
                    continue
                try:
                    self._dispatch(task)
                except Exception as exc:  # noqa: BLE001
                    self._broken = True
                    self._broken_event.set()
                    task[-1]._finish(error=exc)
                    logger.error("[ucx-chan] %s broken: %r", self._name, exc)
            try:
                self._progress_link()
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "[ucx-chan] %s progress error (continuing): %r",
                    self._name,
                    exc,
                )
            now = time.monotonic()
            if now - last_log >= _STATE_SNAPSHOT_S:
                last_log = now
                self._log_state(now)

    def _log_state(self, now: float) -> None:
        if (
            self._expects
            and self._expects_t0
            and now - self._expects_t0 > _EXPECTS_STUCK_S
        ):
            logger.error(
                "[ucx-chan] %s recv expects stuck %.1fs: tags=%d min_tag=%d early=%d",
                self._name,
                now - self._expects_t0,
                len(self._expects),
                min(self._expects),
                self._early_count,
            )
            return
        if not (self._expects or self._early_count or self._broken):
            return
        lwd_logger.info(
            "[ucx-chan][stall] %s expects=%d(tags=%d) early=%d broken=%s op=%s",
            self._name,
            sum(len(q) for q in self._expects.values()),
            len(self._expects),
            self._early_count,
            self._broken,
            "send" if self._pool_staging else "recv",
        )

    def _target_reader(self, link: _Link) -> None:
        """Read peer-published receive targets off the persistent
        data_port TCP (frames of _tgt_pack), one thread per adopted
        link. The handshake receive timeout is cleared first (a timeout
        mid-frame would corrupt the stream): recv blocks until the peer
        sends a frame or the fd closes on link teardown; liveness is the
        TCP keepalive's job, not this loop's. Exits on any error --
        sends then simply fall back to slot delivery."""
        fd = link.tcp_fd
        with contextlib.suppress(Exception):
            _sock.c_set_sock_timeouts(fd, 0)  # timeval{0,0} = blocking
        while not self._stopped and self._link is link:
            try:
                hdr = _hs_recv_exact(fd, _TGT_HDR)
                tag, addr, rkey_len = _tgt_hdr_parse(hdr)
                rkey = _hs_recv_exact(fd, rkey_len) if rkey_len else b""
                link.add_peer_target(tag, addr, rkey)
                lwd_file_logger.info(
                    "[ucx-chan][tgt] %s peer target tag=%d addr=%#x "
                    "(direct put enabled)",
                    self._name,
                    tag,
                    addr,
                )
            except Exception as exc:  # noqa: BLE001
                # fd closed by link.close() is the normal exit; anything
                # else just degrades the sender to slot delivery
                if not isinstance(exc, (ConnectionError, OSError)):
                    logger.exception(
                        "[ucx-chan][tgt] %s target reader failed",
                        self._name,
                    )
                return

    def _progress_link(self) -> None:
        """Drive the UCT iface: AM receive callbacks and zcopy completion
        callbacks all fire inside uct_iface_progress()."""
        if self._link is None or not self._ready.is_set():
            return
        self._link.progress()
        if self._ep_err is not None and not self._broken:
            self._fail_all_pending(RuntimeError(f"ucx ep error status={self._ep_err}"))

    def _on_ep_error(self, status: int) -> None:
        self._ep_err = status
        logger.error("[ucx-chan] %s ep error status=%d", self._name, status)

    def _dispatch(self, task: tuple) -> None:
        if task[0] == "send":
            _, tag, addr, size, op = task
            self._do_send(tag, addr, size, op)
        else:
            _, tag, op = task
            self._do_recv(tag, op)

    def _adopt_link(self, link: _Link) -> None:
        """Swap links inside the IO thread: tear down the old one, reset
        state, become available again."""
        self._broken_event.clear()
        try:
            if self._expects:
                self._fail_all_pending(
                    RuntimeError("link replaced: in-flight ops dropped")
                )
            old = self._link
            self._link = None
            if old is not None:
                old.close()
            if not self._pool_staging:
                self._pool.reset()
            self._early.clear()
            self._early_count = 0
            self._link = link
            self._ep_err = None
            self._broken = False
            self._peer_max_msg = link.peer_max_msg
            # Transport hard rule (rc_verbs): an AM frame must fit the
            # peer's pre-posted receive buffer (am.max_bcopy ~ 8.2K), so
            # frames above it can ONLY travel as RMA put. In this
            # deployment every data frame is a hidden-state frame
            # (T * hidden_size * 2 + int segments, both directions), so
            # even one decode token exceeds the bound: put carries all
            # data, AM carries control (doorbells/acks).
            self._put_armed = link.peer_n_slots > 0
            self._slot_last.clear()
            self._slot_acked.clear()
            restart = (
                self._peer_session != 0 and self._peer_session != link.peer_session
            )
            self._peer_session = link.peer_session
            # target reader: consumes peer-published recv_into buffers
            # off the persistent TCP for direct (zero-copy) puts
            if link.tcp_fd is not None:
                threading.Thread(
                    target=self._target_reader,
                    args=(link,),
                    name=f"ucx-chan-tgt:{self._name}",
                    daemon=True,
                ).start()
            self._ready.set()
            self._broken_event.clear()
            self._gen += 1
            logger.warning(
                "[ucx-chan] %s up gen=%d peer_session=%016x%s max_msg=%dMiB "
                "put=%s paths=%d lanes=%d eps=%d",
                self._name,
                self._gen,
                link.peer_session,
                " PEER-RESTARTED" if restart else "",
                self._block_bytes >> 20,
                "on" if self._put_armed else "off",
                link.n_paths,
                link.n_lanes,
                link.n_eps,
            )
            if restart and self._restart_cb is not None:
                try:
                    self._restart_cb()
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        "[ucx-chan] %s on_peer_restart callback failed: %r",
                        self._name,
                        exc,
                    )
            if self._gen > 1:
                lwd_logger.info(
                    "[ucx-chan] %s link REPLACED gen=%d peer_session=%016x",
                    self._name,
                    self._gen,
                    link.peer_session,
                )
        except Exception as exc:  # noqa: BLE001
            logger.error("[ucx-chan] %s adopt link failed: %r", self._name, exc)
            self._fail_all_pending(RuntimeError(f"adopt link failed: {exc}"))
        finally:
            link.adopted.set()

    # ------------------------------------------------------------------ #
    # Send path                                                          #
    # ------------------------------------------------------------------ #
    def _do_send(self, tag: int, addr: int, size: int, op: LwdUcxOp) -> None:
        link = self._link
        if link is None:
            raise RuntimeError("no link")
        if self._peer_max_msg and size > self._peer_max_msg:
            op._finish(
                error=RuntimeError(f"size {size} > peer max_msg {self._peer_max_msg}")
            )
            return
        blk = self._find_staging_block(addr, size)
        # Routing: a frame larger than the transport AM bound can ONLY
        # travel as RMA put (the peer's pre-posted receive buffer cannot
        # hold it -- an oversized AM kills the peer's QP). Every data
        # frame in this deployment is a hidden-state frame, so put
        # carries all data; AM carries control (doorbells/acks).
        if size > link.am_max:
            if not self._put_armed:
                op._finish(
                    error=RuntimeError(
                        f"frame {size} exceeds the AM bound {link.am_max} "
                        f"and the put path is not armed (no peer slots)"
                    )
                )
                return
            if blk is None:
                op._finish(
                    error=RuntimeError(
                        f"frame {size} needs the put path (AM bound "
                        f"{link.am_max}) but its source is not a "
                        f"registered staging block"
                    )
                )
                return
            self._put_send(link, tag, addr, size, op)
            return
        # eager: the staging block is already registered (UCT memh), so
        # am_zcopy is zero-copy; for send_bytes the buffer is unregistered,
        # so we go through am_bcopy (UCT copies it internally)
        if blk is not None:
            link.am_zcopy_send(tag, addr, size, blk.index, op)
        else:
            payload = _read_bytes(addr, size)
            link.am_bcopy_send(tag, payload, op)

    def _find_staging_block(self, addr: int, size: int) -> LwdUcxBlock | None:
        """Check if the addr falls inside a registered staging block (the
        caller used acquire_staging; a send from unregistered memory
        returns None and falls back to bcopy)."""
        link = self._link
        if link is None:
            return None
        for idx, base in link.block_addr.items():
            if base <= addr < base + self._block_bytes:
                return self._pool.blocks[idx]
        return None

    def _put_send(
        self, link: _Link, tag: int, addr: int, size: int, op: LwdUcxOp
    ) -> None:
        """Large frame: one-sided RDMA WRITE into the peer's slot, then a
        doorbell AM. Slot reuse is gated by the receiver's ACK."""
        blk = self._find_staging_block(addr, size)
        if blk is None:
            raise RuntimeError(
                f"put from unregistered addr {addr:#x}: large frames must "
                f"originate from an acquire_staging block"
            )
        # zero-copy fast path: the receiver pre-published this tag's
        # consumer buffer (register_target + TGT frame over the TCP
        # channel) -- put straight into the final destination; no slot is
        # consumed, so there is nothing to wait for or ACK
        target = link.peer_targets.get(tag)
        if target is not None:
            if not self._mr_targeted_used:
                self._mr_targeted_used = True
                logger.error(
                    "[ucx-mr] %s targeted put MR in use (tag=%d: the peer's "
                    "consumer buffer, zero-copy, no slot)",
                    self._name,
                    tag,
                )
            t_addr, t_rkey = target
            link.put_zcopy_send(
                tag,
                addr,
                size,
                blk.index,
                t_addr,
                t_rkey,
                op,
                spread=tag,
                targeted=True,
            )
            return
        slot = tag % link.peer_n_slots
        if slot not in self._mr_slots_used:
            self._mr_slots_used.add(slot)
            logger.error(
                "[ucx-mr] %s put slot MR %d/%d in use (tag=%d, peer slot MR)",
                self._name,
                slot + 1,
                link.peer_n_slots,
                tag,
            )
        t_wait0: float | None = None
        while (
            slot in self._slot_last
            and self._slot_acked.get(slot, -1) < self._slot_last[slot]
        ):
            if self._broken or self._stopped or self._link is not link:
                raise RuntimeError(f"put slot {slot} wait aborted (link changed)")
            if t_wait0 is None:
                t_wait0 = time.monotonic()
            if not link.progress():
                time.sleep(0.0002)
        if t_wait0 is not None:
            now = time.monotonic()
            self._mr_slot_wait_n += 1
            self._mr_slot_wait_s += now - t_wait0
            if now - t_wait0 > self._mr_slot_wait_max:
                self._mr_slot_wait_max = now - t_wait0
            # first event + every 100th + at most one line per minute with
            # new events: the aggregate stays readable over a whole run
            # (events between logs are invisible otherwise)
            if (
                self._mr_slot_wait_n == 1
                or self._mr_slot_wait_n % 100 == 0
                or now - self._mr_slot_wait_log_t >= 60.0
            ):
                self._mr_slot_wait_log_t = now
                logger.error(
                    "[ucx-mr] %s slot-wait: events=%d total=%.3fs max=%.1fms "
                    "mean=%.2fms (put blocked on an ACK-gated slot; "
                    "demand exceeds the current MR count)",
                    self._name,
                    self._mr_slot_wait_n,
                    self._mr_slot_wait_s,
                    self._mr_slot_wait_max * 1e3,
                    self._mr_slot_wait_s / self._mr_slot_wait_n * 1e3,
                )
            self._mr_pressure_tick(now)
        self._slot_last[slot] = tag
        # in-flight MRs = slots with a put the peer has not ACKed yet (one
        # un-ACKed frame max per slot); the peak is the answer to "max MRs
        # used at once" for the slot path
        inflight = sum(
            1
            for s, last in self._slot_last.items()
            if last > self._slot_acked.get(s, -1)
        )
        if inflight > self._mr_inflight_peak:
            self._mr_inflight_peak = inflight
            logger.error(
                "[ucx-mr] %s slot MRs in flight=%d/%d (new peak, tag=%d)",
                self._name,
                inflight,
                link.peer_n_slots,
                tag,
            )
        # stripe the frame across the ep set (UCP lane semantics: lane i
        # rides path i); the slot rotates the starting ep so concurrent
        # slots start on different QPs; the receiving side is
        # stripe-agnostic (doorbell reports the whole frame)
        link.put_zcopy_send(
            tag,
            addr,
            size,
            blk.index,
            link.peer_slot_addrs[slot],
            link.peer_slot_rkeys[slot],
            op,
            spread=slot,
            targeted=False,
        )

    # ------------------------------------------------------------------ #
    # Receive path (AM callback fired inside progress)                    #
    # ------------------------------------------------------------------ #
    def _on_am(self, tag: int, data: bytes) -> None:
        """Route one arriving AM by the tag's top bits: doorbell (62) or
        data (0). ACKs (61) arrive on the same handler; UHC3 routes them
        by the tag bits too. Fires on the IO thread inside progress."""
        if tag & _TAG_DOORBELL:
            db_tag, size, flags = _DB.unpack(data[: _DB.size])
            self._on_doorbell(db_tag, size, bool(flags & _DB_TARGETED))
            return
        if tag & _TAG_ACK:
            (ack_tag,) = _AKP.unpack(data[: _AKP.size])
            # the lease bucket must use the SEND-side modulo (the peer's slot
            # count), not our own pool size: with asymmetric configs (e.g.
            # edge n=1 / cloud n=4) self._n_blocks files ACKs into the wrong
            # bucket, the slot never releases and the sender dead-waits
            peer_n = (
                self._link.peer_n_slots
                if self._link is not None and self._link.peer_n_slots
                else self._n_blocks
            )
            slot = ack_tag % peer_n
            if ack_tag > self._slot_acked.get(slot, -1):
                self._slot_acked[slot] = ack_tag
            return
        self._deliver(tag & _TAG_USER_MAX, data)

    def _settle_targeted(self, tag: int, size: int) -> None:
        """Complete a pending recv_into whose consumer buffer the peer
        filled directly -- the data is already in place, so only the
        bookkeeping remains (no copy, no ACK, no slot)."""
        q = self._expects.get(tag)
        if not q:
            logger.error(
                "[ucx-chan] %s targeted doorbell tag=%d size=%d with no "
                "pending recv (dropped: link restart or protocol error)",
                self._name,
                tag,
                size,
            )
            return
        op = q.popleft()
        if not q:
            del self._expects[tag]
            if not self._expects:
                self._expects_t0 = 0.0
        if not op._into_addr:
            op._finish(
                error=RuntimeError(f"targeted delivery to a non-recv_into op tag={tag}")
            )
            return
        op._finish(size=size)

    def _on_doorbell(self, tag: int, size: int, targeted: bool = False) -> None:
        """Doorbell: the data has landed. ``targeted`` means the peer
        wrote straight into OUR pre-published consumer buffer (zero
        copy -- the pending recv_into op is already satisfied); the slot
        path copies out of the pool block and ACKs."""
        if targeted:
            self._settle_targeted(tag, size)
            return
        try:
            if size > self._block_bytes:
                raise ConnectionError(
                    f"doorbell size {size} > block {self._block_bytes} on {self._name}"
                )
            slot = self._pool.blocks[tag % self._n_blocks]
            view = memoryview(slot.buf)[:size]
            q = self._expects.get(tag)
            if q:
                # steady state: a recv is waiting -- hand the slot VIEW
                # straight to the consumer (zero host copies; the H2D
                # reads directly from the pool block). The ACK is
                # deferred until the last reference to the view dies
                # (the future's keepalive), i.e. the device is done
                op = q.popleft()
                if not q:
                    del self._expects[tag]
                if not self._expects:
                    self._expects_t0 = 0.0
                # the view rides to the consumer (op.data -> the future's
                # keepalive); its release (weakref finalizer, fired on
                # the last reference dying) queues the slot's ACK for
                # the IO loop -- UCP's pre-posted-buffer lifecycle
                fin = weakref.finalize(view, self._ack_todo.append, (self._gen, tag))
                fin.atexit = False
                self._settle(op, view)
                return  # ACK rides the view release
            # rare path: no consumer yet -- materialize bytes (the early
            # queue must not pin slots) and ACK immediately
            self._deliver(tag, bytes(view))
        except Exception as exc:  # noqa: BLE001
            self._broken = True
            self._fail_all_pending(exc)
            return
        finally:
            if not self._broken:
                self._send_ack(tag)

    def _send_ack(self, tag: int) -> None:
        link = self._link
        if link is None:
            return
        buf = bytearray(_AKP.size)
        _AKP.pack_into(buf, 0, tag)
        link.am_bcopy_send(tag | _TAG_ACK, bytes(buf), None)

    def _send_doorbell(self, tag: int, size: int, targeted: bool = False) -> None:
        link = self._link
        if link is None:
            return
        buf = bytearray(_DB.size)
        _DB.pack_into(buf, 0, tag, size, _DB_TARGETED if targeted else 0)
        link.am_bcopy_send(tag | _TAG_DOORBELL, bytes(buf), None)

    def _do_recv(self, tag: int, op: LwdUcxOp) -> None:
        q = self._early.get(tag)
        if q:
            data = q.popleft()
            self._early_count -= 1
            if not q:
                del self._early[tag]
            self._settle(op, data)
            return
        if not self._expects:
            self._expects_t0 = time.monotonic()
        self._expects.setdefault(tag, deque()).append(op)
        # zero-copy delivery: publish the consumer buffer to the peer so
        # its next put for this tag lands directly in the final
        # destination (publish is best-effort -- until the frame arrives
        # the sender keeps using slot delivery)
        if op._into_addr:
            link = self._link
            if link is not None and link.tcp_fd is not None:
                with contextlib.suppress(Exception):
                    link.publish_target(tag, op._into_addr, op._into_cap)

    def _deliver(self, tag: int, data: bytes) -> None:
        q = self._expects.get(tag)
        if q:
            op = q.popleft()
            if not q:
                del self._expects[tag]
            self._settle(op, data)
            if not self._expects:
                self._expects_t0 = 0.0
            return
        if self._early_count >= self._early_max:
            old_tag = next(t for t, dq in self._early.items() if dq)
            logger.warning(
                "[ucx-chan] %s early store full (%d): drop tag=%d",
                self._name,
                self._early_max,
                old_tag,
            )
            dq = self._early[old_tag]
            dq.popleft()
            self._early_count -= 1
            if not dq:
                del self._early[old_tag]
        self._early.setdefault(tag, deque()).append(data)
        self._early_count += 1

    def _settle(self, op: LwdUcxOp, data: bytes | memoryview) -> None:
        if op._into_addr:
            if len(data) > op._into_cap:
                op._finish(
                    error=RuntimeError(f"recv_into cap {op._into_cap} < {len(data)}B")
                )
                return
            # ctypes.memmove takes no memoryview source; from_buffer gives
            # it an addressable zero-copy view over the slot
            buf = (ctypes.c_char * len(data)).from_buffer(data)
            ctypes.memmove(op._into_addr, buf, len(data))
            op._finish(size=len(data))
            return
        op._finish(data=data)

    # ------------------------------------------------------------------ #
    # Broken-link cleanup                                                #
    # ------------------------------------------------------------------ #
    def _fail_all_pending(self, error: BaseException) -> None:
        self._broken = True
        for q in self._expects.values():
            for op in q:
                with contextlib.suppress(Exception):
                    op._finish(error=error)
        self._expects.clear()
        self._expects_t0 = 0.0
        self._early.clear()
        self._early_count = 0
        self._slot_last.clear()
        self._slot_acked.clear()
        self._broken_event.set()
        logger.error(
            "[ucx-chan] %s broken (%s): %r",
            self._name,
            "auto-reconnecting" if self._role == "connect" else "waiting for peer",
            error,
        )
        cb = self._broken_cb
        if cb is not None:
            try:
                cb(error)
            except Exception:  # noqa: BLE001
                logger.exception("[ucx-chan] %s on_broken cb error", self._name)


def _check_tag(tag: int) -> None:
    if not 0 <= tag <= _TAG_USER_MAX:
        raise ValueError(
            f"tag {tag} out of range [0, 2^61): top bits reserved (doorbell/ACK)"
        )


def _read_bytes(addr: int, size: int) -> bytes:
    return ctypes.string_at(addr, size)


# --------------------------------------------------------------------- #
# _Link: UctLink + handshake state + send wrappers                        #
# --------------------------------------------------------------------- #
class _Link:
    """One UHC3 link: a UctLink plus the peer caps and the AM receive
    wiring. Owned by the channel's IO thread after adopt."""

    def __init__(self, ch: LwdUcxChannel) -> None:
        # dev_name empty -> auto-discover (the first rc_verbs resource
        # on the host, exactly how the UCP path never needed the caller
        # to name a device)
        dev = ch._dev_name
        self.adopted = threading.Event()
        self.peer_session = 0
        self.peer_max_msg = 0
        self.peer_am_max: int | None = None  # set by the handshake
        # pre-published receive targets: tag -> (remote addr, rkey u64),
        # filled by THIS side's target reader from the peer's TGT frames
        self.peer_targets: dict[int, tuple[int, int]] = {}
        self.peer_n_slots = 0
        self.peer_slot_addrs: list[int] = []
        self.peer_slot_rkeys: list[int] = []
        self.tcp_fd: int | None = None
        # the AM receive callback: fires inside progress, routes to the
        # channel's _on_am
        self._ch = ch
        # QoS: inject IB_TRAFFIC_CLASS / IB_SL into the iface config,
        # same keys the UCP path used (UCP did it in
        # ucp_apply_uct_config_list before every iface_open)
        qos = {}
        if ch._cfg_traffic_class is not None:
            qos["IB_TRAFFIC_CLASS"] = str(int(ch._cfg_traffic_class))
        if ch._cfg_sl is not None:
            qos["IB_SL"] = str(int(ch._cfg_sl))
        self._link = UctLink(
            dev,
            ch._tl_name,
            err_cb=self._err_cb,
            am_cb=self._am_cb,
            am_arg=id(self),
            qos=qos if qos else None,
        )
        # the UHC3 handshake body: our UCT addresses first (the peer
        # parses the 12-byte length prefix to split it off and call
        # connect_to_ep), then the per-slot caps table, then the MTU
        # fuse trailer (our actual wire packet size)
        self.caps_blob = (
            self._link.pack_addresses()
            + self._link.register_blocks(ch._pool.blocks)
            # MTU fuse: the peer compares this against its own path MTU
            # and warns at handshake time -- a mismatch is a big-frame
            # one-direction blackhole otherwise
            + pack_caps_mtu(self._link.put_align_mtu)
        )
        self.caps_n_slots = len(ch._pool.blocks)
        # [ucx-mr] baseline: every new link re-registers the whole pool
        # (pool MRs = blocks) and target MRs restart from zero
        ch._mr_pool_n = len(ch._pool.blocks)
        if ch._mr_pool_n > ch._mr_total_peak:
            ch._mr_total_peak = ch._mr_pool_n
        logger.error(
            "[ucx-mr] %s link up: %d pool MRs x %d B registered (target MRs "
            "start at 0)",
            ch._name,
            ch._mr_pool_n,
            ch._block_bytes,
        )
        self._pack_closures: list[Any] = []

    @property
    def block_addr(self) -> dict[int, int]:
        """Registered staging-block registry {index: base address},
        delegated to the UctLink (the first send after link-up crashed
        reading it off the wrapper: AttributeError '_Link' object has no
        attribute 'block_addr')."""
        return self._link.block_addr

    @property
    def am_max(self) -> int:
        """Hard AM frame payload bound: min of our own and the PEER's
        iface bound (exchanged in the UHC3 hello). rc_verbs declares
        am.max_zcopy == am.max_bcopy == seg_size - am header
        (rc_iface.c:241-243): an AM SEND (8-byte tag header + payload)
        must fit the RECEIVER's pre-posted receive buffer or it completes
        with 'local length error' and kills the receiver's QP -- and its
        process (the mlx5 fatal seen on the cloud). The peer exchange
        guards against asymmetric seg_size configs; the 8-byte tag header
        is subtracted here."""
        local = max(0, self._link.am_max_bcopy - 8)
        peer = self.peer_am_max
        return local if peer is None else min(local, peer)

    @property
    def n_eps(self) -> int:
        """Connected ep count (UCP lane semantics), after peer
        negotiation; put stripes spread across these eps."""
        return self._link.n_eps_eff

    @property
    def n_lanes(self) -> int:
        """Lane count = min(UCX_MAX_RNDV_LANES, dev_num_paths)."""
        return self._link.n_lanes

    @property
    def n_paths(self) -> int:
        """Network path diversity (UCX_IB_NUM_PATHS / dev_num_paths)."""
        return self._link.n_paths

    def publish_target(self, tag: int, addr: int, cap: int) -> bool:
        """Register the consumer buffer and frame (tag, addr, rkey) to
        the peer over the persistent data_port TCP. The peer then
        put_zcopy's directly into this buffer -- zero-copy delivery, no
        slot consumed. Returns False when registration or the TCP send
        fails (the sender falls back to slot delivery for this tag)."""
        if self.tcp_fd is None:
            return False
        try:
            # [ucx-mr] diagnostics: detect a NEW registration (cached
            # (addr, length) hits return without growing the table)
            n0 = len(self._link._target_regs)
            rkey = self._link.register_target(addr, cap)
            if rkey is None:
                return False
            n1 = len(self._link._target_regs)
            ch = self._ch
            if n1 > n0:
                if n1 > ch._mr_target_peak:
                    ch._mr_target_peak = n1
                if n1 + ch._mr_pool_n > ch._mr_total_peak:
                    ch._mr_total_peak = n1 + ch._mr_pool_n
                logger.error(
                    "[ucx-mr] %s target MR registered %#x+%d B: target=%d "
                    "pool=%d total=%d (channel peak total=%d)",
                    self._name,
                    addr,
                    cap,
                    n1,
                    ch._mr_pool_n,
                    n1 + ch._mr_pool_n,
                    ch._mr_total_peak,
                )
            _sock.c_send_bytes(self.tcp_fd, _tgt_pack(tag, addr, rkey))
            return True
        except OSError:
            lwd_logger.warning(
                "[ucx-chan][tgt] %s publish tag=%d addr=%#x over TCP "
                "failed (sender falls back to slot)",
                self._name,
                tag,
                addr,
            )
            return False

    def add_peer_target(self, tag: int, addr: int, rkey_blob: bytes) -> None:
        """Store one peer-published target (target reader thread). The
        rkey blob is unpacked with our component; the bundle stays alive
        on the UctLink for the link's lifetime."""
        self.peer_targets[tag] = (addr, self._link.unpack_rkey(rkey_blob))

    # AM receive: parse the 8-byte tag header, route by tag bits
    def _am_cb(self, arg, data, length, flags):  # noqa: ANN001
        if length < 8:
            logger.error("[ucx-chan] AM too short (%d bytes), dropping", length)
            return _UCS_OK
        buf = ctypes.string_at(data, length)
        (tag,) = struct.unpack_from("!Q", buf, 0)
        payload = buf[8:]
        ch = self._ch
        try:
            ch._on_am(tag, payload)
        except Exception:  # noqa: BLE001
            logger.exception("[ucx-chan] AM dispatch error tag=%#x", tag)
        return _UCS_OK

    def _err_cb(self, arg, ep, status):  # noqa: ANN001
        self._ch._on_ep_error(int(status))
        return 0

    def connect_peer(self, caps: bytes) -> None:
        """Connect the UCT eps using the peer's exchanged addresses. The
        addresses blob (dev + iface + one ep per path) is the FIRST part
        of the handshake body, before the per-slot caps table; its exact
        length comes from the blob's own length prefix."""
        if len(caps) < _ADDR_HDR_MIN:
            raise ConnectionError("handshake body too short")
        self._link.connect(caps[: addrs_blob_len(caps)])

    def set_peer_caps(self, n_slots: int, caps: bytes) -> None:
        """Parse the peer's per-slot caps: (addr u64, rkey_len u32,
        rkey blob) per slot, appended AFTER the addresses blob. Each rkey
        blob is unpacked with our component into the u64 value put_zcopy
        takes (the bundle stays alive on the UctLink)."""
        self.peer_n_slots = n_slots
        # find where the caps table starts (after the addresses blob)
        if len(caps) < _ADDR_HDR_MIN:
            self.peer_slot_addrs = []
            self.peer_slot_rkeys = []
            return
        off = addrs_blob_len(caps)
        addrs: list[int] = []
        rkeys: list[int] = []
        for _ in range(n_slots):
            if off + 12 > len(caps):
                break
            addr, rkey_len = struct.unpack_from("!QI", caps, off)
            off += 12
            rkey_blob = caps[off : off + rkey_len]
            off += rkey_len
            addrs.append(addr)
            rkeys.append(self._link.unpack_rkey(rkey_blob))
        self.peer_slot_addrs = addrs
        self.peer_slot_rkeys = rkeys
        # MTU fuse: everything above says where data lands; the trailing
        # u32 is the peer's actual wire packet size. A mismatch means the
        # larger side's RoCE frames are silently dropped by the smaller
        # side's NIC (Ethernet has no fragmentation) -- handshake, small
        # AMs and doorbells all pass, only big puts blackhole.
        peer_mtu = parse_caps_mtu(caps, off)
        if peer_mtu is not None and peer_mtu != self._link.put_align_mtu:
            lwd_logger.error(
                "[ucx-chan] %s: path MTU mismatch local=%d peer=%d -- "
                "the larger side's RDMA frames are silently dropped by "
                "the smaller NIC (big-frame one-direction blackhole); "
                "align the NIC/switch MTU configuration on both ends",
                self._ch._name,
                self._link.put_align_mtu,
                peer_mtu,
            )

    # ------------------------------------------------------------------ #
    # Send wrappers (IO thread only)                                      #
    # ------------------------------------------------------------------ #
    def am_bcopy_send(self, tag: int, payload: bytes, op: LwdUcxOp | None) -> None:
        """Small control/eager message: bcopy (UCT copies it; the caller
        buffer needs no registration). The op completes when UCT reports
        the bcopy done -- for rc_verbs, am_bcopy returns the number of
        bytes sent (already copied), so completion is immediate."""
        self._link.am_bcopy(tag, payload)
        if op is not None:
            op._finish(size=len(payload))

    def am_zcopy_send(
        self, tag: int, addr: int, size: int, blk_index: int, op: LwdUcxOp
    ) -> None:
        """Eager frame from a registered block: zero-copy AM. The op
        completes on the zcopy completion (fires inside progress)."""

        def _done() -> None:
            op._finish(size=size)

        self._link.am_zcopy(tag, addr, size, blk_index, _done)

    def put_zcopy_send(
        self,
        tag: int,
        addr: int,
        size: int,
        blk_index: int,
        remote_addr: int,
        rkey: int,
        op: LwdUcxOp,
        spread: int = 0,
        targeted: bool = False,
    ) -> None:
        """Large frame: RDMA WRITE into the peer's slot (or its
        pre-published consumer buffer when ``targeted``), striped across
        the link's ep set (lane i rides path i). The op completes when
        every stripe slice has landed, and the doorbell is sent then."""
        ch = self._ch

        def _done() -> None:
            ch._send_doorbell(tag, size, targeted)
            op._finish(size=size)

        self._link.put_zcopy_striped(
            addr, size, blk_index, remote_addr, rkey, _done, spread
        )

    def progress(self) -> int:
        return self._link.progress()

    def close(self) -> None:
        if self.tcp_fd is not None:
            with contextlib.suppress(Exception):
                _sock.c_close(self.tcp_fd)
            self.tcp_fd = None
        self._link.close()


# --------------------------------------------------------------------- #
# Listener (raw TCP accept + token routing, UHC1 shape preserved)         #
# --------------------------------------------------------------------- #
class LwdUcxListener:
    """One TCP listener on data_port that hands connections to several
    LwdUcxChannels by UHC3 handshake token.

    Only the accept/handshake entry is shared; every channel keeps its
    own UCT ep, IO thread and block pool. The connection handed to a
    channel stays open for that channel's lifetime (keepalive), serving
    as the liveness channel alongside the RoCE data path.
    """

    def __init__(self, host: str, port: int) -> None:
        self._host = host
        self.port = int(port)
        self._fd: int | None = _sock.c_open()
        self._stopped = False
        self._thread: threading.Thread | None = None
        self._routes: dict[int, LwdUcxChannel] = {}
        self._lock = threading.Lock()
        self._traffic_class: int | None = None
        _sock.c_setsockopt_int(
            self._fd,
            _sock._SOL_SOCKET,
            _sock._SO_REUSEADDR,
            1,
            what="SO_REUSEADDR",
        )
        _sock.c_bind(self._fd, host, self.port)
        _sock.c_listen(self._fd, 16)
        lwd_logger.info(
            "[LWD] data-plane listener bound addr=%s port=%d reason=dp-startup",
            self._host,
            self.port,
        )

    def set_traffic_class(self, traffic_class: int | None) -> None:
        """Mark the handshake listener's TOS (accepted connections inherit
        it). Called at channel-register time, before the accept loop
        starts; channels sharing one listener must share one tc."""
        if traffic_class is None or self._traffic_class is not None:
            return
        self._traffic_class = traffic_class
        fd = self._fd
        if fd is None:
            return
        _sock.c_set_tos(fd, int(traffic_class))

    def register(self, token: int, channel: LwdUcxChannel, *, name: str = "") -> None:
        self.set_traffic_class(channel._cfg_traffic_class)
        token = int(token)
        with self._lock:
            if token in self._routes:
                raise ValueError(
                    f"duplicate UHC3 token {token:#x} on listener "
                    f"{self._host}:{self.port} ({name})"
                )
            self._routes[token] = channel

    def unregister(self, token: int, channel: LwdUcxChannel) -> None:
        """Remove one channel's route without disturbing a replacement."""
        token = int(token)
        with self._lock:
            if self._routes.get(token) is channel:
                del self._routes[token]

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._accept_loop,
            name=f"ucx-chan-acc-{self.port}",
            daemon=True,
        )
        self._thread.start()
        logger.warning(
            "[ucx-chan] unified listener %s:%d tokens=%d %s",
            self._host,
            self.port,
            len(self._routes),
            [hex(t) for t in sorted(self._routes)],
        )

    def _accept_loop(self) -> None:
        srv_fd = self._fd
        if srv_fd is None:
            return
        while not self._stopped:
            try:
                fd, peer = _sock.c_accept(srv_fd)
            except OSError as exc:
                if self._stopped:
                    break
                logger.error(
                    "[ucx-chan] unified accept failed on %s:%d: %r",
                    self._host,
                    self.port,
                    exc,
                )
                time.sleep(0.2)
                continue
            threading.Thread(
                target=self._handshake,
                args=(fd, peer),
                name=f"ucx-chan-hs-{self.port}",
                daemon=True,
            ).start()

    def _handshake(self, fd: int, peer: str) -> None:
        owned = True
        try:
            _sock.c_set_sock_timeouts(fd, self._hs_timeout)
            hdr = _hs_recv_exact(fd, _HS_HEADER.size)
            _m, _s, token, _n, _c, _a = _hs_parse_header(hdr)
            with self._lock:
                ch = self._routes.get(token)
            if ch is None:
                logger.error(
                    "[ucx-chan] unknown token %#x from %s on %s:%d",
                    token,
                    peer,
                    self._host,
                    self.port,
                )
                return
            owned = False
            ch._accept_fd(fd, hdr, peer)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "[ucx-chan] handshake with %s failed on %s:%d: %r",
                peer,
                self._host,
                self.port,
                exc,
            )
        finally:
            if owned:
                with contextlib.suppress(Exception):
                    _sock.c_close(fd)

    @property
    def _hs_timeout(self) -> float:
        return 5.0

    def close(self) -> None:
        self._stopped = True
        if self._fd is not None:
            lwd_logger.info(
                "[LWD] data-plane listener unbind addr=%s port=%d "
                "reason=host-channels-shutdown",
                self._host,
                self.port,
            )
            with contextlib.suppress(Exception):
                _sock.c_close(self._fd)
            self._fd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
