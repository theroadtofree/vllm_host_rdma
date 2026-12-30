# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LWD control plane of one DP rank: a ROUTER/DEALER link plus its IO thread.

Each plane owns a ZMQ context and one IO thread, the only thread touching the
TCP socket. The engine thread hands outbound payloads over through a bounded
inproc PUSH/PULL pair (`LwdControlSender`); inbound events leave the IO thread
through `LwdControlListener` callbacks.

A full link holds outbound payloads on the IO thread until the peer reads
again, so the sender's queue fills and `send()` reports backpressure; the edge
treats a lost cloud the same way. Peer loss is not detected yet: the cloud
drops payloads to an edge whose connection is gone, with an error log, and the
plane never stops the engine on its own.
"""

import queue
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Empty as QueueEmpty
from queue import SimpleQueue
from typing import Protocol

import msgspec
import zmq

from vllm.config.lwd.topology import LwdConnectionId, LwdControlPlaneConfig
from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_control.lwd_comm.lwd_handshake import (
    LWD_SESSION_REVOKED_REASON,
    LwdCloudHandshake,
    LwdCloudHandshakeDecision,
    LwdEdgeHandshake,
    LwdHandshakeError,
)
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import (
    LWD_DYNAMIC_LINK_PROTOCOL_VERSION,
    LWD_LINK_PROTOCOL_VERSION,
    LwdFrameKind,
    LwdLinkAccept,
    LwdLinkHello,
    LwdLinkMessage,
    LwdLinkRegistration,
    LwdLinkReject,
    LwdPeer,
    LwdRunnerKind,
    lwd_decode_link_message,
    lwd_decode_peer,
    lwd_edge_identity,
    lwd_encode_link_message,
    lwd_encode_peer,
)
from vllm.v1.lwd_control.lwd_comm.lwd_transport import (
    LwdCloudTransport,
    LwdControlTransport,
    LwdEdgeTransport,
    LwdPeerUnreachableError,
)
from vllm.v1.lwd_observability import lwd_observability

# Upper bound of IO thread latency for hello retries and shutdown.
_LWD_IO_POLL_TICK_MS = 100

# Elastic partial start (cloud side): once the FIRST cloud accepted the
# handshake, the remaining planned clouds get this grace window to show
# up, then the edge proceeds with the accepted subset (the yaml may plan
# more clouds than are launched). The first-accept window stays the long
# ``handshake_timeout_s`` — a co-started cloud needs its whole model load
# before it can accept. A missing cloud keeps receiving periodic HELLOs
# and is adopted by the engine at runtime when it finally accepts
# (the edge engine's params handler); zero accepts still fails fast.
_LWD_STRAGGLER_GRACE_S = 60.0
_LWD_STRAGGLER_POLL_S = 0.1
_LWD_STARTUP_TIMEOUT_S = 30.0
_LWD_SHUTDOWN_JOIN_TIMEOUT_S = 5.0
# The inproc pipe capacity is SNDHWM + RCVHWM, so the IO side stays minimal
# and the sender's queue limit alone bounds the outbound queue.
_LWD_OUTBOUND_RCVHWM = 1
# A fixed name is safe: inproc endpoints are scoped to the plane's own context.
_LWD_OUTBOUND_PATH = "inproc://lwd-ctrl-out"


class LwdPeerNotRegisteredError(RuntimeError):
    """The peer has not completed the handshake, or the plane has stopped."""


class LwdControlPlaneStartupError(RuntimeError):
    """The control link could not be opened (e.g. the port is in use)."""


class LwdControlListener(Protocol):
    """Callbacks run on the IO thread; they must neither block nor raise."""

    def on_peer_up(
        self,
        peer: LwdPeer,
        *,
        session_id: str,
        boot_id: str,
    ) -> None:
        """`peer` is registered; sending to it is now allowed.

        The generation pair arrives with the registration: `session_id`
        is the edge engine process's own generation (read from its spec),
        `boot_id` the registered cloud's (from the wire: the hello for a
        cloud, the accept for an edge)."""

    def on_message(self, peer: LwdPeer, payload: bytes) -> None:
        """A business payload from `peer`, in the order it was sent."""

    def on_fatal(self, reason: str) -> None:
        """The IO thread crashed; the plane has stopped."""

    def on_tick(self) -> None:
        """One IO loop pass completed (~``_LWD_IO_POLL_TICK_MS`` cadence).
        A periodic poll point for engine hooks; must neither block nor
        raise."""


@dataclass(frozen=True, kw_only=True)
class LwdControlPlaneSpec:
    """Identity and config of one DP rank's control plane.

    Usually built from `LwdConfig` by `lwd_create_control_plane`.
    """

    instance_id: int | str
    """This engine's static integer id or dynamic instance name."""
    dp_rank: int
    """`ParallelConfig.data_parallel_index`. Not `data_parallel_rank`, which
    non-MoE engine processes reset to 0."""
    dp_size: int
    """Global DP size. Read it before non-MoE engine processes reset
    `ParallelConfig.data_parallel_size` to 1."""
    config: LwdControlPlaneConfig = field(default_factory=LwdControlPlaneConfig)
    runner_kind: LwdRunnerKind = "v1"
    mixed_structured_output: bool = False
    config_hash: str = ""
    """sha256 of this engine's model config.json, advertised in every
    hello/accept so both sides can refuse a different model."""
    ctrl_tos: int | None = None
    """IP TOS byte of this plane's control links, derived from the
    topology's ``qos.ctrl_plane.dscp`` (``dscp << 2``) when the spec is
    built. None leaves the links unmarked. Carried on the spec, never
    read from the vLLM config global at socket-open time: control
    sockets open outside every ``set_current_vllm_config`` context,
    where that global is always None."""

    def __post_init__(self) -> None:
        if isinstance(self.instance_id, int) and self.instance_id < 0:
            raise ValueError(f"[LWD] instance_id {self.instance_id} must be >= 0")
        if isinstance(self.instance_id, str) and not self.instance_id:
            raise ValueError("[LWD] dynamic instance name must not be empty")
        if not 0 <= self.dp_rank < self.dp_size:
            raise ValueError(f"[LWD] dp_rank {self.dp_rank} not in [0, {self.dp_size})")
        if self.ctrl_tos is not None and not 0 <= self.ctrl_tos <= 255:
            raise ValueError(
                f"[LWD] ctrl_tos {self.ctrl_tos} not in [0, 255]: a TOS is "
                "one byte, and the YAML dscp is masked to 6 bits at "
                "derivation"
            )


@dataclass(frozen=True, kw_only=True)
class LwdCloudControlPlaneSpec(LwdControlPlaneSpec):
    bind_endpoint: str
    """Endpoint the cloud listens on, e.g. "tcp://0.0.0.0:5550"."""
    expected_edge_ids: tuple[int | str, ...] = ()
    """Static allowlist; named clouds instead require explicit PREPARE sessions."""
    boot_id: str = ""
    """This cloud engine process's generation, wired in by the engine;
    stamped into every accept."""


@dataclass(frozen=True, kw_only=True)
class LwdEdgeControlPlaneSpec(LwdControlPlaneSpec):
    cloud_endpoints: tuple[str, ...]
    """Cloud DP endpoints, ordered by their parallel `connection_ids`."""
    connection_ids: tuple[LwdConnectionId, ...] = ()
    cloud_dp_sizes: tuple[int, ...] = ()
    """DP size of each remote cloud, not the total number of connections."""
    runtime_links: bool = False
    """The plan membership runtime admits cloud links after startup."""
    session_id: str = ""
    """This edge engine process's generation, wired in by the engine;
    carried in every hello."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            not self.cloud_endpoints
            and not isinstance(self.instance_id, str)
            and not self.runtime_links
        ):
            raise ValueError("[LWD] static edge control plane needs a cloud endpoint")
        if not self.connection_ids:
            object.__setattr__(
                self,
                "connection_ids",
                tuple(
                    LwdConnectionId(self.instance_id, 0, dp_idx)
                    for dp_idx in range(len(self.cloud_endpoints))
                ),
            )
        if not self.cloud_dp_sizes:
            object.__setattr__(
                self,
                "cloud_dp_sizes",
                (len(self.cloud_endpoints),) * len(self.cloud_endpoints),
            )
        if not (
            len(self.cloud_endpoints)
            == len(self.connection_ids)
            == len(self.cloud_dp_sizes)
        ):
            raise ValueError("[LWD] cloud endpoint identity/size arrays must align")
        if self.dp_rank != 0:
            raise ValueError(
                f"[LWD] one edge process serves every DP connection; its "
                f"dp_rank is 0, got {self.dp_rank}"
            )


class _LwdRegisteredPeers:
    """Peers that completed the handshake; shared by the IO and engine threads.

    Copy-on-write: written on handshakes and shutdown, read on every send.
    Writers swap in a new frozenset; readers take the reference without a
    lock, since reading a reference is atomic.
    """

    def __init__(self) -> None:
        # Serializes writers only: shutdown may race a still-running IO thread.
        self._write_lock = threading.Lock()
        self._peers: frozenset[LwdPeer] = frozenset()

    def add(self, peer: LwdPeer) -> None:
        with self._write_lock:
            self._peers = self._peers | {peer}

    def discard(self, peer: LwdPeer) -> None:
        with self._write_lock:
            self._peers = self._peers - {peer}

    def clear(self) -> None:
        with self._write_lock:
            self._peers = frozenset()

    def __contains__(self, peer: object) -> bool:
        return peer in self._peers


class LwdControlSender:
    """Engine-side handle for outbound payloads, bound to its creating thread."""

    def __init__(
        self,
        ctx: zmq.Context,
        outbound_path: str,
        send_queue_max: int,
        registered_peers: _LwdRegisteredPeers,
    ) -> None:
        self._registered_peers = registered_peers
        self._owner_thread = threading.get_ident()
        sock = ctx.socket(zmq.PUSH)
        sock.setsockopt(zmq.SNDHWM, send_queue_max)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(outbound_path)
        self._socket: zmq.Socket | None = sock

    def send(self, peer: LwdPeer, payload: bytes) -> bool:
        """Queue `payload` for `peer` without blocking.

        Returns:
            False when the outbound queue is full: a peer that stopped
            reading backed up the link, or the edge lost its cloud. Retrying
            or dropping is the caller's decision.

        Raises:
            LwdPeerNotRegisteredError: `peer` is not registered, or the
                plane has stopped.

        """
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("LwdControlSender used outside its owner thread")
        if self._socket is None:
            raise LwdPeerNotRegisteredError("[LWD] the control plane has stopped")
        if peer not in self._registered_peers:
            raise LwdPeerNotRegisteredError(
                f"[LWD] {peer} has not completed the handshake"
            )
        try:
            self._socket.send_multipart((lwd_encode_peer(peer), payload), zmq.NOBLOCK)
        except zmq.Again:
            return False
        return True

    def close(self) -> None:
        if self._socket is None:
            return
        self._socket.close(linger=0)
        self._socket = None


@dataclass(frozen=True)
class _LwdPendingLink:
    """One queued runtime link addition for the IO thread."""

    endpoint: str
    connection_id: LwdConnectionId
    cloud_dp_size: int
    done: threading.Event | None
    registration: LwdLinkRegistration | None = None
    on_session_revoked: Callable[[], None] | None = None


@dataclass(frozen=True)
class _LwdPendingRemoval:
    connection_id: LwdConnectionId
    done: threading.Event | None


class LwdControlPlane(ABC):
    """Common IO thread, framing, outbound queue and shutdown.

    Subclasses provide the transport, the handshake and peer resolution of
    their role.
    """

    _ROLE: str

    def __init__(self, spec: LwdControlPlaneSpec, endpoint: str) -> None:
        self.spec = spec
        self.endpoint = endpoint
        self._label = (
            f"role={self._ROLE} instance={spec.instance_id} "
            f"dp{spec.dp_rank}/{spec.dp_size}"
        )
        self._ctx = zmq.Context()
        self._registered_peers = _LwdRegisteredPeers()
        self._opened = threading.Event()
        self._stop = threading.Event()
        self._startup_error: Exception | None = None
        self._listener: LwdControlListener | None = None
        self._thread: threading.Thread | None = None
        self._sender: LwdControlSender | None = None
        self._is_shut_down = False
        # IO thread only. Each peer has an independent bounded FIFO. A full
        # FIFO rejects only that peer's next payload; other peers continue to
        # drain from the shared inproc socket and inbound IO stays live.
        self._num_dropped: dict[LwdPeer, int] = {}
        self._num_overflow_dropped: dict[LwdPeer, int] = {}
        # Per-identity count of payloads dropped for an unregistered sender;
        # gates the black-hole error log in _handle_payload.
        self._num_unregistered_dropped: dict[bytes, int] = {}
        self._held: dict[LwdPeer, deque[bytes]] = {}
        self._priority_held: dict[LwdPeer, deque[bytes]] = {}
        self._async_outbound: queue.Queue[tuple[LwdPeer, bytes, bool]] = queue.Queue(
            maxsize=spec.config.send_queue_max
        )
        self._liveness_tick: Callable[[], None] | None = None
        self._held_since: dict[LwdPeer, float] = {}

    def send_async(
        self, peer: LwdPeer, payload: bytes, *, liveness: bool = False
    ) -> bool:
        """Thread-safe bounded handoff; only the IO thread touches ZMQ."""
        try:
            self._async_outbound.put_nowait((peer, payload, liveness))
            return True
        except queue.Full:
            return False

    def set_liveness_tick(self, callback: Callable[[], None] | None) -> None:
        self._liveness_tick = callback

    def start(self, listener: LwdControlListener) -> LwdControlSender:
        """Open the link on a new IO thread and return the outbound handle.

        Raises:
            LwdControlPlaneStartupError: The link could not be opened.

        """
        if self._thread is not None:
            raise RuntimeError("LWD control plane already started")
        self._listener = listener
        self._thread = threading.Thread(
            target=self._run_io_thread,
            name=f"lwd-ctrl-io-{self._ROLE}-dp{self.spec.dp_rank}",
            daemon=True,
        )
        self._thread.start()
        if not self._opened.wait(_LWD_STARTUP_TIMEOUT_S):
            self.shutdown()
            raise LwdControlPlaneStartupError(
                f"IO thread did not start within {_LWD_STARTUP_TIMEOUT_S}s"
            )
        if self._startup_error is not None:
            error = self._startup_error
            self.shutdown()
            raise LwdControlPlaneStartupError(
                f"cannot open control link {self.endpoint}: {error}"
            ) from error
        # The PULL end is bound before `_opened`, so EAGAIN on the sender can
        # only mean backpressure, never "no receiver yet".
        self._sender = LwdControlSender(
            self._ctx,
            _LWD_OUTBOUND_PATH,
            self.spec.config.send_queue_max,
            self._registered_peers,
        )
        return self._sender

    def shutdown(self, join_timeout_s: float = _LWD_SHUTDOWN_JOIN_TIMEOUT_S) -> None:
        """Idempotent; queued outbound payloads are discarded.

        Must run on the thread that called `start()`, which owns the sender.
        """
        if self._is_shut_down:
            return
        self._is_shut_down = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(join_timeout_s)
        self._registered_peers.clear()
        if self._sender is not None:
            self._sender.close()
        if self._thread is not None and self._thread.is_alive():
            lwd_logger.error(
                "[LWD][control-plane] %s: IO thread still alive after %.1fs; "
                "destroying its context",
                self._label,
                join_timeout_s,
            )
            self._ctx.destroy(linger=0)
            return
        self._ctx.term()
        lwd_logger.info("[LWD][control-plane] %s shut down", self._label)

    # ---------------------------------------------------------------- IO thread

    def _run_io_thread(self) -> None:
        try:
            transport, outbound = self._open_sockets()
        except Exception as e:
            self._startup_error = e
            self._opened.set()
            return
        self._opened.set()
        lwd_logger.info("[LWD][control-plane] %s opened %s", self._label, self.endpoint)
        try:
            self._io_loop(transport, outbound)
        except Exception as e:
            lwd_logger.exception(
                "[LWD][control-plane] %s: IO thread crashed", self._label
            )
            self._on_io_crash(f"IO thread crashed: {e!r}")
        finally:
            transport.close()
            outbound.close(linger=0)

    def _open_sockets(self) -> tuple[LwdControlTransport, zmq.Socket]:
        outbound = self._ctx.socket(zmq.PULL)
        try:
            outbound.setsockopt(zmq.RCVHWM, _LWD_OUTBOUND_RCVHWM)
            outbound.setsockopt(zmq.LINGER, 0)
            outbound.bind(_LWD_OUTBOUND_PATH)
            transport = self._create_transport()
            transport.open(self._ctx, self.spec.ctrl_tos)
        except Exception:
            outbound.close(linger=0)
            raise
        tos = self.spec.ctrl_tos
        lwd_logger.info(
            "[LWD][qos] %s ctrl_plane links %s",
            self._label,
            "unmarked"
            if tos is None
            else f"marked tos={tos} (dscp={tos >> 2} ecn={tos & 3})",
        )
        return transport, outbound

    def _io_loop(self, transport: LwdControlTransport, outbound: zmq.Socket) -> None:
        poller = zmq.Poller()
        for socket in transport.sockets:
            poller.register(socket, zmq.POLLIN)
        poller.register(outbound, zmq.POLLIN)
        while not self._stop.is_set():
            poller.poll(_LWD_IO_POLL_TICK_MS)
            # Flush the engine's queue before dispatching inbound frames:
            # dispatch wakes the engine, whose Python then competes with this
            # thread for the GIL one zmq call at a time, and a burst queued
            # during the poll would wait behind that.
            self._drain_async_outbound()
            self._drain_outbound(transport, outbound)
            self._drain_inbound(transport)
            if self._stop.is_set():
                return
            self._drain_pending(transport, poller)
            self._on_tick(transport, time.monotonic())
            # The engine-side periodic poll point: after the plane-role
            # tick, so a role hook never runs behind the listener hook.
            assert self._listener is not None
            self._listener.on_tick()
            tick = self._liveness_tick
            if tick is not None:
                tick()
            if lwd_observability.enabled:
                lwd_observability.heartbeat("control_io", state="poll")

    def _drain_inbound(self, transport: LwdControlTransport) -> None:
        for frame in transport.recv_all():
            if frame.kind is LwdFrameKind.LINK:
                identity = (
                    frame.identity if frame.link is None else str(frame.link).encode()
                )
                self._handle_link_frame(transport, identity, frame.body)
            else:
                self._handle_payload(frame.identity, frame.body, frame.link)
            if self._stop.is_set():
                return

    def _handle_link_frame(
        self, transport: LwdControlTransport, identity: bytes | None, body: bytes
    ) -> None:
        try:
            msg = lwd_decode_link_message(body)
        except (msgspec.DecodeError, msgspec.ValidationError) as e:
            lwd_logger.error(
                "[LWD][control-plane] %s: dropped malformed link frame from %r: %s",
                self._label,
                identity,
                e,
            )
            return
        self._on_link_message(transport, identity, msg)

    def _handle_payload(
        self, identity: bytes | None, payload: bytes, link: int | None = None
    ) -> None:
        # The edge names its links by index; the cloud keeps routing
        # identities. One convention per role keeps _inbound_peer simple.
        peer = self._inbound_peer(identity if link is None else str(link).encode())
        if peer is None:
            # Error level with a counter gate: this drop is a BLACK HOLE for
            # the peer's whole traffic (an unregistered identity -- typically
            # a revoked session whose HELLO retries stopped) and error-only
            # deployments must see it; per-payload would flood.
            key = identity if link is None else str(link).encode()
            num = self._num_unregistered_dropped.get(key, 0) + 1
            self._num_unregistered_dropped[key] = num
            if num == 1 or num % 256 == 0:
                lwd_logger.error(
                    "[LWD][control-plane] %s: dropped payload from unregistered "
                    "%r (total %d)",
                    self._label,
                    identity,
                    num,
                )
            return
        assert self._listener is not None
        self._listener.on_message(peer, payload)

    def _drain_async_outbound(self) -> None:
        while True:
            try:
                peer, payload, liveness = self._async_outbound.get_nowait()
            except queue.Empty:
                return
            queues = self._priority_held if liveness else self._held
            if len(queues.get(peer, ())) >= self.spec.config.send_queue_max:
                self._note_overflow_drop(peer, liveness=liveness)
                continue
            queues.setdefault(peer, deque()).append(payload)

    def _drain_outbound(
        self, transport: LwdControlTransport, outbound: zmq.Socket
    ) -> None:
        # Drain the shared inproc queue without letting one full peer FIFO
        # head-of-line block every other peer. An item for a full FIFO is a
        # bounded per-peer send failure: record and skip exactly that item,
        # then continue receiving later peers' items.
        while True:
            try:
                peer_frame, payload = outbound.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                break
            peer = lwd_decode_peer(peer_frame)
            if len(self._held.get(peer, ())) >= self.spec.config.send_queue_max:
                self._note_overflow_drop(peer, liveness=False)
                continue
            self._held.setdefault(peer, deque()).append(payload)

        # Empty each peer FIFO in order, with liveness traffic first. A full
        # link keeps only that peer's remaining payloads for the next
        # iteration; every other peer is still attempted in this pass.
        for peer, frames in list(self._priority_held.items()):
            while frames:
                if not self._deliver(transport, peer, frames[0]):
                    self._note_held(peer)
                    break
                frames.popleft()
            if not frames:
                self._priority_held.pop(peer, None)
        for peer, frames in list(self._held.items()):
            while frames:
                if not self._deliver(transport, peer, frames[0]):
                    self._note_held(peer)
                    break
                frames.popleft()
            if not frames:
                self._release_held(peer)

    def _note_overflow_drop(self, peer: LwdPeer, *, liveness: bool) -> None:
        """Record one bounded-FIFO rejection without stopping the IO thread."""
        num_dropped = self._num_overflow_dropped.get(peer, 0) + 1
        self._num_overflow_dropped[peer] = num_dropped
        if num_dropped == 1 or num_dropped % 1024 == 0:
            lwd_logger.warning(
                "[LWD][control-plane] %s: %s FIFO for %s is full; dropped "
                "%d new payload(s) for this peer only",
                self._label,
                "liveness" if liveness else "business",
                peer,
                num_dropped,
            )

    def _note_held(self, peer: LwdPeer) -> None:
        if peer not in self._held_since:
            self._held_since[peer] = time.monotonic()
            # error level, first occurrence only: outbound payloads are
            # being held back -- a vanishing-message marker.
            lwd_logger.error(
                "[LWD][control-plane] %s: link to %s is full or not connected; "
                "holding outbound payloads",
                self._label,
                peer,
            )

    def _release_held(self, peer: LwdPeer) -> None:
        self._held.pop(peer, None)
        held_since = self._held_since.pop(peer, None)
        if held_since is not None:
            lwd_logger.info(
                "[LWD][control-plane] %s: link to %s drained after %.1fs",
                self._label,
                peer,
                time.monotonic() - held_since,
            )

    def _deliver(
        self, transport: LwdControlTransport, peer: LwdPeer, payload: bytes
    ) -> bool:
        """Send or drop `payload`; False when the link is full and it must be
        retried."""
        try:
            identity = self._outbound_identity(peer)
            if not transport.send(LwdFrameKind.PAYLOAD, payload, identity):
                return False
        except LwdPeerUnreachableError as e:
            self._on_peer_unreachable(peer)
            num_dropped = self._num_dropped.get(peer, 0) + 1
            self._num_dropped[peer] = num_dropped
            if num_dropped == 1:
                lwd_logger.error(
                    "[LWD][control-plane] %s: %s unreachable (%s); dropping payloads "
                    "to it until it is reachable again",
                    self._label,
                    peer,
                    e,
                )
            return True
        num_dropped = self._num_dropped.pop(peer, 0)
        if num_dropped:
            lwd_logger.warning(
                "[LWD][control-plane] %s: %s reachable again; %d payloads were dropped",
                self._label,
                peer,
                num_dropped,
            )
        return True

    def _on_peer_unreachable(self, peer: LwdPeer) -> None:
        """Role hook for immediate ROUTER disconnect notification."""
        return None

    def _unregister_peer(self, peer: LwdPeer, reason: str) -> None:
        self._registered_peers.discard(peer)
        self._held.pop(peer, None)
        self._priority_held.pop(peer, None)
        self._num_overflow_dropped.pop(peer, None)
        self._held_since.pop(peer, None)
        # error level: a peer going down is a rare lifecycle event and the
        # wedge marker of last resort (e.g. "ROUTER reported the DEALER
        # unreachable" after a session handover) -- error-only deployments
        # must see it or the cloud->edge replies vanish silently.
        lwd_logger.error(
            "[LWD][control-plane] %s: peer %s down: %s", self._label, peer, reason
        )

    def _register_peer(self, peer: LwdPeer, *, session_id: str, boot_id: str) -> None:
        self._registered_peers.add(peer)
        assert self._listener is not None
        self._listener.on_peer_up(peer, session_id=session_id, boot_id=boot_id)

    def _on_io_crash(self, reason: str) -> None:
        self._registered_peers.clear()
        if self._listener is not None:
            self._listener.on_fatal(reason)

    # ------------------------------------------------------------ role hooks

    @abstractmethod
    def _create_transport(self) -> LwdControlTransport: ...

    @abstractmethod
    def _on_link_message(
        self,
        transport: LwdControlTransport,
        identity: bytes | None,
        msg: LwdLinkMessage,
    ) -> None: ...

    @abstractmethod
    def _inbound_peer(self, identity: bytes | None) -> LwdPeer | None:
        """The registered peer behind `identity`, or None."""

    @abstractmethod
    def _outbound_identity(self, peer: LwdPeer) -> bytes | None:
        """Routing identity of `peer` for outbound frames."""

    def _on_tick(self, transport: LwdControlTransport, now: float) -> None:
        # Static deployments use startup handshake and explicit socket errors;
        # idle periods never invalidate an established peer.
        return None

    def _drain_pending(
        self, transport: LwdControlTransport, poller: zmq.Poller
    ) -> None:
        """Role hook, IO thread: apply queued runtime link additions at a
        poll-gap so the poller registration and every grown structure stay
        single-writer on this thread. The default is nothing — a plane
        that receives no additions never allocates a queue (device-comm
        deployments are untouched by construction)."""
        return None


class LwdEdgeControlPlane(LwdControlPlane):
    """Edge side: DEALERs that register with every cloud DP rank it serves.

    One DEALER connects to each cloud endpoint; all of them share the edge
    identity, so each cloud DP rank sees its own session. Inbound replies
    are attributed to the peer that completed the handshake for the reply's
    (dp_rank, session) pair; a payload held by one full link only holds
    that link's payloads, never the other links'.
    """

    _ROLE = "edge"

    def __init__(self, spec: LwdEdgeControlPlaneSpec) -> None:
        super().__init__(
            spec,
            spec.cloud_endpoints[0]
            if spec.cloud_endpoints
            else "inproc://lwd-no-cloud",
        )
        self._endpoints = spec.cloud_endpoints
        self._connection_ids: tuple[LwdConnectionId | None, ...] = spec.connection_ids
        self._link_indices = {
            connection_id: index
            for index, connection_id in enumerate(self._connection_ids)
            if connection_id is not None
        }
        self._session_id = spec.session_id
        # Each DEALER registers with one explicit (edge, cloud, engine) link.
        self._handshakes: dict[LwdConnectionId, LwdEdgeHandshake] = {
            connection_id: LwdEdgeHandshake(
                LwdLinkHello(
                    link_version=LWD_LINK_PROTOCOL_VERSION,
                    instance_id=connection_id.edge_id,
                    dp_rank=connection_id.dp_idx,
                    dp_size=cloud_dp_size,
                    session_id=self._session_id,
                    runner_kind=spec.runner_kind,
                    mixed_structured_output=spec.mixed_structured_output,
                    config_hash=spec.config_hash,
                ),
                spec.config.hello_retry_interval_s,
                spec.runner_kind,
            )
            for connection_id, cloud_dp_size in zip(
                self._connection_ids, spec.cloud_dp_sizes, strict=True
            )
            if connection_id is not None
        }
        self._settled = threading.Event()
        self._handshake_error: str | None = None
        self._num_hellos_sent = 0
        self._pending_links: SimpleQueue[_LwdPendingLink | _LwdPendingRemoval] = (
            SimpleQueue()
        )
        self._session_revoked_callbacks: dict[LwdConnectionId, Callable[[], None]] = {}
        self._revoked_links: set[LwdConnectionId] = set()

    def add_link(
        self,
        endpoint: str,
        connection_id: LwdConnectionId,
        cloud_dp_size: int,
        *,
        done: threading.Event | None = None,
        registration: LwdLinkRegistration | None = None,
        on_session_revoked: Callable[[], None] | None = None,
    ) -> None:
        """Queue one cloud link for the IO thread to open at the next poll gap."""
        if not endpoint or cloud_dp_size < 1:
            raise ValueError(
                f"[LWD] cannot add link {connection_id}: endpoint={endpoint!r} "
                f"cloud_dp_size={cloud_dp_size}"
            )
        if isinstance(connection_id.edge_id, str) != (registration is not None):
            raise ValueError("[LWD] dynamic links require exactly one PREPARE session")
        self._pending_links.put(
            _LwdPendingLink(
                endpoint,
                connection_id,
                cloud_dp_size,
                done,
                registration,
                on_session_revoked,
            )
        )

    def remove_link(
        self, connection_id: LwdConnectionId, *, done: threading.Event | None = None
    ) -> None:
        self._pending_links.put(_LwdPendingRemoval(connection_id, done))

    def _drain_pending(
        self, transport: LwdControlTransport, poller: zmq.Poller
    ) -> None:
        assert isinstance(transport, LwdEdgeTransport)
        while True:
            try:
                pending = self._pending_links.get_nowait()
            except QueueEmpty:
                return
            if isinstance(pending, _LwdPendingRemoval):
                self._remove_pending_link(transport, poller, pending)
            else:
                self._open_pending_link(transport, poller, pending)

    def _remove_pending_link(
        self,
        transport: LwdEdgeTransport,
        poller: zmq.Poller,
        pending: _LwdPendingRemoval,
    ) -> None:
        connection_id = pending.connection_id
        index = self._link_indices.pop(connection_id, None)
        handshake = self._handshakes.pop(connection_id, None)
        self._session_revoked_callbacks.pop(connection_id, None)
        self._revoked_links.discard(connection_id)
        if index is not None:
            ids = list(self._connection_ids)
            ids[index] = None
            self._connection_ids = tuple(ids)
            link = transport.remove_link(index)
            if link is not None:
                poller.unregister(link)
        if handshake is not None and handshake.cloud is not None:
            self._unregister_peer(handshake.cloud, "dynamic connection released")
        lwd_logger.info(
            "[LWD][control-plane] %s: pending link removed connection=%s "
            "link_removed=%s registered=%s",
            self._label,
            connection_id,
            index is not None,
            handshake is not None and handshake.cloud is not None,
        )
        if pending.done is not None:
            pending.done.set()

    def _open_pending_link(
        self,
        transport: LwdEdgeTransport,
        poller: zmq.Poller,
        pending: "_LwdPendingLink",
    ) -> None:
        existing = self._handshakes.get(pending.connection_id)
        if existing is not None:
            new_session = (
                pending.registration.session_id
                if pending.registration is not None
                else self._session_id
            )
            stale = (
                pending.connection_id in self._revoked_links
                or existing.hello.session_id != new_session
            )
            if not stale:
                # Idempotent replay of an already-added link (a re-detected
                # topology increment): drop, do not disturb the live session.
                lwd_logger.debug(
                    "control plane %s: link for %s already exists; add ignored",
                    self._label,
                    pending.connection_id,
                )
                if pending.done is not None:
                    pending.done.set()
                return
            # The existing handshake is dead weight: a revoked one stopped
            # its HELLO retries, so the peer drops every payload from its
            # old identity as unregistered -- a silent black hole -- while a
            # superseded session can never be re-registered either. Release
            # waited on nothing (the failed-release path tolerates and
            # moves on), so the replacement is dropped here. Tear the stale
            # link down first and re-open below with the fresh session.
            lwd_logger.error(
                "[LWD][control-plane] %s: replacing stale link for %s "
                "(revoked=%s session %s -> %s)",
                self._label,
                pending.connection_id,
                pending.connection_id in self._revoked_links,
                existing.hello.session_id,
                new_session,
            )
            self._remove_pending_link(
                transport,
                poller,
                _LwdPendingRemoval(pending.connection_id, None),
            )
        index = len(self._connection_ids)
        registration = pending.registration
        session_id = (
            registration.session_id if registration is not None else self._session_id
        )
        identity = lwd_edge_identity(
            pending.connection_id.edge_id,
            0 if registration is not None else pending.connection_id.dp_idx,
            session_id,
        )
        link = transport.open_link(self._ctx, pending.endpoint, identity)
        poller.register(link, zmq.POLLIN)
        self._endpoints = (*self._endpoints, pending.endpoint)
        self._connection_ids = (*self._connection_ids, pending.connection_id)
        self._link_indices[pending.connection_id] = index
        if pending.on_session_revoked is not None:
            self._session_revoked_callbacks[pending.connection_id] = (
                pending.on_session_revoked
            )
        self._revoked_links.discard(pending.connection_id)
        self._handshakes[pending.connection_id] = LwdEdgeHandshake(
            self._pending_hello(pending, session_id),
            self.spec.config.hello_retry_interval_s,
            self.spec.runner_kind,
        )
        lwd_logger.info(
            "control plane %s: link %d added to %s (connection %s); handshake retrying",
            self._label,
            index,
            pending.endpoint,
            pending.connection_id,
        )
        if pending.done is not None:
            pending.done.set()

    def _pending_hello(self, pending: _LwdPendingLink, session_id: str) -> LwdLinkHello:
        connection_id = pending.connection_id
        registration = pending.registration
        if registration is None:
            return LwdLinkHello(
                link_version=LWD_LINK_PROTOCOL_VERSION,
                instance_id=connection_id.edge_id,
                dp_rank=connection_id.dp_idx,
                dp_size=pending.cloud_dp_size,
                session_id=session_id,
                runner_kind=self.spec.runner_kind,
                mixed_structured_output=self.spec.mixed_structured_output,
                config_hash=self.spec.config_hash,
            )
        return LwdLinkHello(
            link_version=LWD_DYNAMIC_LINK_PROTOCOL_VERSION,
            instance_id=connection_id.edge_id,
            dp_rank=connection_id.dp_idx,
            edge_dp_rank=0,
            dp_size=pending.cloud_dp_size,
            session_id=session_id,
            runner_kind=self.spec.runner_kind,
            config_hash=self.spec.config_hash,
            cloud_name=registration.cloud_name,
            edge_boot_id=registration.edge_boot_id,
            cloud_boot_id=registration.cloud_boot_id,
            descriptor_revision=registration.descriptor_revision,
            capability_digest=registration.capability_digest,
            mixed_structured_output=self.spec.mixed_structured_output,
        )

    def _create_transport(self) -> LwdControlTransport:
        identities = tuple(
            lwd_edge_identity(
                connection_id.edge_id,
                connection_id.dp_idx,
                self._handshakes[connection_id].hello.session_id,
            )
            for connection_id in self._connection_ids
            if connection_id is not None
        )
        return LwdEdgeTransport(self._endpoints, identities)

    # ------------------------------------------------------------ ready check

    def wait_until_ready(
        self, timeout_s: float | None = None
    ) -> dict[LwdConnectionId, LwdPeer]:
        """Block until the clouds accepted, then return the accepted subset.

        Elastic partial start: the yaml may plan more clouds than are
        launched. The FIRST accept is given the full ``timeout_s`` (a
        co-started cloud accepts only after its model load); every
        remaining handshake then gets a short straggler grace and the
        edge proceeds with whoever accepted. A cloud that never shows
        keeps getting periodic HELLOs and is adopted by the engine at
        runtime when its scheduling limits arrive. Zero accepts is a
        deployment error and still fails fast.

        Must run on the thread that called `start()`.

        Args:
            timeout_s: Defaults to the configured `handshake_timeout_s`.

        Returns:
            The cloud peers by connection to send to (the accepted
            subset).

        Raises:
            LwdHandshakeError: Timeout, rejection, or IO thread failure.

        """
        if isinstance(self.spec.instance_id, str) and not self._handshakes:
            return {}
        if timeout_s is None:
            timeout_s = self.spec.config.handshake_timeout_s

        def _fail_or_wait(deadline: float) -> bool:
            """One poll slice toward ``deadline``: True while the window is
            still open (keep waiting -- the caller's loop condition
            re-checks settling and accepts after every slice), raising on
            failure. False ONLY when the whole window elapsed -- a single
            expired slice without a settle is not it (an accept routinely
            needs several slices: DEALER connect + HELLO + the cloud's
            reply)."""
            if self._handshake_error is not None:
                self.shutdown()
                raise LwdHandshakeError(self._handshake_error)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._settled.wait(min(_LWD_STRAGGLER_POLL_S, remaining))
            return True

        # Phase A: the first accept (the long window covers a cloud that
        # is still loading its model).
        first_deadline = time.monotonic() + timeout_s
        while not self._settled.is_set() and not self._accepted_peers():
            if not _fail_or_wait(first_deadline):
                break
        clouds = self._accepted_peers()
        if self._handshake_error is not None:
            self.shutdown()
            raise LwdHandshakeError(self._handshake_error)
        if not clouds:
            missing = self._missing_handshakes()
            self.shutdown()
            raise LwdHandshakeError(
                f"{len(missing)} of {len(self._handshakes)} cloud DP ranks "
                f"did not accept within {timeout_s}s "
                f"({self._num_hellos_sent} hellos delivered); missing connections "
                f"{sorted(missing)}"
            )
        # Phase B: straggler grace for the remaining planned clouds.
        grace_deadline = time.monotonic() + _LWD_STRAGGLER_GRACE_S
        while not self._settled.is_set():
            if not _fail_or_wait(grace_deadline):
                break
        if self._handshake_error is not None:
            self.shutdown()
            raise LwdHandshakeError(self._handshake_error)
        clouds = self._accepted_peers()
        missing = self._missing_handshakes()
        if missing:
            lwd_logger.warning(
                "control plane %s: proceeding with %d of %d accepted cloud "
                "DP ranks (elastic partial start); missing connections %s "
                "will serve once they start -- periodic HELLOs keep retrying "
                "and the engine adopts them at runtime",
                self._label,
                len(clouds),
                len(self._handshakes),
                sorted(missing),
            )
        return clouds

    def _accepted_peers(self) -> dict[LwdConnectionId, LwdPeer]:
        return {
            connection_id: handshake.cloud
            for connection_id, handshake in self._handshakes.items()
            if handshake.cloud is not None
        }

    def _missing_handshakes(self) -> set[LwdConnectionId]:
        return {
            connection_id
            for connection_id, handshake in self._handshakes.items()
            if handshake.cloud is None
        }

    # ---------------------------------------------------------- link handling

    def _on_link_message(
        self,
        transport: LwdControlTransport,
        identity: bytes | None,
        msg: LwdLinkMessage,
    ) -> None:
        # A reply names the dp_rank it answers; only that link's handshake
        # consumes it. Other shapes fall through to every handshake, which
        # rejects them and fails the plane. Rejects use their stable link slot
        # because they do not carry the Cloud/DP identity.
        if isinstance(msg, LwdLinkReject) and identity is not None:
            try:
                connection_id = self._connection_ids[int(identity)]
            except (ValueError, IndexError):
                consumers = []
            else:
                consumers = (
                    [(connection_id, self._handshakes[connection_id])]
                    if connection_id is not None and connection_id in self._handshakes
                    else []
                )
        else:
            consumers = [
                (connection_id, handshake)
                for connection_id, handshake in self._handshakes.items()
                if not isinstance(msg, LwdLinkAccept)
                or (connection_id.cloud_id, connection_id.dp_idx)
                == (msg.instance_id, msg.dp_rank)
            ]
            if not consumers and isinstance(msg, LwdLinkAccept):
                consumers = list(self._handshakes.items())
        for connection_id, handshake in consumers:
            try:
                handshake.on_reply(msg)
            except LwdHandshakeError as e:
                if handshake.completed:
                    if self._revoke_rejected_session(connection_id, msg):
                        return
                    lwd_logger.error(
                        "[LWD][control-plane] %s: ignored link message after the "
                        "handshake: %s",
                        self._label,
                        e,
                    )
                else:
                    self._fail_handshake(str(e))
                return
        if isinstance(msg, LwdLinkAccept):
            # A handshake only settles on its own accept, and each accept
            # settles at most one, so the accept's boot_id is exactly the
            # newly registered cloud's generation. A repeated accept (cloud
            # reconnect) re-registers nothing: the peer is already up.
            self._register_settled_peers(msg.boot_id)
        if all(h.completed for h in self._handshakes.values()):
            self._settled.set()

    def _revoke_rejected_session(
        self, connection_id: LwdConnectionId, msg: LwdLinkMessage
    ) -> bool:
        if (
            not isinstance(msg, LwdLinkReject)
            or msg.reason != LWD_SESSION_REVOKED_REASON
        ):
            return False
        callback = self._session_revoked_callbacks.get(connection_id)
        if callback is None:
            return False
        if connection_id in self._revoked_links:
            return True
        self._revoked_links.add(connection_id)
        cloud = self._handshakes[connection_id].cloud
        if cloud is not None:
            self._unregister_peer(cloud, "cloud revoked the PREPARE session")
        # error level: the revocation drives the whole reject/recovery
        # cycle; error-only deployments must see the transition.
        lwd_logger.error(
            "[LWD][control-plane] %s: cloud revoked session for %s; "
            "stopping HELLO retries and invalidating the connection",
            self._label,
            connection_id,
        )
        try:
            callback()
        except Exception:
            lwd_logger.exception(
                "[LWD][control-plane] %s: session revocation callback failed for %s",
                self._label,
                connection_id,
            )
        return True

    def _register_settled_peers(self, boot_id: str) -> None:
        for handshake in self._handshakes.values():
            cloud = handshake.cloud
            if cloud is None or cloud in self._registered_peers:
                continue
            # error level: once per (re)registration; the recovery's
            # control-plane completion marker.
            lwd_logger.error(
                "[LWD][control-plane] %s: accepted by cloud %s, session %s",
                self._label,
                cloud,
                handshake.hello.session_id,
            )
            # The pair must carry the session this connection's hello
            # actually sent: the cloud registers the same value from that
            # hello, and only a dynamic link's hello carries its per-cloud
            # session instead of the engine's own.
            self._register_peer(
                cloud, session_id=handshake.hello.session_id, boot_id=boot_id
            )

    def _fail_handshake(self, reason: str) -> None:
        lwd_logger.error(
            "[LWD][control-plane] %s: handshake failed: %s", self._label, reason
        )
        self._handshake_error = reason
        self._settled.set()
        self._stop.set()

    def _inbound_peer(self, identity: bytes | None) -> LwdPeer | None:
        """Resolve the registered peer of a stable link slot."""
        if identity is None:
            return None
        try:
            connection_id = self._connection_ids[int(identity)]
        except (ValueError, IndexError):
            return None
        if connection_id is None:
            return None
        handshake = self._handshakes.get(connection_id)
        if handshake is None:
            return None
        cloud = handshake.cloud
        if cloud is not None:
            handshake.touch()
        return cloud

    def _outbound_identity(self, peer: LwdPeer) -> bytes | None:
        """The link index of the DEALER that reaches `peer`."""
        connection_id = next(
            (
                candidate
                for candidate in self._connection_ids
                if candidate is not None
                and (candidate.cloud_id, candidate.dp_idx)
                == (peer.instance_id, peer.dp_rank)
            ),
            None,
        )
        if connection_id is None:
            return None
        index = self._link_indices.get(connection_id)
        return None if index is None else str(index).encode()

    def _on_tick(self, transport: LwdControlTransport, now: float) -> None:
        for connection_id, handshake in self._handshakes.items():
            if connection_id in self._revoked_links:
                continue
            # Static and scanning links keep periodic HELLOs after the
            # handshake as re-registration. An on-demand link instead stops
            # when its PREPARE session is revoked; its pool releases the old
            # runtime and creates a fresh session before retrying.
            if not handshake.should_send_hello(now):
                continue
            hello = lwd_encode_link_message(handshake.hello)
            link_index = self._link_indices[connection_id]
            if not transport.send(LwdFrameKind.LINK, hello, str(link_index).encode()):
                continue  # Cloud not connected yet; retried on the next tick.
            handshake.on_hello_sent(now)
            self._num_hellos_sent += 1
            if self._num_hellos_sent == 1:
                lwd_logger.info(
                    "[LWD][control-plane] %s: hello sent to %s",
                    self._label,
                    self._endpoints,
                )

    def _on_io_crash(self, reason: str) -> None:
        if not self._settled.is_set():
            self._handshake_error = reason
            self._settled.set()
        super()._on_io_crash(reason)


class LwdCloudControlPlane(LwdControlPlane):
    """Cloud side: a ROUTER that registers the edge of its DP rank."""

    _ROLE = "cloud"

    def __init__(self, spec: LwdCloudControlPlaneSpec) -> None:
        super().__init__(spec, spec.bind_endpoint)
        self._boot_id = spec.boot_id
        self._state_lock = threading.RLock()
        self._handshake = LwdCloudHandshake(
            spec.instance_id,
            spec.dp_rank,
            spec.dp_size,
            spec.boot_id,
            spec.expected_edge_ids,
            spec.runner_kind,
            spec.mixed_structured_output,
            spec.config_hash,
        )

    def allow_edge(self, edge_id: int) -> None:
        with self._state_lock:
            self._handshake.allow_edge(edge_id)

    def allow_dynamic_edge(self, registration: LwdLinkRegistration) -> None:
        with self._state_lock:
            self._handshake.allow_dynamic_edge(registration)

    def revoke_dynamic_edge(self, edge_name: str) -> None:
        with self._state_lock:
            for peer in self._handshake.revoke_dynamic_edge(edge_name):
                self._unregister_peer(peer, "dynamic session revoked")

    def stale_peers(self, timeout_s: float) -> tuple[LwdPeer, ...]:
        with self._state_lock:
            return self._handshake.stale_peers(timeout_s)

    def drop_stale_peers(self, timeout_s: float) -> tuple[LwdPeer, ...]:
        """Drop timed-out sessions so a returning edge registers again.

        A silent TCP path can leave the cloud-side session in place long
        after the edge removed its local links. If the returning edge reuses
        the same session and identity, an untouched session would make HELLO
        a no-op and the engine would never resend scheduling limits.
        """
        with self._state_lock:
            stale = self._handshake.stale_peers(timeout_s)
            for peer in stale:
                if self._handshake.drop_peer(peer) is not None:
                    self._unregister_peer(peer, "peer liveness timed out")
            return stale

    def _create_transport(self) -> LwdControlTransport:
        return LwdCloudTransport(self.endpoint)

    def _on_link_message(
        self,
        transport: LwdControlTransport,
        identity: bytes | None,
        msg: LwdLinkMessage,
    ) -> None:
        if identity is None or not isinstance(msg, LwdLinkHello):
            lwd_logger.warning(
                "[LWD][control-plane] %s: dropped unexpected %s from %r",
                self._label,
                type(msg).__name__,
                identity,
            )
            return
        # Engine-side revocation must not interleave validation and registration,
        # or a validated HELLO can resurrect an already-revoked session.
        with self._state_lock:
            decision = self._handshake.on_hello(identity, msg)
            if decision.registered is not None:
                lwd_logger.info(
                    "[LWD][control-plane] %s: registered edge %s, session %s",
                    self._label,
                    decision.registered,
                    msg.session_id,
                )
                # The edge's generation is read from the hello; this cloud's
                # own boot_id comes from the spec, not the wire.
                self._register_peer(
                    decision.registered,
                    session_id=msg.session_id,
                    boot_id=self._boot_id,
                )
        self._reply(transport, identity, decision)

    def _reply(
        self,
        transport: LwdControlTransport,
        identity: bytes,
        decision: LwdCloudHandshakeDecision,
    ) -> None:
        reply = decision.reply
        if isinstance(reply, LwdLinkReject):
            lwd_logger.error(
                "[LWD][control-plane] %s: rejected hello from %r: %s",
                self._label,
                identity,
                reply.reason,
            )
        try:
            sent = transport.send(
                LwdFrameKind.LINK, lwd_encode_link_message(reply), identity
            )
        except LwdPeerUnreachableError:
            sent = False
        if not sent:
            lwd_logger.warning(
                "[LWD][control-plane] %s: cannot answer %r; the edge resends its hello",
                self._label,
                identity,
            )

    def _inbound_peer(self, identity: bytes | None) -> LwdPeer | None:
        if identity is None:
            return None
        with self._state_lock:
            self._handshake.touch(identity)
            return self._handshake.peer_of(identity)

    def _on_peer_unreachable(self, peer: LwdPeer) -> None:
        with self._state_lock:
            if self._handshake.drop_peer(peer) is not None:
                self._unregister_peer(peer, "ROUTER reported the DEALER unreachable")

    def _outbound_identity(self, peer: LwdPeer) -> bytes | None:
        with self._state_lock:
            identity = self._handshake.identity_of(peer)
        if identity is None:
            raise LwdPeerUnreachableError(f"{peer} is not registered")
        return identity
