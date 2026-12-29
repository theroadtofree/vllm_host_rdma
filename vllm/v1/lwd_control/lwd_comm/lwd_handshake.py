# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Socket-free handshake state machines of the LWD control link.

The edge registers with `LwdLinkHello` until the cloud answers with
`LwdLinkAccept` or `LwdLinkReject`. Each cloud DP rank keeps independent
sessions for its declared edges.
"""

import time
from dataclasses import dataclass, field

from vllm.lwd_logger import lwd_logger

from .lwd_link_protocol import (
    LWD_DYNAMIC_LINK_PROTOCOL_VERSION,
    LWD_LINK_PROTOCOL_VERSION,
    LwdInstanceId,
    LwdLinkAccept,
    LwdLinkHello,
    LwdLinkMessage,
    LwdLinkRegistration,
    LwdLinkReject,
    LwdPeer,
    LwdRunnerKind,
    lwd_edge_identity,
)


class LwdHandshakeError(RuntimeError):
    """The edge-cloud handshake failed; the edge must not serve."""


LWD_SESSION_REVOKED_REASON = (
    "edge has no DP0-PREPARE session or its session was revoked"
)


class LwdEdgeHandshake:
    def __init__(
        self,
        hello: LwdLinkHello,
        hello_retry_interval_s: float,
        runner_kind: LwdRunnerKind = "v1",
    ) -> None:
        self.hello = hello
        self._hello_retry_interval_s = hello_retry_interval_s
        self._runner_kind = runner_kind
        self._last_hello_at: float | None = None
        self._last_accept_at: float | None = None
        self.cloud: LwdPeer | None = None

    @property
    def completed(self) -> bool:
        return self.cloud is not None

    def should_send_hello(self, now: float) -> bool:
        """HELLO doubles as registration and the application heartbeat."""
        return (
            self._last_hello_at is None
            or now - self._last_hello_at >= self._hello_retry_interval_s
        )

    def touch(self) -> None:
        """Refresh cloud liveness after any authenticated inbound frame."""
        if self.completed:
            self._last_accept_at = time.monotonic()

    def disconnect(self) -> None:
        self.cloud = None
        self._last_accept_at = None
        self._last_hello_at = None

    def on_hello_sent(self, now: float) -> None:
        self._last_hello_at = now

    def on_reply(self, msg: LwdLinkMessage) -> None:
        """Consume a cloud reply; repeated accepts of retried hellos are no-ops.

        Raises:
            LwdHandshakeError: Rejected, or an accept that does not answer
                this hello.

        """
        if isinstance(msg, LwdLinkReject):
            raise LwdHandshakeError(f"cloud rejected the hello: {msg.reason}")
        if not isinstance(msg, LwdLinkAccept):
            raise LwdHandshakeError(f"unexpected {type(msg).__name__} from the cloud")
        expected = (
            self.hello.link_version,
            self.hello.dp_rank,
            self.hello.dp_size,
            self.hello.session_id,
        )
        actual = (msg.link_version, msg.dp_rank, msg.dp_size, msg.session_id)
        if actual != expected:
            raise LwdHandshakeError(
                f"accept (link_version, dp_rank, dp_size, session) = {actual} "
                f"does not answer hello {expected}"
            )
        if msg.runner_kind != self._runner_kind:
            raise LwdHandshakeError(
                f"accept runner_kind {msg.runner_kind} != edge {self._runner_kind}"
            )
        if self.hello.mixed_structured_output and not msg.mixed_structured_output:
            raise LwdHandshakeError(
                "accept mixed_structured_output=False does not satisfy edge=True"
            )
        if msg.config_hash and msg.config_hash != self.hello.config_hash:
            raise LwdHandshakeError(
                f"cloud model config.json {msg.config_hash} != edge "
                f"{self.hello.config_hash}"
            )
        if not msg.config_hash:
            lwd_logger.warning(
                "[LWD][link] cloud did not advertise a config.json hash; "
                "cannot verify it runs the same model"
            )
        if self.hello.link_version == LWD_DYNAMIC_LINK_PROTOCOL_VERSION:
            expected_fence = (
                self.hello.cloud_name,
                self.hello.edge_dp_rank,
                self.hello.edge_boot_id,
                self.hello.cloud_boot_id,
                self.hello.descriptor_revision,
                self.hello.capability_digest,
            )
            actual_fence = (
                msg.instance_id,
                msg.edge_dp_rank,
                msg.edge_boot_id,
                msg.cloud_boot_id,
                msg.descriptor_revision,
                msg.capability_digest,
            )
            if actual_fence != expected_fence:
                raise LwdHandshakeError(
                    "accept does not match the dynamic session fence"
                )
        if self.cloud is None:
            self.cloud = LwdPeer(msg.instance_id, msg.dp_rank)
        self._last_accept_at = time.monotonic()


@dataclass(frozen=True)
class LwdCloudHandshakeDecision:
    reply: LwdLinkAccept | LwdLinkReject
    registered: LwdPeer | None = None
    """Set when this hello registered a new edge."""


@dataclass
class _LwdEdgeSession:
    peer: LwdPeer
    identity: bytes
    session_id: str
    last_seen: float = field(default_factory=time.monotonic)


class LwdCloudHandshake:
    """Registers edges on one cloud DP rank and maps them to ZMQ identities."""

    def __init__(
        self,
        instance_id: LwdInstanceId,
        dp_rank: int,
        dp_size: int,
        boot_id: str = "",
        expected_edge_ids: tuple[LwdInstanceId, ...] = (),
        runner_kind: LwdRunnerKind = "v1",
        mixed_structured_output: bool = False,
        config_hash: str = "",
    ) -> None:
        self._instance_id = instance_id
        self._dp_rank = dp_rank
        self._dp_size = dp_size
        self._boot_id = boot_id
        self._expected_edge_ids = frozenset(expected_edge_ids)
        self._runner_kind = runner_kind
        self._mixed_structured_output = mixed_structured_output
        self._config_hash = config_hash
        self._dynamic = isinstance(instance_id, str)
        self._registrations: dict[tuple[str, str, str], LwdLinkRegistration] = {}
        self._sessions_by_identity: dict[bytes, _LwdEdgeSession] = {}
        self._sessions_by_peer: dict[LwdPeer, _LwdEdgeSession] = {}
        self._disconnected_peers: set[LwdPeer] = set()

    def allow_edge(self, edge_id: int) -> None:
        """Grow the allowlist by one edge id (elastic scale-out, C-2).

        The check runs on the control-plane IO thread; this may be called
        from the engine thread, so the frozenset is replaced atomically
        (copy-on-write) — a reader sees either the old or the new set,
        never a half-built one. Idempotent."""
        if edge_id in self._expected_edge_ids:
            return
        self._expected_edge_ids = self._expected_edge_ids | frozenset((edge_id,))

    def allow_dynamic_edge(self, registration: LwdLinkRegistration) -> None:
        if not self._dynamic:
            raise ValueError("[LWD] dynamic registration requires a named cloud")
        key = (
            registration.edge_name,
            registration.edge_boot_id,
            registration.session_id,
        )
        if self._registrations.get(key) == registration:
            return
        self.revoke_dynamic_edge(registration.edge_name)
        self._registrations[key] = registration
        for peer in tuple(self._disconnected_peers):
            if peer.instance_id == registration.edge_name:
                self._disconnected_peers.discard(peer)

    def revoke_dynamic_edge(self, edge_name: str) -> tuple[LwdPeer, ...]:
        removed = [key for key in self._registrations if key[0] == edge_name]
        for key in removed:
            del self._registrations[key]
        peers = []
        for peer, session in list(self._sessions_by_peer.items()):
            if peer.instance_id != edge_name:
                continue
            peers.append(peer)
            self._disconnected_peers.add(peer)
            self._sessions_by_identity.pop(session.identity, None)
            del self._sessions_by_peer[peer]
        return tuple(peers)

    def peer_of(self, identity: bytes) -> LwdPeer | None:
        session = self._sessions_by_identity.get(identity)
        return session.peer if session is not None else None

    def identity_of(self, peer: LwdPeer) -> bytes | None:
        session = self._sessions_by_peer.get(peer)
        return session.identity if session is not None else None

    def on_hello(
        self, identity: bytes, hello: LwdLinkHello
    ) -> LwdCloudHandshakeDecision:
        reason = self._mismatch_reason(identity, hello)
        if reason is not None:
            return LwdCloudHandshakeDecision(LwdLinkReject(reason))
        peer = LwdPeer(
            hello.instance_id,
            hello.edge_dp_rank if self._dynamic else hello.dp_rank,
        )
        self._disconnected_peers.discard(peer)
        previous = self._sessions_by_peer.get(peer)
        if previous is not None and (
            previous.identity != identity or previous.session_id != hello.session_id
        ):
            # A restarted edge gets a fresh DEALER identity. Replace the old
            # session atomically; payloads from its former identity no longer
            # authenticate as this peer.
            self._sessions_by_identity.pop(previous.identity, None)
        elif previous is not None:
            previous.last_seen = time.monotonic()
            return LwdCloudHandshakeDecision(self._accept(hello))
        session = _LwdEdgeSession(peer, identity, hello.session_id)
        self._sessions_by_identity[identity] = session
        self._sessions_by_peer[peer] = session
        return LwdCloudHandshakeDecision(self._accept(hello), registered=peer)

    def _mismatch_reason(self, identity: bytes, hello: LwdLinkHello) -> str | None:
        if hello.mixed_structured_output and not self._mixed_structured_output:
            return "edge mixed_structured_output=True requires cloud capability"
        if self._dynamic:
            return self._dynamic_mismatch_reason(identity, hello)
        if not isinstance(hello.instance_id, int):
            return "static cloud requires an integer edge identity"
        if self._expected_edge_ids and hello.instance_id not in self._expected_edge_ids:
            return (
                f"edge instance {hello.instance_id} is not connected to cloud "
                f"{self._instance_id} dp{self._dp_rank} in the topology"
            )
        if hello.link_version != LWD_LINK_PROTOCOL_VERSION:
            return (
                f"link protocol version {hello.link_version} != cloud "
                f"{LWD_LINK_PROTOCOL_VERSION}"
            )
        if hello.dp_rank != self._dp_rank:
            return (
                f"edge dp_rank {hello.dp_rank} reached cloud dp_rank "
                f"{self._dp_rank}; check the control ports"
            )
        if hello.dp_size != self._dp_size:
            return f"edge dp_size {hello.dp_size} != cloud dp_size {self._dp_size}"
        if hello.runner_kind != self._runner_kind:
            return f"edge runner_kind {hello.runner_kind} != cloud {self._runner_kind}"
        if hello.config_hash and hello.config_hash != self._config_hash:
            return (
                f"edge model config.json {hello.config_hash} != cloud "
                f"{self._config_hash}"
            )
        expected = lwd_edge_identity(hello.instance_id, hello.dp_rank, hello.session_id)
        if identity != expected:
            return f"identity {identity!r} != expected {expected!r}"
        return None

    def _dynamic_mismatch_reason(
        self, identity: bytes, hello: LwdLinkHello
    ) -> str | None:
        if hello.link_version != LWD_DYNAMIC_LINK_PROTOCOL_VERSION:
            return "dynamic cloud requires link protocol version 2"
        if not isinstance(hello.instance_id, str):
            return "dynamic cloud requires a named edge"
        if hello.cloud_name != self._instance_id:
            return f"hello targets cloud {hello.cloud_name}, not {self._instance_id}"
        key = (hello.instance_id, hello.edge_boot_id, hello.session_id)
        registration = self._registrations.get(key)
        if registration is None:
            return LWD_SESSION_REVOKED_REASON
        if registration != LwdLinkRegistration.from_hello(hello):
            return "dynamic boot/descriptor/capability fence mismatch"
        if hello.dp_rank != self._dp_rank or hello.dp_size != self._dp_size:
            return "dynamic cloud DP rank/size mismatch"
        if hello.edge_dp_rank != 0:
            return "dynamic edge must connect from its local DP0"
        if hello.runner_kind != self._runner_kind:
            return f"edge runner_kind {hello.runner_kind} != cloud {self._runner_kind}"
        if hello.config_hash and hello.config_hash != self._config_hash:
            return (
                f"edge model config.json {hello.config_hash} != cloud "
                f"{self._config_hash}"
            )
        expected = lwd_edge_identity(
            hello.instance_id, hello.edge_dp_rank, hello.session_id
        )
        if identity != expected:
            return f"identity {identity!r} != expected {expected!r}"
        return None

    def stale_peers(
        self, timeout_s: float, now: float | None = None
    ) -> tuple[LwdPeer, ...]:
        now = time.monotonic() if now is None else now
        timed_out = {
            session.peer
            for session in self._sessions_by_peer.values()
            if now - session.last_seen > timeout_s
        }
        return tuple(
            sorted(
                timed_out | self._disconnected_peers,
                key=lambda peer: (
                    isinstance(peer.instance_id, str),
                    str(peer.instance_id),
                    peer.dp_rank,
                ),
            )
        )

    def touch(self, identity: bytes) -> None:
        session = self._sessions_by_identity.get(identity)
        if session is not None:
            session.last_seen = time.monotonic()

    def drop_peer(self, peer: LwdPeer) -> bytes | None:
        session = self._sessions_by_peer.pop(peer, None)
        if session is None:
            return None
        self._disconnected_peers.add(peer)
        self._sessions_by_identity.pop(session.identity, None)
        return session.identity

    def _accept(self, hello: LwdLinkHello) -> LwdLinkAccept:
        return LwdLinkAccept(
            link_version=hello.link_version,
            instance_id=self._instance_id,
            dp_rank=self._dp_rank,
            dp_size=self._dp_size,
            session_id=hello.session_id,
            boot_id=self._boot_id,
            runner_kind=self._runner_kind,
            config_hash=self._config_hash,
            edge_dp_rank=hello.edge_dp_rank,
            cloud_name=self._instance_id if self._dynamic else "",
            edge_boot_id=hello.edge_boot_id,
            cloud_boot_id=hello.cloud_boot_id,
            descriptor_revision=hello.descriptor_revision,
            capability_digest=hello.capability_digest,
            mixed_structured_output=self._mixed_structured_output,
        )
