# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wire format of the LWD control link, independent of business messages.

ZMQ delivers each multipart message whole and in order, and on the cloud
ROUTER it prepends the sender's identity frame on receive and routes by it
on send. Everything else on the wire is defined here:

    edge DEALER:   [kind, body]
    cloud ROUTER:  [identity, kind, body]

`kind` is one byte. `LINK` frames carry a handshake message (hello, accept,
reject) and are decoded by the link. `PAYLOAD` frames carry a business
message that the link hands to the caller as bytes, so the link never needs
to know business message types. The transport drops messages with the wrong
number of frames or an unknown `kind`.

Version 1 keeps integer instance identities. Version 2 adds the dynamic
membership incarnation fence and separates the edge-local DP from the target
cloud DP. Both versions use the same tagged structs so a version mismatch is
reported explicitly instead of becoming a decoding error.
"""

import enum
from dataclasses import dataclass
from typing import Literal, TypeAlias

import msgspec

LWD_LINK_PROTOCOL_VERSION = 1
LWD_DYNAMIC_LINK_PROTOCOL_VERSION = 2
LwdInstanceId: TypeAlias = int | str
LwdRunnerKind = Literal["v1", "v2"]


class LwdFrameKind(enum.Enum):
    LINK = b"\x00"
    PAYLOAD = b"\x01"


class LwdPeer(msgspec.Struct, frozen=True, array_like=True, gc=False):  # type: ignore[call-arg]
    """One DP rank of an LWD engine instance, used as the address of a peer.

    Carries no role: on an edge it names a cloud, on a cloud an edge.
    """

    instance_id: LwdInstanceId
    dp_rank: int


def lwd_edge_identity(
    instance_id: LwdInstanceId, dp_rank: int, session_id: str
) -> bytes:
    """Return a version-distinct ZMQ identity for one edge engine process."""
    if isinstance(instance_id, str):
        if not instance_id:
            raise ValueError("[LWD] dynamic edge name must not be empty")
        return (
            f"lwd-edge-v2-{len(instance_id)}:{instance_id}-dp{dp_rank}-{session_id}"
        ).encode()
    return f"lwd-edge{instance_id}-dp{dp_rank}-{session_id}".encode()


# Link messages use map encoding (no array_like), so a peer speaking another
# link version still decodes and gets an explicit version reject.
class LwdLinkHello(msgspec.Struct, tag=True, gc=False):  # type: ignore[call-arg]
    """Edge -> cloud. Registers the edge; retried until answered."""

    link_version: int
    instance_id: LwdInstanceId
    dp_rank: int
    dp_size: int
    session_id: str
    """Unique per edge engine process; also part of its ZMQ identity."""
    runner_kind: LwdRunnerKind = "v1"
    config_hash: str = ""
    """sha256 of the edge artifact's config.json; empty on older peers."""
    edge_dp_rank: int = 0
    cloud_name: str = ""
    edge_boot_id: str = ""
    cloud_boot_id: str = ""
    descriptor_revision: str = ""
    capability_digest: str = ""
    mixed_structured_output: bool = False


class LwdLinkAccept(msgspec.Struct, tag=True, gc=False):  # type: ignore[call-arg]
    """Cloud -> edge. Accepts the hello of `session_id`."""

    link_version: int
    instance_id: LwdInstanceId
    dp_rank: int
    dp_size: int
    session_id: str
    boot_id: str
    """Unique per cloud engine process generation, sent down with the
    accept so the edge immediately knows its peer's identity half."""
    runner_kind: LwdRunnerKind = "v1"
    config_hash: str = ""
    """sha256 of the cloud artifact's config.json, for the edge to verify."""
    edge_dp_rank: int = 0
    cloud_name: str = ""
    edge_boot_id: str = ""
    cloud_boot_id: str = ""
    descriptor_revision: str = ""
    capability_digest: str = ""
    mixed_structured_output: bool = False


class LwdLinkReject(msgspec.Struct, tag=True, gc=False):  # type: ignore[call-arg]
    """Cloud -> edge. Refuses a hello; the edge must fail fast."""

    reason: str


@dataclass(frozen=True)
class LwdLinkRegistration:
    """DP0-PREPARE authorization consumed by each cloud DP handshake."""

    edge_name: str
    edge_boot_id: str
    session_id: str
    cloud_name: str
    cloud_boot_id: str
    descriptor_revision: str
    capability_digest: str

    @classmethod
    def from_hello(cls, hello: LwdLinkHello) -> "LwdLinkRegistration":
        if not isinstance(hello.instance_id, str):
            raise ValueError("[LWD] dynamic registration requires an edge name")
        return cls(
            edge_name=hello.instance_id,
            edge_boot_id=hello.edge_boot_id,
            session_id=hello.session_id,
            cloud_name=hello.cloud_name,
            cloud_boot_id=hello.cloud_boot_id,
            descriptor_revision=hello.descriptor_revision,
            capability_digest=hello.capability_digest,
        )


LwdLinkMessage: TypeAlias = LwdLinkHello | LwdLinkAccept | LwdLinkReject

_LWD_LINK_DECODER = msgspec.msgpack.Decoder(LwdLinkMessage)
_LWD_PEER_DECODER = msgspec.msgpack.Decoder(LwdPeer)


def lwd_encode_link_message(msg: LwdLinkMessage) -> bytes:
    return msgspec.msgpack.encode(msg)


def lwd_decode_link_message(data: bytes) -> LwdLinkMessage:
    """Raises msgspec.DecodeError or msgspec.ValidationError on a bad frame."""
    return _LWD_LINK_DECODER.decode(data)


def lwd_encode_peer(peer: LwdPeer) -> bytes:
    return msgspec.msgpack.encode(peer)


def lwd_decode_peer(data: bytes) -> LwdPeer:
    return _LWD_PEER_DECODER.decode(data)
