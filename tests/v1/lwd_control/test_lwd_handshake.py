# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Link handshake: runner-version mismatches must fail closed."""

import pytest

from vllm.v1.lwd_control.lwd_comm.lwd_handshake import (
    LwdCloudHandshake,
    LwdEdgeHandshake,
    LwdHandshakeError,
)
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import (
    LWD_DYNAMIC_LINK_PROTOCOL_VERSION,
    LWD_LINK_PROTOCOL_VERSION,
    LwdLinkAccept,
    LwdLinkHello,
    LwdLinkRegistration,
    LwdLinkReject,
    lwd_decode_link_message,
    lwd_edge_identity,
    lwd_encode_link_message,
)


def _hello(runner_kind: str = "v1") -> LwdLinkHello:
    return LwdLinkHello(
        link_version=LWD_LINK_PROTOCOL_VERSION,
        instance_id=3,
        dp_rank=0,
        dp_size=1,
        session_id="session-a",
        runner_kind=runner_kind,
    )


def _dynamic_registration(incarnation: int) -> LwdLinkRegistration:
    return LwdLinkRegistration(
        edge_name="edge-a",
        edge_boot_id=f"edge-boot-{incarnation}",
        session_id=f"session-{incarnation}",
        cloud_name="cloud-a",
        cloud_boot_id="cloud-boot",
        descriptor_revision="rev",
        capability_digest="digest",
    )


def _dynamic_hello(registration: LwdLinkRegistration) -> LwdLinkHello:
    return LwdLinkHello(
        link_version=LWD_DYNAMIC_LINK_PROTOCOL_VERSION,
        instance_id=registration.edge_name,
        dp_rank=0,
        dp_size=1,
        session_id=registration.session_id,
        cloud_name=registration.cloud_name,
        edge_boot_id=registration.edge_boot_id,
        cloud_boot_id=registration.cloud_boot_id,
        descriptor_revision=registration.descriptor_revision,
        capability_digest=registration.capability_digest,
    )


def test_handshake_registers_edge() -> None:
    cloud = LwdCloudHandshake(instance_id=2, dp_rank=0, dp_size=1, boot_id="boot-2")
    identity = lwd_edge_identity(3, 0, "session-a")
    decision = cloud.on_hello(identity, _hello())

    assert isinstance(decision.reply, LwdLinkAccept)
    assert decision.registered is not None


def test_accept_carries_the_cloud_boot_id_over_the_wire() -> None:
    handshake = LwdCloudHandshake(2, 0, 1, "boot-2c4d")

    decision = handshake.on_hello(lwd_edge_identity(3, 0, "session-a"), _hello())
    assert isinstance(decision.reply, LwdLinkAccept)

    # The edge reads the cloud's generation straight off the settled
    # accept, so the field must survive the wire codec.
    decoded = lwd_decode_link_message(lwd_encode_link_message(decision.reply))
    assert isinstance(decoded, LwdLinkAccept)
    assert decoded.boot_id == "boot-2c4d"
    assert decoded.session_id == "session-a"


def test_cloud_handshake_accepts_matching_runner_kind() -> None:
    handshake = LwdCloudHandshake(7, 0, 1, "boot-7", runner_kind="v2")
    hello = _hello(runner_kind="v2")

    decision = handshake.on_hello(
        lwd_edge_identity(hello.instance_id, hello.dp_rank, hello.session_id),
        hello,
    )

    assert isinstance(decision.reply, LwdLinkAccept)
    assert decision.reply.runner_kind == "v2"
    assert decision.registered is not None


def test_cloud_handshake_rejects_mismatched_runner_kind() -> None:
    handshake = LwdCloudHandshake(7, 0, 1, "boot-7", runner_kind="v2")
    hello = _hello()

    decision = handshake.on_hello(
        lwd_edge_identity(hello.instance_id, hello.dp_rank, hello.session_id),
        hello,
    )

    assert isinstance(decision.reply, LwdLinkReject)
    assert "v1" in decision.reply.reason
    assert "v2" in decision.reply.reason
    assert decision.registered is None


def test_edge_handshake_rejects_mismatched_runner_kind() -> None:
    handshake = LwdEdgeHandshake(_hello(), 0.1)

    with pytest.raises(LwdHandshakeError, match="v2.*v1"):
        handshake.on_reply(
            LwdLinkAccept(
                link_version=LWD_LINK_PROTOCOL_VERSION,
                instance_id=7,
                dp_rank=0,
                dp_size=1,
                session_id="session-a",
                boot_id="boot-7",
                runner_kind="v2",
            )
        )


def test_cloud_handshake_returns_multiple_stale_peers_in_identity_order() -> None:
    cloud = LwdCloudHandshake(instance_id=2, dp_rank=0, dp_size=1)
    registered = []
    for edge_id in (4, 3):
        hello = LwdLinkHello(
            link_version=LWD_LINK_PROTOCOL_VERSION,
            instance_id=edge_id,
            dp_rank=0,
            dp_size=1,
            session_id=f"session-{edge_id}",
        )
        decision = cloud.on_hello(
            lwd_edge_identity(edge_id, 0, hello.session_id), hello
        )
        assert decision.registered is not None
        registered.append(decision.registered)

    assert cloud.stale_peers(1.0, now=float("inf")) == (
        registered[1],
        registered[0],
    )


def test_legacy_messages_default_to_v1() -> None:
    hello = LwdLinkHello(
        link_version=LWD_LINK_PROTOCOL_VERSION,
        instance_id=3,
        dp_rank=0,
        dp_size=1,
        session_id="session-a",
    )

    assert hello.runner_kind == "v1"


def test_new_dynamic_registration_discards_previous_disconnect() -> None:
    cloud = LwdCloudHandshake(instance_id="cloud-a", dp_rank=0, dp_size=1)
    previous = _dynamic_registration(1)
    cloud.allow_dynamic_edge(previous)
    hello = _dynamic_hello(previous)
    decision = cloud.on_hello(
        lwd_edge_identity(hello.instance_id, 0, hello.session_id), hello
    )
    assert decision.registered is not None

    cloud.revoke_dynamic_edge(previous.edge_name)
    assert cloud.stale_peers(60.0) == (decision.registered,)

    cloud.allow_dynamic_edge(_dynamic_registration(2))

    assert cloud.stale_peers(60.0) == ()
