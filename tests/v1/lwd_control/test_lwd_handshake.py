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
    LwdPeer,
    lwd_decode_link_message,
    lwd_edge_identity,
    lwd_encode_link_message,
)


def _hello(runner_kind: str = "v1", config_hash: str = "") -> LwdLinkHello:
    return LwdLinkHello(
        link_version=LWD_LINK_PROTOCOL_VERSION,
        instance_id=3,
        dp_rank=0,
        dp_size=1,
        session_id="session-a",
        runner_kind=runner_kind,
        config_hash=config_hash,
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


def _dynamic_hello(
    registration: LwdLinkRegistration, config_hash: str = ""
) -> LwdLinkHello:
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
        config_hash=config_hash,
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


def test_cloud_rejects_mixed_edge_when_its_capability_is_disabled() -> None:
    cloud = LwdCloudHandshake(
        instance_id=2, dp_rank=0, dp_size=1, mixed_structured_output=False
    )
    hello = _hello()
    hello.mixed_structured_output = True

    decision = cloud.on_hello(
        lwd_edge_identity(hello.instance_id, hello.dp_rank, hello.session_id), hello
    )

    assert isinstance(decision.reply, LwdLinkReject)
    assert "mixed_structured_output" in decision.reply.reason
    assert decision.registered is None


def test_cloud_capability_may_exceed_edge_capability() -> None:
    cloud = LwdCloudHandshake(
        instance_id=2, dp_rank=0, dp_size=1, mixed_structured_output=True
    )

    decision = cloud.on_hello(lwd_edge_identity(3, 0, "session-a"), _hello())

    assert isinstance(decision.reply, LwdLinkAccept)
    assert decision.reply.mixed_structured_output is True
    assert decision.registered is not None


def test_edge_rejects_accept_without_its_required_mixed_capability() -> None:
    hello = _hello()
    hello.mixed_structured_output = True
    handshake = LwdEdgeHandshake(hello, 0.1)
    accept = LwdLinkAccept(
        link_version=LWD_LINK_PROTOCOL_VERSION,
        instance_id=7,
        dp_rank=0,
        dp_size=1,
        session_id="session-a",
        boot_id="boot-7",
    )

    with pytest.raises(LwdHandshakeError, match="mixed_structured_output"):
        handshake.on_reply(accept)


def test_dynamic_handshake_enforces_mixed_capability() -> None:
    cloud = LwdCloudHandshake(instance_id="cloud-a", dp_rank=0, dp_size=1)
    registration = _dynamic_registration(1)
    cloud.allow_dynamic_edge(registration)
    hello = _dynamic_hello(registration)
    hello.mixed_structured_output = True

    decision = cloud.on_hello(
        lwd_edge_identity(hello.instance_id, 0, hello.session_id), hello
    )

    assert isinstance(decision.reply, LwdLinkReject)
    assert decision.registered is None


def test_cloud_handshake_echoes_its_config_hash_in_the_accept() -> None:
    handshake = LwdCloudHandshake(7, 0, 1, "boot-7", config_hash="sha256:same")
    hello = _hello(config_hash="sha256:same")

    decision = handshake.on_hello(
        lwd_edge_identity(hello.instance_id, hello.dp_rank, hello.session_id),
        hello,
    )

    assert isinstance(decision.reply, LwdLinkAccept)
    assert decision.reply.config_hash == "sha256:same"
    assert decision.registered is not None


def test_cloud_handshake_rejects_a_hello_with_another_config_hash() -> None:
    handshake = LwdCloudHandshake(7, 0, 1, "boot-7", config_hash="sha256:cloud")
    hello = _hello(config_hash="sha256:edge")

    decision = handshake.on_hello(
        lwd_edge_identity(hello.instance_id, hello.dp_rank, hello.session_id),
        hello,
    )

    assert isinstance(decision.reply, LwdLinkReject)
    assert "config.json" in decision.reply.reason
    assert "sha256:edge" in decision.reply.reason
    assert "sha256:cloud" in decision.reply.reason
    assert decision.registered is None


def test_cloud_handshake_cannot_verify_a_legacy_hello() -> None:
    """An older edge sends no hash: the cloud accepts but cannot verify
    the model, exactly as it cannot verify a peer without a manifest."""
    handshake = LwdCloudHandshake(7, 0, 1, "boot-7", config_hash="sha256:cloud")

    decision = handshake.on_hello(
        lwd_edge_identity(3, 0, "session-a"),
        _hello(),
    )

    assert isinstance(decision.reply, LwdLinkAccept)


def test_dynamic_cloud_handshake_rejects_a_hello_with_another_config_hash() -> None:
    """A dynamically registered edge is checked like a static one."""
    cloud = LwdCloudHandshake(
        instance_id="cloud-a", dp_rank=0, dp_size=1, config_hash="sha256:cloud"
    )
    registration = _dynamic_registration(1)
    cloud.allow_dynamic_edge(registration)
    hello = _dynamic_hello(registration, config_hash="sha256:edge")

    decision = cloud.on_hello(
        lwd_edge_identity(hello.instance_id, 0, hello.session_id), hello
    )

    assert isinstance(decision.reply, LwdLinkReject)
    assert "config.json" in decision.reply.reason
    assert "sha256:edge" in decision.reply.reason
    assert "sha256:cloud" in decision.reply.reason
    assert decision.registered is None


def test_edge_handshake_rejects_an_accept_with_another_config_hash() -> None:
    handshake = LwdEdgeHandshake(_hello(config_hash="sha256:edge"), 0.1)

    with pytest.raises(
        LwdHandshakeError, match="config.json.*sha256:cloud.*sha256:edge"
    ):
        handshake.on_reply(
            LwdLinkAccept(
                link_version=LWD_LINK_PROTOCOL_VERSION,
                instance_id=7,
                dp_rank=0,
                dp_size=1,
                session_id="session-a",
                boot_id="boot-7",
                config_hash="sha256:cloud",
            )
        )
    assert handshake.cloud is None


def test_edge_handshake_cannot_verify_a_legacy_accept() -> None:
    handshake = LwdEdgeHandshake(_hello(config_hash="sha256:edge"), 0.1)

    handshake.on_reply(
        LwdLinkAccept(
            link_version=LWD_LINK_PROTOCOL_VERSION,
            instance_id=7,
            dp_rank=0,
            dp_size=1,
            session_id="session-a",
            boot_id="boot-7",
        )
    )

    assert handshake.cloud == LwdPeer(7, 0)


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
