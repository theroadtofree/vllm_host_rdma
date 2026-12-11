# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The cloud handshake allowlist's shrink half (kill-first scale-in): the
mirror of allow_edge. Pure unit tests — the handshake module has no
socket or engine dependency; the loopback proof that a restarted member's
HELLO bounces lives with the plane tests."""

from __future__ import annotations

from vllm.v1.lwd_control.lwd_comm.lwd_handshake import (
    LwdCloudHandshake,
    LwdCloudHandshakeDecision,
)
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import (
    LWD_LINK_PROTOCOL_VERSION,
    LwdLinkAccept,
    LwdLinkHello,
    LwdLinkReject,
    lwd_edge_identity,
)


def _hello(edge_id: int, session: str = "session-a") -> LwdLinkHello:
    return LwdLinkHello(
        link_version=LWD_LINK_PROTOCOL_VERSION,
        instance_id=edge_id,
        dp_rank=0,
        dp_size=1,
        session_id=session,
        runner_kind="v1",
    )


def _decision(
    handshake: LwdCloudHandshake, edge_id: int, session: str = "session-a"
) -> LwdCloudHandshakeDecision:
    return handshake.on_hello(lwd_edge_identity(edge_id, 0, session), _hello(edge_id, session))


def test_disallow_edge_makes_a_hello_bounce_with_the_plan_rejection() -> None:
    handshake = LwdCloudHandshake(0, 0, 1, expected_edge_ids=(0, 1))
    # Edge 1 is planned: its hello registers.
    decision = _decision(handshake, 1)
    assert isinstance(decision.reply, LwdLinkAccept)
    assert decision.registered is not None
    # A second edge process of the same id (fresh session) replaces the
    # session — still admitted while the id stays in the plan.
    decision = _decision(handshake, 1, session="session-b")
    assert isinstance(decision.reply, LwdLinkAccept)
    # The shrink: the id leaves the allowlist and every further hello
    # bounces with the not-connected rejection — the removal is permanent.
    assert handshake.disallow_edge(1) is True
    for session in ("session-b", "session-c"):
        decision = _decision(handshake, 1, session=session)
        assert isinstance(decision.reply, LwdLinkReject)
        assert "not connected to cloud" in decision.reply.reason
    # The surviving edge is untouched.
    decision = _decision(handshake, 0)
    assert isinstance(decision.reply, LwdLinkAccept)


def test_disallow_edge_is_idempotent_and_ignores_unknown_ids() -> None:
    handshake = LwdCloudHandshake(0, 0, 1, expected_edge_ids=(0, 1))
    assert handshake.disallow_edge(2) is True  # never planned: a no-op
    assert handshake.disallow_edge(1) is True
    assert handshake.disallow_edge(1) is True  # replay: a no-op


def test_disallow_edge_refuses_to_empty_a_live_allowlist() -> None:
    """An empty allowlist means "disabled — every id allowed", so
    emptying it would silently OPEN the gate. The last id stays and the
    caller logs; a valid layout never lands here (a surviving cloud keeps
    at least one edge)."""
    handshake = LwdCloudHandshake(0, 0, 1, expected_edge_ids=(1,))
    assert handshake.disallow_edge(1) is False
    # The id stayed: a hello still registers.
    decision = _decision(handshake, 1)
    assert isinstance(decision.reply, LwdLinkAccept)
    # With more than one entry the shrink works again.
    handshake.allow_edge(0)
    assert handshake.disallow_edge(1) is True
    decision = _decision(handshake, 1)
    assert isinstance(decision.reply, LwdLinkReject)
