# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime link removal on the edge control plane (kill-first scale-in,
Phase B): `remove_link` mid-run closes the DEALER on the IO thread at a
poll gap, the handshake and the peer registration drop — the periodic
HELLO to the cloud stops — sends to the retired member refuse, and the
wire-visible link index space never renumbers: a regrown member takes a
fresh index. Real ZMQ sockets on loopback, no engine."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from vllm.config.lwd.topology import LwdConnectionId
from vllm.v1.lwd_control.lwd_comm.lwd_control_plane import (
    LwdCloudControlPlane,
    LwdCloudControlPlaneSpec,
    LwdEdgeControlPlane,
    LwdEdgeControlPlaneSpec,
    LwdPeerNotRegisteredError,
)
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer

_LWD_TEST_HOST = "127.0.0.1"
_PORT_PLANNED = 15680
_PORT_ADDED = 15681
_LWD_WAIT_S = 15.0

ADDED = LwdConnectionId(0, 1, 0)
ADDED_PEER = LwdPeer(1, 0)


class _Recorder:
    def __init__(self) -> None:
        self.peers: list = []
        self.payloads: list = []
        self.fatal: list[str] = []

    def on_peer_up(self, peer) -> None:
        self.peers.append(peer)

    def on_message(self, peer, payload: bytes) -> None:
        self.payloads.append((peer, payload))

    def on_fatal(self, reason: str) -> None:
        self.fatal.append(reason)

    def on_tick(self) -> None:
        return None  # the periodic poll point; nothing to drive here


def _wait_for(predicate, timeout_s: float = _LWD_WAIT_S) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    pytest.fail("condition not reached within the timeout")


def test_removed_link_unregisters_refuses_sends_and_stays_idempotent() -> None:
    """The planned cloud (0) stays; cloud 1 was added at runtime and
    registered. remove_link retires it: the handshake and the peer
    registration drop (the periodic HELLO to that cloud stops with them),
    a directed send refuses with the not-registered error, and a replayed
    removal is a silent no-op."""
    recorder_planned = _Recorder()
    recorder_added = _Recorder()
    cloud_planned = LwdCloudControlPlane(
        LwdCloudControlPlaneSpec(
            instance_id=0,
            dp_rank=0,
            dp_size=1,
            bind_endpoint=f"tcp://{_LWD_TEST_HOST}:{_PORT_PLANNED}",
        )
    )
    cloud_added = LwdCloudControlPlane(
        LwdCloudControlPlaneSpec(
            instance_id=1,
            dp_rank=0,
            dp_size=1,
            bind_endpoint=f"tcp://{_LWD_TEST_HOST}:{_PORT_ADDED}",
        )
    )
    edge: Any = LwdEdgeControlPlane(
        LwdEdgeControlPlaneSpec(
            instance_id=0,
            dp_rank=0,
            dp_size=1,
            cloud_endpoints=(f"tcp://{_LWD_TEST_HOST}:{_PORT_PLANNED}",),
        )
    )
    try:
        sender = edge.start(recorder_planned)
        cloud_planned.start(recorder_planned)
        cloud_added.start(recorder_added)
        _wait_for(lambda: len(edge._registered_peers._peers) == 1)

        done = threading.Event()
        edge.add_link(
            f"tcp://{_LWD_TEST_HOST}:{_PORT_ADDED}", ADDED, 1, done=done
        )
        assert done.wait(_LWD_WAIT_S), "the IO thread never applied add_link"
        _wait_for(lambda: len(edge._registered_peers._peers) == 2)

        removed = threading.Event()
        edge.remove_link(ADDED, done=removed)
        assert removed.wait(_LWD_WAIT_S), "the IO thread never applied remove_link"
        _wait_for(lambda: len(edge._registered_peers._peers) == 1)
        # The handshake is gone with the link: the HELLO tick no longer
        # carries a session for the retired member.
        assert ADDED not in edge._handshakes
        assert ADDED not in edge._link_indices
        with pytest.raises(LwdPeerNotRegisteredError):
            sender.send(ADDED_PEER, b"payload-to-a-removed-member")
        assert recorder_added.payloads == []

        # A replayed decrement retires nothing twice (and still reports
        # done, so fire-and-forget callers never hang).
        replay = threading.Event()
        edge.remove_link(ADDED, done=replay)
        assert replay.wait(_LWD_WAIT_S)
        assert len(edge._registered_peers._peers) == 1
    finally:
        edge.shutdown()
        cloud_planned.shutdown()
        cloud_added.shutdown()


def test_a_regrown_link_takes_a_fresh_wire_index_and_registers_again() -> None:
    """The wire-visible link index never renumbers: removing the added
    link retires its slot (the cloud ROUTER routes the session by that
    index), and a regrown member takes max+1 — a fresh slot, not a reuse
    — then registers and carries payloads like any startup link."""
    recorder_planned = _Recorder()
    recorder_added = _Recorder()
    cloud_planned = LwdCloudControlPlane(
        LwdCloudControlPlaneSpec(
            instance_id=0,
            dp_rank=0,
            dp_size=1,
            bind_endpoint=f"tcp://{_LWD_TEST_HOST}:{_PORT_PLANNED}",
        )
    )
    cloud_added = LwdCloudControlPlane(
        LwdCloudControlPlaneSpec(
            instance_id=1,
            dp_rank=0,
            dp_size=1,
            bind_endpoint=f"tcp://{_LWD_TEST_HOST}:{_PORT_ADDED}",
        )
    )
    edge: Any = LwdEdgeControlPlane(
        LwdEdgeControlPlaneSpec(
            instance_id=0,
            dp_rank=0,
            dp_size=1,
            cloud_endpoints=(f"tcp://{_LWD_TEST_HOST}:{_PORT_PLANNED}",),
        )
    )
    try:
        sender = edge.start(recorder_planned)
        cloud_planned.start(recorder_planned)
        cloud_added.start(recorder_added)
        _wait_for(lambda: len(edge._registered_peers._peers) == 1)

        added = threading.Event()
        edge.add_link(f"tcp://{_LWD_TEST_HOST}:{_PORT_ADDED}", ADDED, 1, done=added)
        assert added.wait(_LWD_WAIT_S)
        _wait_for(lambda: len(edge._registered_peers._peers) == 2)
        first_index = edge._link_indices[ADDED]

        removed = threading.Event()
        edge.remove_link(ADDED, done=removed)
        assert removed.wait(_LWD_WAIT_S)
        _wait_for(lambda: len(edge._registered_peers._peers) == 1)

        regrown = threading.Event()
        edge.add_link(f"tcp://{_LWD_TEST_HOST}:{_PORT_ADDED}", ADDED, 1, done=regrown)
        assert regrown.wait(_LWD_WAIT_S), "the regrow never applied"
        # Survivors never shift and the retired slot is never reused: the
        # planned link keeps index 0, the regrown member takes a FRESH
        # slot (one past the hole its removal left), and the roundtrip
        # works like a startup link's.
        assert edge._link_indices[ADDED] == first_index + 1
        assert edge._link_indices[LwdConnectionId(0, 0, 0)] == 0
        _wait_for(lambda: len(edge._registered_peers._peers) == 2)
        assert sender.send(ADDED_PEER, b"regrown-member-payload")
        _wait_for(lambda: recorder_added.payloads)
    finally:
        edge.shutdown()
        cloud_planned.shutdown()
        cloud_added.shutdown()
