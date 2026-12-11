# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The allowlist shrink on a LIVE cloud plane (kill-first scale-in): a
removed edge id leaves the handshake allowlist and a RESTARTED member —
a fresh edge process of the same instance id — can never register again:
its HELLO bounces with the not-connected rejection. Real ZMQ on loopback."""

from __future__ import annotations

import time
from typing import Any

import pytest

from vllm.v1.lwd_control.lwd_comm.lwd_control_plane import (
    LwdCloudControlPlane,
    LwdCloudControlPlaneSpec,
    LwdEdgeControlPlane,
    LwdEdgeControlPlaneSpec,
)

_LWD_TEST_HOST = "127.0.0.1"
_PORT_CLOUD = 15690
_LWD_WAIT_S = 15.0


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


def _edge_plane() -> Any:
    return LwdEdgeControlPlane(
        LwdEdgeControlPlaneSpec(
            instance_id=1,
            dp_rank=0,
            dp_size=1,
            cloud_endpoints=(f"tcp://{_LWD_TEST_HOST}:{_PORT_CLOUD}",),
        )
    )


def test_a_restarted_member_cannot_register_after_the_allowlist_shrink() -> None:
    """Kill-first: edge 1's first process registers (the allowlist admits
    it), dies; the shrink removes its id from the allowlist. A FRESH
    process of the same id dials with a new session and its HELLO bounces
    — the removal is permanent at the control plane, no restart of the
    cloud involved."""
    recorder = _Recorder()
    cloud: Any = LwdCloudControlPlane(
        LwdCloudControlPlaneSpec(
            instance_id=0,
            dp_rank=0,
            dp_size=1,
            bind_endpoint=f"tcp://{_LWD_TEST_HOST}:{_PORT_CLOUD}",
            expected_edge_ids=(0, 1),
        )
    )
    edge_first: Any = _edge_plane()
    try:
        cloud.start(recorder)
        edge_first.start(_Recorder())
        # The planned id registers quickly — the contrast for the refusal
        # below (the same machinery, one allowlist entry apart).
        _wait_for(lambda: len(cloud._registered_peers._peers) == 1)
        assert recorder.peers, "edge 1's first process never registered"
    finally:
        edge_first.shutdown()
        cloud.shutdown()

    # The shrink: the id leaves the allowlist (the plane-level mirror of
    # the cloud engine's decrement hook).
    cloud: Any = LwdCloudControlPlane(
        LwdCloudControlPlaneSpec(
            instance_id=0,
            dp_rank=0,
            dp_size=1,
            bind_endpoint=f"tcp://{_LWD_TEST_HOST}:{_PORT_CLOUD}",
            expected_edge_ids=(0, 1),
        )
    )
    assert cloud.disallow_edge(1) is True
    edge_restarted: Any = _edge_plane()
    try:
        recorder = _Recorder()
        cloud.start(recorder)
        edge_restarted.start(_Recorder())
        # A few HELLO retries' worth of time: the first process registered
        # within one retry, and the restarted member's HELLO bounces with
        # the not-connected rejection — no registration, ever.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            assert not recorder.peers, "a removed edge id registered again"
            assert not cloud._registered_peers._peers
            time.sleep(0.1)
    finally:
        edge_restarted.shutdown()
        cloud.shutdown()
