# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replica-backed probe answering on a real KVCacheManager: the view must
report the live hit through the real hit search, and the responder must fall
back to the engine path until the engine thread resyncs the replica."""

from __future__ import annotations

import logging
import queue
import time
from typing import Any

import pytest
import torch

from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_prefix_cache import (
    LwdProbeQueryAdapter,
)
from vllm.v1.lwd_control.control_cloud_scheduler.prefix.lwd_probe_answer import (
    lwd_answer_probe,
)
from vllm.v1.lwd_control.control_cloud_scheduler.prefix.lwd_probe_responder import (
    RESET,
    LwdPrefixIndexReplica,
    LwdProbeResponder,
    LwdReplicaBlockPool,
)
from vllm.v1.lwd_control.lwd_comm.lwd_prefix import LwdPrefixManifest

BLOCK_SIZE = 16


def _digest(index: int) -> bytes:
    return bytes([index]) * 32


def _manager() -> KVCacheManager:
    spec = FullAttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=8, dtype=torch.float16
    )
    config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layers"], spec)],
    )
    return KVCacheManager(
        config,
        max_model_len=BLOCK_SIZE * 16,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
    )


def _manifest(request_id: str = "r") -> LwdPrefixManifest:
    return LwdPrefixManifest(
        request_id=request_id,
        prompt_tokens=3 * BLOCK_SIZE,
        block_size=BLOCK_SIZE,
        full_block_hashes=tuple(_digest(i) for i in range(3)),
    )


def _cache(pool: Any, digest: bytes, block: Any) -> None:
    # cache_full_blocks lands here; the listener hangs off this exact hook.
    pool._insert_block_hash(  # noqa: SLF001
        make_block_hash_with_group_id(digest, 0), block, num_tokens=BLOCK_SIZE
    )


def _replica(manager: KVCacheManager, capacity: int = 4096) -> LwdPrefixIndexReplica:
    replica = LwdPrefixIndexReplica(
        manager.coordinator,
        hash_block_size=manager.block_pool.hash_block_size,
        null_block=manager.block_pool.null_block,
        capacity=capacity,
    )
    replica.attach(manager.block_pool)
    return replica


def _adapter(
    manager: KVCacheManager, replica: LwdPrefixIndexReplica
) -> tuple[LwdProbeQueryAdapter, LwdProbeQueryAdapter]:
    live = LwdProbeQueryAdapter(
        manager=manager,
        hash_block_size=BLOCK_SIZE,
        alignment_tokens=BLOCK_SIZE,
        instance_id="cloud-test",
        cloud_id=0,
    )
    return live, live.with_coordinator(replica.coordinator_view)


def test_replica_view_reports_the_live_hit_through_the_real_search() -> None:
    manager = _manager()
    pool = manager.block_pool
    replica = _replica(manager)
    live, view = _adapter(manager, replica)
    manifest = _manifest()

    assert live.peek(manifest).hit_tokens == 0
    assert view.peek(manifest).hit_tokens == 0

    _cache(pool, _digest(0), pool.blocks[1])
    _cache(pool, _digest(1), pool.blocks[2])
    assert replica.synchronize()
    assert live.peek(manifest).hit_tokens == 2 * BLOCK_SIZE
    assert view.peek(manifest).hit_tokens == 2 * BLOCK_SIZE
    assert view.peek(manifest).block_size == BLOCK_SIZE

    # Evicting the head of the chain shortens the hit on both paths.
    pool._remove_cached_block_hashes(pool.blocks[1])
    assert replica.synchronize()
    assert live.peek(manifest).hit_tokens == 0
    assert view.peek(manifest).hit_tokens == 0


def test_coordinator_view_swaps_only_the_copies() -> None:
    manager = _manager()
    live_pools = [manager.coordinator.block_pool] + [
        item.block_pool for item in manager.coordinator.single_type_managers
    ]
    replica = _replica(manager)
    view = replica.coordinator_view

    assert view is not manager.coordinator
    assert isinstance(view.block_pool, LwdReplicaBlockPool)
    assert all(
        isinstance(item.block_pool, LwdReplicaBlockPool)
        for item in view.single_type_managers
    )
    assert [manager.coordinator.block_pool] + [
        item.block_pool for item in manager.coordinator.single_type_managers
    ] == live_pools


def test_responder_falls_back_until_the_engine_thread_resyncs() -> None:
    manager = _manager()
    pool = manager.block_pool
    replica = _replica(manager, capacity=2)
    _, view = _adapter(manager, replica)
    events: queue.Queue[Any] = queue.Queue()
    responder = LwdProbeResponder(view, replica, events)
    command = {
        "type": "probe",
        "manifest": _manifest("fallback"),
        "reply_key": "fallback#1:0:0:0",
        "engine_index": 0,
        "t_cmd": time.monotonic(),
        "t_wake": time.monotonic(),
    }

    _cache(pool, _digest(0), pool.blocks[1])
    assert responder.answer(command)
    assert events.get_nowait()["result"].hit_tokens == BLOCK_SIZE

    replica.feed.record(RESET, None)
    assert not responder.answer(command), "invalid replica must take the engine path"
    assert events.empty()
    assert replica.resync_if_needed(), "engine thread publishes the snapshot"
    assert replica.resync_if_needed() is False, "nothing left to publish"
    assert responder.answer(command)
    assert events.get_nowait()["result"].hit_tokens == BLOCK_SIZE

    # A full delta queue parks the replica the same way until a snapshot.
    for index in range(3):
        replica.feed.record("insert", ("key", index))
    assert not responder.answer(command)
    assert replica.resync_if_needed()
    assert responder.answer(command)
    assert events.get_nowait()["result"].hit_tokens == BLOCK_SIZE


def test_answer_probe_logs_the_hit_it_answered_from(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    manager = _manager()
    pool = manager.block_pool
    replica = _replica(manager)
    _, view = _adapter(manager, replica)
    _cache(pool, _digest(0), pool.blocks[1])
    _cache(pool, _digest(1), pool.blocks[2])
    assert replica.synchronize()
    now = time.monotonic()
    command = {
        "type": "probe",
        "manifest": _manifest("hit"),
        "reply_key": "hit#1:0:0:0",
        "engine_index": 0,
        "t_cmd": now,
    }

    event = lwd_answer_probe(command, view)

    assert event["result"].hit_tokens == 2 * BLOCK_SIZE


def test_overflowed_replica_recovers_the_full_live_key_set() -> None:
    manager = _manager()
    pool = manager.block_pool
    replica = _replica(manager, capacity=1)
    for index in range(3):
        _cache(pool, _digest(index), pool.blocks[index + 1])
    assert not replica.synchronize(), "deltas beyond capacity cannot be trusted"

    assert replica.resync_if_needed()
    assert replica.synchronize()
    _, view = _adapter(manager, replica)
    # A 48-token prompt can hit at most its first two full blocks ...
    assert view.peek(_manifest()).hit_tokens == 2 * BLOCK_SIZE
    # ... while the third key proves the snapshot, not the lost deltas, fed
    # the replica: no delta ever reached it after the overflow.
    view_pool = replica.coordinator_view.block_pool
    assert view_pool.get_cached_block(_digest(2), [0])
