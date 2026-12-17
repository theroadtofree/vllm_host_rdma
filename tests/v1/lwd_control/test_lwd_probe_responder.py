# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Off-thread probe answering: index feed consistency, replica pool parity
against a live BlockPool, and reply parity with the engine-thread path."""

from __future__ import annotations

import queue
import time
from typing import Any

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_control import (
    LwdCloudControlProcessor,
    lwd_answer_probe,
)
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_prefix_cache import (
    LwdProbeQueryAdapter,
)
from vllm.v1.lwd_control.control_cloud_scheduler.prefix.lwd_probe_responder import (
    INSERT,
    REMOVE,
    RESET,
    LwdPrefixIndexFeed,
    LwdProbeResponder,
    LwdReplicaBlockPool,
)
from vllm.v1.lwd_control.lwd_comm.lwd_prefix import LwdPrefixManifest

BLOCK_SIZE = 16


def _digest(index: int) -> bytes:
    return bytes([index]) * 32


def _placement_only_query() -> LwdProbeQueryAdapter:
    # A placement-only cloud never consults the coordinator, so no manager is
    # needed to build the real adapter.
    return LwdProbeQueryAdapter(
        manager=None,  # type: ignore[arg-type]
        hash_block_size=BLOCK_SIZE,
        alignment_tokens=BLOCK_SIZE,
        instance_id="cloud-test",
        cloud_id=0,
        prefix_caching=False,
        coordinator=object(),
    )


def _probe_command(request_id: str = "r") -> dict[str, Any]:
    now = time.monotonic()
    return {
        "type": "probe",
        "manifest": LwdPrefixManifest(
            request_id=request_id,
            prompt_tokens=3 * BLOCK_SIZE,
            block_size=BLOCK_SIZE,
            full_block_hashes=tuple(_digest(i) for i in range(3)),
        ),
        "reply_key": f"{request_id}#1:0:0:1",
        "engine_index": 1,
        "t_cmd": now - 0.02,
        "t_wake": now - 0.01,
    }


def test_feed_applies_deltas_and_recovers_only_after_a_snapshot() -> None:
    feed = LwdPrefixIndexFeed(capacity=2)
    replica: set[Any] = set()

    feed.record(INSERT, "a")
    assert feed.apply(replica)
    assert replica == {"a"}
    feed.record(REMOVE, "a")
    feed.record(INSERT, "b")
    assert feed.apply(replica)
    assert replica == {"b"}

    # Three deltas into a capacity-2 feed overflow: the replica may hold the
    # first two, but it must not be answered from until a full snapshot
    # replaces the deltas.
    feed.record(INSERT, "c")
    feed.record(INSERT, "d")
    feed.record(INSERT, "e")
    assert feed.overflowed
    assert not feed.apply(replica)
    feed.record(INSERT, "f")
    assert not feed.apply(replica)

    feed.publish_snapshot(["s1", "s2"])
    assert not feed.overflowed
    assert feed.apply(replica)
    assert replica == {"s1", "s2"}
    assert feed.epoch == 1

    # A reset drops the whole map: the replica is invalid again even though
    # the delta queue is empty.
    feed.record(RESET, None)
    assert not feed.apply(replica)


def test_replica_pool_mirrors_live_block_pool_through_the_listener() -> None:
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=BLOCK_SIZE)
    feed = LwdPrefixIndexFeed()
    pool.cached_block_hash_listener = feed.record
    replica: set[Any] = set()
    facade = LwdReplicaBlockPool(replica, pool.hash_block_size, pool.null_block)
    cached, evicted, missing = _digest(1), _digest(2), _digest(3)

    # cache_full_blocks lands here; the listener hangs off this exact hook.
    pool._insert_block_hash(  # noqa: SLF001
        make_block_hash_with_group_id(cached, 0), pool.blocks[1], num_tokens=BLOCK_SIZE
    )
    pool._insert_block_hash(  # noqa: SLF001
        make_block_hash_with_group_id(evicted, 0), pool.blocks[2], num_tokens=BLOCK_SIZE
    )
    pool._remove_cached_block_hashes(pool.blocks[2])  # noqa: SLF001
    assert feed.apply(replica)

    assert facade.get_cached_block(cached, [0]) is not None
    assert pool.get_cached_block(cached, [0]) is not None
    assert facade.get_cached_block(evicted, [0]) is None
    assert facade.get_cached_block(missing, [0]) is None
    assert facade.get_cached_block(cached, [0, 1]) is None  # group 1 was never cached

    pool.reset_prefix_cache()
    assert not feed.apply(replica), "a reset must invalidate the replica"
    assert facade.get_cached_block(cached, [0]) is not None, "stale until resync"
    feed.publish_snapshot(pool.cached_block_hash_to_block.snapshot_keys())
    assert feed.apply(replica)
    assert facade.get_cached_block(cached, [0]) is None


def test_answer_probe_is_identical_on_both_paths() -> None:
    query = _placement_only_query()
    command = _probe_command()

    engine_event = lwd_answer_probe(command, query)
    threaded_event = lwd_answer_probe(command, query)

    assert engine_event["ok"] and threaded_event["ok"]
    assert engine_event["result"] == threaded_event["result"]
    assert threaded_event["result"].hit_tokens == 0
    assert engine_event["result"].cloud_id == 0
    assert engine_event == threaded_event
    assert threaded_event["engine_index"] == 1
    assert threaded_event["request_id"] == "r#1:0:0:1"


def test_answer_probe_expires_before_peeking() -> None:
    query = _placement_only_query()
    command = _probe_command("expired")
    command["deadline"] = time.monotonic() - 1.0

    event = lwd_answer_probe(command, query)

    assert not event["ok"]
    assert event["error"] == "probe command expired"
    assert event["request_id"] == "expired#1:0:0:1"


def test_processor_poll_answers_probes_on_the_engine_thread() -> None:
    pending: queue.Queue[Any] = queue.Queue()
    events: queue.Queue[Any] = queue.Queue()
    pending.put(_probe_command("poll"))

    assert LwdCloudControlProcessor(pending, events).poll(_placement_only_query()) == 1

    assert events.get_nowait()["ok"]


def test_responder_answers_placement_only_probes_and_declines_others() -> None:
    events: queue.Queue[Any] = queue.Queue()
    responder = LwdProbeResponder(_placement_only_query(), None, events)

    assert responder.answer(_probe_command("threaded"))
    event = events.get_nowait()
    assert event["ok"] and event["result"].hit_tokens == 0
    assert not responder.answer({"type": "usage_start", "request_id": "r"})
    assert events.empty()
