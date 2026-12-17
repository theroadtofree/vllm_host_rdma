# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Off-engine-thread prefix probe answering from a cached-block-hash replica.

The engine thread owns ``BlockPool.cached_block_hash_to_block`` and reports
every key insert / removal / reset to a :class:`LwdPrefixIndexFeed`. The
coordination wake thread (``lwd-ctrl-wake``) drains that feed into a ``set``
replica and runs the real coordinator hit search against a shallow copy whose
block pool is a facade over the replica (:class:`LwdPrefixIndexReplica`). A
probe answer is a routing hint only: ``reserve()`` on the engine thread
recomputes the hit against the live map and stays authoritative, so a replica
that lags by a few operations costs hit quality, never correctness.
"""

from __future__ import annotations

import copy
import queue
import threading
from typing import TYPE_CHECKING, Any

from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.lwd_control.control_cloud_scheduler.prefix.lwd_probe_answer import (
    lwd_answer_probe,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from vllm.v1.core.block_pool import BlockHashWithGroupId, BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock

INSERT = "insert"
REMOVE = "remove"
RESET = "reset"

# One step changes a handful of cached hashes; the bound only decides how far
# a stalled responder may fall behind before a full snapshot is cheaper than
# replaying deltas.
PREFIX_INDEX_FEED_CAPACITY = 4096


class LwdPrefixIndexFeed:
    """Bounded single-writer feed of cached-hash changes.

    The engine thread records; the responder thread applies. A full queue (or
    a reset of the whole map) parks the feed until the engine thread publishes
    a full key snapshot from its next poll point; until then :meth:`apply`
    reports the replica invalid and probes take the engine-thread path.
    """

    def __init__(self, capacity: int = PREFIX_INDEX_FEED_CAPACITY) -> None:
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=capacity)
        self._overflow = threading.Event()
        self._epoch = 0

    @property
    def epoch(self) -> int:
        """Number of full snapshots published so far."""
        return self._epoch

    @property
    def overflowed(self) -> bool:
        return self._overflow.is_set()

    @property
    def backlog(self) -> int:
        return self._queue.qsize()

    def record(self, op: str, key: BlockHashWithGroupId | None) -> None:
        """Engine thread (BlockPool listener): one cached-hash change."""
        if op == RESET:
            self._overflow.set()
            return
        try:
            self._queue.put_nowait((op, key))
        except queue.Full:
            self._overflow.set()

    def publish_snapshot(self, keys: Iterable[BlockHashWithGroupId]) -> None:
        """Engine thread: replace the deltas the replica can no longer trust
        with the full key set.

        The snapshot is queued before the epoch advances and the overflow flag
        clears. A responder that drained the queue before the snapshot landed
        sees the epoch change and drains again, so it never answers from a
        stale replica behind a cleared flag.
        """
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put_nowait(list(keys))
        self._epoch += 1
        self._overflow.clear()

    def apply(self, replica: set[BlockHashWithGroupId]) -> bool:
        """Responder thread: bring ``replica`` up to date.

        Returns:
            False when the replica is invalid (overflow pending a snapshot);
            the caller must not answer from it.

        """
        if self._overflow.is_set():
            return False
        while True:
            epoch = self._epoch
            self._drain(replica)
            if self._overflow.is_set():
                return False
            if epoch == self._epoch:
                return True

    def _drain(self, replica: set[BlockHashWithGroupId]) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, list):
                replica.clear()
                replica.update(item)
            elif item[0] == INSERT:
                replica.add(item[1])
            else:
                replica.discard(item[1])


class LwdReplicaBlock:
    """Stand-in for a cached block in probe replies; the probe drops blocks."""

    __slots__ = ("block_id", "is_null")

    def __init__(self) -> None:
        self.block_id = -1
        self.is_null = False


class LwdReplicaBlockPool:
    """The BlockPool read surface the hit search uses, over the replica.

    Hit search only asks which hashes are cached; every other pool attribute
    it touches (``hash_block_size``, ``null_block``) is fixed configuration.
    """

    def __init__(
        self,
        replica: set[BlockHashWithGroupId],
        hash_block_size: int,
        null_block: KVCacheBlock,
    ) -> None:
        self._replica = replica
        self._hit = LwdReplicaBlock()
        self.hash_block_size = hash_block_size
        self.null_block = null_block

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        keys = [
            make_block_hash_with_group_id(block_hash, group_id)
            for group_id in kv_cache_group_ids
        ]
        if any(key not in self._replica for key in keys):
            return None
        return [self._hit] * len(keys)  # type: ignore[list-item]


def _build_coordinator_view(coordinator: Any, pool: LwdReplicaBlockPool) -> Any:
    """Shallow copy of the coordinator and its managers with the replica pool
    in place of the live one, so the real hit-search code runs unchanged.

    Everything the hit path reads on these objects is fixed after construction
    (group layout, block sizes, alignment, eagle flags); the pool is the only
    mutable input and the copy replaces it.
    """
    view = copy.copy(coordinator)
    view.block_pool = pool
    managers = []
    for manager in coordinator.single_type_managers:
        manager_view = copy.copy(manager)
        manager_view.block_pool = pool
        managers.append(manager_view)
    view.single_type_managers = managers
    return view


class LwdPrefixIndexReplica:
    """Feed, replica set and the coordinator view over them; one per cloud DP."""

    def __init__(
        self,
        coordinator: Any,
        *,
        hash_block_size: int,
        null_block: KVCacheBlock,
        capacity: int = PREFIX_INDEX_FEED_CAPACITY,
    ) -> None:
        self.feed = LwdPrefixIndexFeed(capacity)
        self._replica: set[BlockHashWithGroupId] = set()
        pool = LwdReplicaBlockPool(self._replica, hash_block_size, null_block)
        self.coordinator_view = _build_coordinator_view(coordinator, pool)
        self._block_pool: BlockPool | None = None

    def attach(self, block_pool: BlockPool) -> None:
        """Engine thread: start receiving the pool's cached-hash changes and
        seed the replica from the current key set, so an attach after the
        cache has warmed up cannot silently under-report."""
        self._block_pool = block_pool
        block_pool.cached_block_hash_listener = self.feed.record
        self.feed.publish_snapshot(
            block_pool.cached_block_hash_to_block.snapshot_keys()
        )

    def synchronize(self) -> bool:
        """Responder thread: apply pending changes; False = answer elsewhere."""
        return self.feed.apply(self._replica)

    def resync_if_needed(self) -> bool:
        """Engine thread poll point: publish a full snapshot after an overflow."""
        if self._block_pool is None or not self.feed.overflowed:
            return False
        self.feed.publish_snapshot(
            self._block_pool.cached_block_hash_to_block.snapshot_keys()
        )
        return True


class LwdProbeResponder:
    """Answers probe commands on the coordination wake thread, off the engine
    step."""

    def __init__(
        self,
        query: Any,
        replica: LwdPrefixIndexReplica | None,
        event_queue: Any,
    ) -> None:
        self._query = query
        self._replica = replica
        self._event_queue = event_queue

    def answer(self, command: dict[str, Any]) -> bool:
        """Reply to ``command``; False when it must take the engine-thread
        path instead (not a probe, or the replica is invalid)."""
        if command.get("type") != "probe":
            return False
        if self._replica is not None and not self._replica.synchronize():
            return False
        self._event_queue.put(lwd_answer_probe(command, self._query))
        return True
