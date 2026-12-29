# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded, request-triggered edge-to-cloud DP connections."""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict, deque
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Literal, Protocol

from .lwd_protocol import (
    LwdCloudDescriptor,
    LwdCloudMembership,
    LwdConnectionKey,
    LwdRemoteReleaseError,
)
from .lwd_sessions import LwdEdgeView

LWD_ON_DEMAND_MAX_CONNECTIONS = 32
LWD_ON_DEMAND_REQUEST_WAIT_TIMEOUT_S = 15.0
LWD_ON_DEMAND_DRAIN_TIMEOUT_S = 5.0


class LwdOnDemandLifecycle(Protocol):
    def connect(
        self, key: LwdConnectionKey, descriptor: LwdCloudDescriptor
    ) -> LwdEdgeView: ...

    def release(self, view: LwdEdgeView, *, drain_timeout_s: float) -> None: ...


@dataclass
class _LwdPoolEntry:
    key: LwdConnectionKey
    descriptor: LwdCloudDescriptor
    state: Literal["connecting", "ready", "draining"]
    ready: asyncio.Future[LwdConnectionKey]
    drained: asyncio.Future[None]
    view: LwdEdgeView | None = None
    pins: int = 0
    operation: asyncio.Task[None] | None = None
    incarnation_invalidated: bool = False


@dataclass
class LwdOnDemandConnectionPool:
    edge_name: str
    lifecycle: LwdOnDemandLifecycle
    max_connections: int = LWD_ON_DEMAND_MAX_CONNECTIONS
    request_wait_timeout_s: float = LWD_ON_DEMAND_REQUEST_WAIT_TIMEOUT_S
    drain_timeout_s: float = LWD_ON_DEMAND_DRAIN_TIMEOUT_S
    _entries: OrderedDict[LwdConnectionKey, _LwdPoolEntry] = field(
        default_factory=OrderedDict, init=False
    )
    _capacity_waiters: deque[asyncio.Future[None]] = field(
        default_factory=deque, init=False
    )
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _closed: bool = field(default=False, init=False)
    _loop: asyncio.AbstractEventLoop | None = field(default=None, init=False)
    _revoked_sessions: dict[LwdConnectionKey, str] = field(
        default_factory=dict, init=False
    )

    def __post_init__(self) -> None:
        if self.max_connections < 1:
            raise ValueError("[LWD] max_connections must be positive")
        if self.request_wait_timeout_s <= 0:
            raise ValueError("[LWD] request_wait_timeout_s must be positive")
        if self.drain_timeout_s < 0:
            raise ValueError("[LWD] drain_timeout_s must be non-negative")

    @property
    def ready_keys(self) -> tuple[tuple[str, int], ...]:
        return tuple(
            (key.cloud_name, key.dp_idx)
            for key, entry in self._entries.items()
            if entry.state == "ready"
        )

    async def ensure_link(
        self, cloud_name: str, dp_idx: int, membership: LwdCloudMembership
    ) -> LwdConnectionKey:
        key = LwdConnectionKey(self.edge_name, cloud_name, dp_idx)
        descriptor = membership.to_descriptor(cloud_name, dp_idx)
        capacity_waiter: asyncio.Future[None] | None = None
        resumed = False
        loop = asyncio.get_running_loop()
        self._loop = loop
        deadline = loop.time() + self.request_wait_timeout_s
        while True:
            wait: asyncio.Future[None] | asyncio.Future[LwdConnectionKey] | None = None
            async with self._lock:
                if self._closed:
                    raise RuntimeError("[LWD] on-demand connection pool is closed")
                if (
                    resumed
                    and capacity_waiter is not None
                    and capacity_waiter in self._capacity_waiters
                ):
                    self._capacity_waiters.remove(capacity_waiter)
                entry = self._entries.get(key)
                if entry is not None:
                    self._invalidate_entry_locked(
                        entry, self._revoked_sessions.get(key)
                    )
                    if entry.descriptor != descriptor and entry.state != "connecting":
                        entry.incarnation_invalidated = True
                        if entry.state == "ready":
                            entry.state = "draining"
                            entry.operation = asyncio.create_task(self._release(entry))
                    if entry.state == "ready":
                        self._entries.move_to_end(key)
                        return key
                    wait = entry.ready if entry.state == "connecting" else entry.drained
                elif len(self._entries) < self.max_connections and (
                    not self._capacity_waiters or resumed
                ):
                    entry = self._new_entry(key, descriptor, "connecting")
                    self._entries[key] = entry
                    entry.operation = asyncio.create_task(self._connect(entry))
                    wait = entry.ready
                else:
                    victim = next(
                        (
                            candidate
                            for candidate in self._entries.values()
                            if candidate.state == "ready" and candidate.pins == 0
                        ),
                        None,
                    )
                    if victim is not None and (not self._capacity_waiters or resumed):
                        victim.state = "draining"
                        victim.operation = asyncio.create_task(self._release(victim))
                        wait = victim.drained
                    else:
                        if capacity_waiter is None or capacity_waiter.done():
                            replacement = asyncio.get_running_loop().create_future()
                            if resumed:
                                self._capacity_waiters.appendleft(replacement)
                            else:
                                self._capacity_waiters.append(replacement)
                            capacity_waiter = replacement
                        wait = capacity_waiter
                        resumed = False
            assert wait is not None
            try:
                timeout = max(0.0, deadline - loop.time())
                await asyncio.wait_for(asyncio.shield(wait), timeout)
            except TimeoutError as exc:
                if wait is capacity_waiter:
                    self._discard_waiter(capacity_waiter)
                    raise TimeoutError(
                        f"[LWD] timed out waiting for on-demand capacity for {key}"
                    ) from exc
                raise TimeoutError(
                    f"[LWD] timed out waiting for on-demand link {key}"
                ) from exc
            except asyncio.CancelledError:
                if wait is capacity_waiter:
                    self._discard_waiter(capacity_waiter)
                raise
            if wait is capacity_waiter:
                resumed = True

    def invalidate(self, key: LwdConnectionKey, session_id: str) -> None:
        """Invalidate one session from the control-plane IO thread."""
        if self._closed:
            return
        self._revoked_sessions[key] = session_id
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(self._start_invalidation, key, session_id)

    def _start_invalidation(self, key: LwdConnectionKey, session_id: str) -> None:
        asyncio.create_task(self._invalidate(key, session_id))

    async def _invalidate(self, key: LwdConnectionKey, session_id: str) -> None:
        async with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._invalidate_entry_locked(entry, session_id)

    def _invalidate_entry_locked(
        self, entry: _LwdPoolEntry, session_id: str | None
    ) -> None:
        if session_id is None or entry.state == "draining":
            return
        if entry.view is not None and entry.view.session != session_id:
            if self._revoked_sessions.get(entry.key) == session_id:
                self._revoked_sessions.pop(entry.key, None)
            return
        if entry.state == "ready":
            entry.incarnation_invalidated = True
            entry.state = "draining"
            entry.operation = asyncio.create_task(self._release(entry))

    @contextmanager
    def pin(self, key: LwdConnectionKey) -> Iterator[None]:
        entry = self._entries.get(key)
        if entry is None or entry.state != "ready":
            raise ValueError(f"[LWD] cannot pin a connection that is not ready: {key}")
        loop = asyncio.get_running_loop()
        owner_thread = threading.get_ident()
        entry.pins += 1
        try:
            yield
        finally:
            if threading.get_ident() == owner_thread:
                self._unpin(entry)
            else:
                try:
                    loop.call_soon_threadsafe(self._unpin, entry)
                except RuntimeError:
                    self._unpin(entry)

    def _unpin(self, entry: _LwdPoolEntry) -> None:
        entry.pins -= 1
        if entry.pins == 0:
            self._wake_capacity_waiter()

    async def close(self) -> None:
        async with self._lock:
            self._closed = True
            self._fail_capacity_waiters()
        while True:
            async with self._lock:
                operations = []
                for entry in self._entries.values():
                    if entry.state == "ready":
                        entry.state = "draining"
                        entry.operation = asyncio.create_task(self._release(entry))
                    if entry.operation is not None:
                        operations.append(entry.operation)
                if not operations:
                    return
            await asyncio.gather(*operations, return_exceptions=True)

    def _new_entry(
        self,
        key: LwdConnectionKey,
        descriptor: LwdCloudDescriptor,
        state: Literal["connecting", "ready", "draining"],
    ) -> _LwdPoolEntry:
        loop = asyncio.get_running_loop()
        return _LwdPoolEntry(
            key=key,
            descriptor=descriptor,
            state=state,
            ready=loop.create_future(),
            drained=loop.create_future(),
        )

    async def _connect(self, entry: _LwdPoolEntry) -> None:
        try:
            view = await asyncio.to_thread(
                self.lifecycle.connect, entry.key, entry.descriptor
            )
        except Exception as exc:
            async with self._lock:
                if self._entries.get(entry.key) is entry:
                    self._entries.pop(entry.key)
                if not entry.ready.done():
                    entry.ready.set_exception(exc)
                    entry.ready.exception()
                self._wake_capacity_waiter()
            return
        async with self._lock:
            entry.view = view
            revoked_session = self._revoked_sessions.get(entry.key)
            if revoked_session is not None and revoked_session == view.session:
                entry.incarnation_invalidated = True
                entry.state = "draining"
                entry.operation = asyncio.create_task(self._release(entry))
                if not entry.ready.done():
                    entry.ready.set_exception(
                        RuntimeError(
                            "[LWD] cloud session was revoked while connecting: "
                            f"{entry.key}"
                        )
                    )
                    entry.ready.exception()
                return
            if revoked_session is not None:
                self._revoked_sessions.pop(entry.key, None)
            entry.state = "ready"
            self._entries.move_to_end(entry.key)
            if not entry.ready.done():
                entry.ready.set_result(entry.key)
            self._wake_capacity_waiter()

    async def _release(self, entry: _LwdPoolEntry) -> None:
        error: Exception | None = None
        try:
            assert entry.view is not None
            await asyncio.to_thread(
                self.lifecycle.release,
                entry.view,
                drain_timeout_s=self.drain_timeout_s,
            )
        except Exception as exc:
            if not (
                entry.incarnation_invalidated and isinstance(exc, LwdRemoteReleaseError)
            ):
                error = exc
        async with self._lock:
            if self._entries.get(entry.key) is entry:
                self._entries.pop(entry.key)
            revoked_session = self._revoked_sessions.get(entry.key)
            if (
                entry.view is not None
                and revoked_session is not None
                and revoked_session == entry.view.session
            ):
                self._revoked_sessions.pop(entry.key, None)
            if not entry.drained.done():
                if error is None:
                    entry.drained.set_result(None)
                else:
                    entry.drained.set_exception(error)
                    entry.drained.exception()
            if error is not None:
                self._wake_capacity_waiter()

    def _discard_waiter(self, waiter: asyncio.Future[None] | None) -> None:
        if waiter is None:
            return
        with suppress(ValueError):
            self._capacity_waiters.remove(waiter)
        if not waiter.done():
            waiter.cancel()

    def _wake_capacity_waiter(self) -> None:
        while self._capacity_waiters:
            waiter = self._capacity_waiters[0]
            if not waiter.done():
                waiter.set_result(None)
                return
            self._capacity_waiters.popleft()

    def _fail_capacity_waiters(self) -> None:
        while self._capacity_waiters:
            waiter = self._capacity_waiters.popleft()
            if not waiter.done():
                waiter.set_exception(
                    RuntimeError("[LWD] on-demand connection pool is closed")
                )
