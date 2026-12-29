# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-thread connection lifecycle for dynamic cloud membership."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from vllm.lwd_logger import lwd_logger

from .lwd_protocol import LwdConnectionKey, LwdPrepareRequest


class LwdCloudRuntimeAdapter(Protocol):
    def prepare_connection(
        self, request: LwdPrepareRequest, key: LwdConnectionKey
    ) -> None: ...

    def wait_connection(self, key: LwdConnectionKey) -> None: ...

    def report_ready(self, request: LwdPrepareRequest, dp_idx: int) -> bool: ...

    def retire_requests(self, key: LwdConnectionKey) -> None: ...

    def expire_connection(self, key: LwdConnectionKey) -> None: ...

    def connection_idle(self, key: LwdConnectionKey) -> bool: ...

    def remove_connection(self, key: LwdConnectionKey) -> None: ...

    def revoke_connection(self, key: LwdConnectionKey) -> None: ...

    def report_released(self, request: LwdPrepareRequest, dp_idx: int) -> bool: ...

    def stale_peers(self, timeout_s: float) -> set[str]: ...

    def report_timed_out(self, request: LwdPrepareRequest, dp_idx: int) -> bool: ...


@dataclass
class _LwdCloudConnection:
    request: LwdPrepareRequest
    key: LwdConnectionKey
    created_at: float = field(default_factory=lambda: time.monotonic())
    prepared: bool = False
    registered: bool = False
    waited: bool = False
    ready: bool = False
    draining: bool = False
    expired: bool = False
    removed: bool = False
    revoked: bool = False
    report_pending: bool = False
    timed_out: bool = False


class LwdCloudMembershipRuntime:
    """Own one cloud DP's sessions; no callback runs on the HTTP loop."""

    def __init__(
        self,
        adapter: LwdCloudRuntimeAdapter,
        dp_idx: int,
        *,
        peer_liveness_timeout_s: float | None = None,
    ) -> None:
        self._adapter = adapter
        self._dp_idx = dp_idx
        self._peer_liveness_timeout_s = peer_liveness_timeout_s
        self._connections: dict[LwdConnectionKey, _LwdCloudConnection] = {}

    def key(self, request: LwdPrepareRequest) -> LwdConnectionKey:
        return LwdConnectionKey(request.edge_name, request.cloud_name, self._dp_idx)

    def prepare(self, request: LwdPrepareRequest) -> None:
        key = self.key(request)
        if self._dp_idx not in request.dp_indices:
            return
        existing = self._connections.get(key)
        if existing is not None:
            if existing.request != request:
                if not (existing.draining and existing.removed and existing.revoked):
                    raise ValueError("[LWD] a connection cannot change its session")
                # DP0 accepts a replacement only after every DP released the
                # old session; its local acknowledgement may still be in flight.
            elif existing.draining:
                raise ValueError("[LWD] a DRAINING connection cannot be reused")
            else:
                return
        self._connections[key] = _LwdCloudConnection(request, key)
        lwd_logger.info(
            "[LWD] dynamic link prepare cloud=%s edge=%s session=%s "
            "dp=%d replacement=%s",
            request.cloud_name,
            request.edge_name,
            request.session,
            self._dp_idx,
            existing is not None,
        )
        self._advance(key)

    def note_registered(self, key: LwdConnectionKey) -> None:
        connection = self._connections.get(key)
        if connection is None or connection.draining:
            return
        connection.registered = True
        self._advance(key)

    def note_ready_reported(self, key: LwdConnectionKey) -> None:
        connection = self._connections.get(key)
        if connection is None or connection.draining or not connection.report_pending:
            return
        connection.report_pending = False
        lwd_logger.info(
            "[LWD] dynamic link ready cloud=%s edge=%s session=%s dp=%d "
            "elapsed_ms=%.0f",
            key.cloud_name,
            key.edge_name,
            connection.request.session,
            self._dp_idx,
            (time.monotonic() - connection.created_at) * 1000.0,
        )
        connection.ready = True

    def note_ready_report_failed(self, key: LwdConnectionKey) -> None:
        connection = self._connections.get(key)
        if connection is not None and not connection.draining:
            connection.report_pending = False

    def note_released_reported(self, key: LwdConnectionKey) -> None:
        connection = self._connections.get(key)
        if connection is not None and connection.draining and connection.report_pending:
            lwd_logger.info(
                "[LWD] dynamic link released cloud=%s edge=%s session=%s dp=%d "
                "reason=%s elapsed_ms=%.0f",
                key.cloud_name,
                key.edge_name,
                connection.request.session,
                self._dp_idx,
                "timeout" if connection.timed_out else "release",
                (time.monotonic() - connection.created_at) * 1000.0,
            )
            self._connections.pop(key, None)

    def note_release_report_failed(self, key: LwdConnectionKey) -> None:
        connection = self._connections.get(key)
        if connection is not None and connection.draining:
            connection.report_pending = False

    def release(self, request: LwdPrepareRequest) -> None:
        key = self.key(request)
        connection = self._connections.get(key)
        if connection is None:
            lwd_logger.debug(
                "[LWD] ignoring release for inactive session %s session=%s",
                key,
                request.session,
            )
            return
        if connection.request != request:
            lwd_logger.debug(
                "[LWD] ignoring release for fenced session %s session=%s",
                key,
                request.session,
            )
            return
        if connection.draining:
            return
        connection.draining = True
        # [drain-trace] error level on purpose: the default log config only
        # shows error, and these transition markers make the release flow
        # observable end to end during network-break reproduction.
        lwd_logger.error("[drain-trace] drain START (release command) key=%s", key)
        self._adapter.retire_requests(key)
        self._drain(key)

    def handle(self, command: dict[str, Any]) -> None:
        command_type = command.get("type")
        if command_type in ("prepare", "release"):
            request = command["request"]
            if not isinstance(request, LwdPrepareRequest):
                raise TypeError("[LWD] membership command requires a PREPARE request")
            if self._dp_idx not in request.dp_indices:
                return
            if command_type == "prepare":
                self.prepare(request)
            else:
                self.release(request)
            return
        if command_type != "membership_report_result":
            return
        if command.get("dp_idx") != self._dp_idx:
            return
        request = command.get("request")
        if not isinstance(request, LwdPrepareRequest):
            raise TypeError("[LWD] membership acknowledgement requires a request")
        key = self.key(request)
        connection = self._connections.get(key)
        if connection is None or connection.request != request:
            return
        kind = command.get("kind")
        succeeded = command.get("ok") is True
        if kind == "membership_ready":
            if succeeded:
                self.note_ready_reported(key)
            else:
                self.note_ready_report_failed(key)
        elif kind in ("membership_released", "membership_timeout"):
            if succeeded:
                self.note_released_reported(key)
            else:
                self.note_release_report_failed(key)

    def is_ready(self, key: LwdConnectionKey) -> bool:
        connection = self._connections.get(key)
        return connection is not None and connection.ready and not connection.draining

    def is_draining(self, key: LwdConnectionKey) -> bool:
        connection = self._connections.get(key)
        return connection is not None and connection.draining

    def poll(self) -> None:
        if self._peer_liveness_timeout_s is not None:
            stale_edges = self._adapter.stale_peers(self._peer_liveness_timeout_s)
            now = time.monotonic()
            for key, connection in tuple(self._connections.items()):
                preconnect_timed_out = (
                    not connection.registered
                    and now - connection.created_at >= self._peer_liveness_timeout_s
                )
                if key.edge_name not in stale_edges and not preconnect_timed_out:
                    continue
                connection.timed_out = True
                if connection.draining:
                    continue
                connection.draining = True
                # [drain-trace] error level on purpose (see release()).
                lwd_logger.error(
                    "[drain-trace] drain START (peer timed out) key=%s", key
                )
                lwd_logger.warning(
                    "[LWD] dynamic cloud peer timed out cloud=%s edge=%s "
                    "session=%s dp=%d reason=%s after=%.1fs",
                    key.cloud_name,
                    key.edge_name,
                    connection.request.session,
                    self._dp_idx,
                    (
                        "preconnect_unregistered"
                        if preconnect_timed_out
                        else "stale_peer"
                    ),
                    self._peer_liveness_timeout_s,
                )
                self._adapter.retire_requests(key)
        for key in tuple(self._connections):
            connection = self._connections.get(key)
            if connection is None:
                continue
            if connection.draining:
                self._drain(key)
            else:
                self._advance(key)

    def _advance(self, key: LwdConnectionKey) -> None:
        connection = self._connections.get(key)
        if (
            connection is None
            or connection.draining
            or connection.ready
            or connection.report_pending
        ):
            return
        try:
            if not connection.prepared:
                self._adapter.prepare_connection(connection.request, key)
                connection.prepared = True
            if not connection.registered:
                return
            if not connection.waited:
                self._adapter.wait_connection(key)
                connection.waited = True
            if self._adapter.report_ready(connection.request, self._dp_idx):
                lwd_logger.info(
                    "[LWD] dynamic link ready cloud=%s edge=%s session=%s dp=%d "
                    "elapsed_ms=%.0f",
                    key.cloud_name,
                    key.edge_name,
                    connection.request.session,
                    self._dp_idx,
                    (time.monotonic() - connection.created_at) * 1000.0,
                )
                connection.ready = True
            else:
                connection.report_pending = True
        except Exception:
            lwd_logger.exception("[LWD] dynamic cloud connection is not READY: %s", key)

    def _drain(self, key: LwdConnectionKey) -> None:
        connection = self._connections.get(key)
        if connection is None or not connection.draining or connection.report_pending:
            return
        try:
            if not connection.removed:
                if not self._adapter.connection_idle(key):
                    if not connection.timed_out:
                        # [drain-trace] error level on purpose: the silent
                        # wait-for-idle return is where a drain can sit
                        # invisibly -- one line each poll cycle while it
                        # waits makes that state observable.
                        lwd_logger.error(
                            "[drain-trace] drain WAITING for idle key=%s "
                            "(requests not quiesced yet)",
                            key,
                        )
                        return
                    if not connection.expired:
                        self._adapter.expire_connection(key)
                        connection.expired = True
                self._adapter.remove_connection(key)
                connection.removed = True
            if not connection.revoked:
                self._adapter.revoke_connection(key)
                connection.revoked = True
            if connection.timed_out:
                completed = self._adapter.report_timed_out(
                    connection.request, self._dp_idx
                )
            else:
                completed = self._adapter.report_released(
                    connection.request, self._dp_idx
                )
            if completed:
                lwd_logger.info(
                    "[LWD] dynamic link released cloud=%s edge=%s session=%s "
                    "dp=%d reason=%s elapsed_ms=%.0f",
                    key.cloud_name,
                    key.edge_name,
                    connection.request.session,
                    self._dp_idx,
                    "timeout" if connection.timed_out else "release",
                    (time.monotonic() - connection.created_at) * 1000.0,
                )
                self._connections.pop(key, None)
                lwd_logger.error("[drain-trace] drain COMPLETE key=%s", key)
            else:
                connection.report_pending = True
                lwd_logger.error(
                    "[drain-trace] drain report pending key=%s (reporting "
                    "not completed; connection popped once it lands)",
                    key,
                )
        except Exception:
            lwd_logger.exception(
                "[LWD] dynamic cloud connection stays DRAINING: %s", key
            )
