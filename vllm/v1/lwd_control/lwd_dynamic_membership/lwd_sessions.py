# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local membership state; no other instance participates in these decisions."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum

from .lwd_protocol import LwdCloudDescriptor, LwdPrepareRequest


class LwdMembershipError(RuntimeError):
    pass


class LwdSessionState(str, Enum):
    PRECONNECTING = "PRECONNECTING"
    READY = "READY"
    DRAINING = "DRAINING"
    DOWN = "DOWN"


class LwdSessionVerdict(str, Enum):
    """Edge-side reconciliation verdict for a READY cloud session."""

    LIVE = "LIVE"
    GONE = "GONE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class LwdPrepareResponse:
    status: LwdSessionState
    session: str


@dataclass
class _LwdCloudSession:
    request: LwdPrepareRequest
    ready_dps: set[int] = field(default_factory=set)
    released_dps: set[int] = field(default_factory=set)
    draining: bool = False

    @property
    def status(self) -> LwdSessionState:
        if self.draining:
            return LwdSessionState.DRAINING
        if len(self.ready_dps) == len(self.request.dp_indices):
            return LwdSessionState.READY
        return LwdSessionState.PRECONNECTING


class LwdLocalCloud:
    def __init__(self, descriptor: LwdCloudDescriptor) -> None:
        self.descriptor = descriptor
        self._self_ready = False
        self._sessions: dict[str, _LwdCloudSession] = {}
        self._released: dict[str, LwdPrepareRequest] = {}
        self._lock = threading.RLock()

    def set_self_ready(self) -> None:
        with self._lock:
            self._self_ready = True

    def describe(self) -> LwdCloudDescriptor:
        with self._lock:
            if not self._self_ready:
                raise LwdMembershipError("NOT_READY: cloud is still starting")
            return self.descriptor

    def status(self, request: LwdPrepareRequest) -> LwdPrepareResponse:
        with self._lock:
            if (
                request.edge_name not in self._sessions
                and self._released.get(request.edge_name) == request
            ):
                return LwdPrepareResponse(LwdSessionState.DOWN, request.session)
            session = self._require_session(request)
            return LwdPrepareResponse(session.status, session.request.session)

    def prepare(self, request: LwdPrepareRequest) -> LwdPrepareResponse:
        with self._lock:
            self._check_descriptor(request)
            if not self._self_ready:
                raise LwdMembershipError("NOT_READY: cloud is still starting")
            existing = self._sessions.get(request.edge_name)
            if any(
                session.request.session == request.session
                and session.request.edge_name != request.edge_name
                for session in self._sessions.values()
            ):
                raise LwdMembershipError("session is owned by another edge")
            if existing is not None:
                self._check_incarnation(existing, request)
                if existing.request.edge_boot_id == request.edge_boot_id:
                    if existing.draining:
                        raise LwdMembershipError("DRAINING session cannot be reused")
                    return LwdPrepareResponse(existing.status, existing.request.session)
                existing.draining = True
                return LwdPrepareResponse(
                    LwdSessionState.DRAINING, existing.request.session
                )
            session = _LwdCloudSession(request)
            self._sessions[request.edge_name] = session
            self._released.pop(request.edge_name, None)
            return LwdPrepareResponse(session.status, request.session)

    def draining_request(self, edge_name: str) -> LwdPrepareRequest | None:
        with self._lock:
            session = self._sessions.get(edge_name)
            if session is None or not session.draining:
                return None
            return session.request

    def report_dp_ready(
        self, request: LwdPrepareRequest, dp_idx: int
    ) -> LwdPrepareResponse:
        with self._lock:
            session = self._require_session(request)
            if session.draining:
                raise LwdMembershipError("DRAINING session cannot become READY")
            if dp_idx not in request.dp_indices:
                raise LwdMembershipError("unknown DP")
            session.ready_dps.add(dp_idx)
            return LwdPrepareResponse(session.status, session.request.session)

    def release(self, request: LwdPrepareRequest) -> LwdSessionState:
        with self._lock:
            if (
                request.edge_name not in self._sessions
                and self._released.get(request.edge_name) == request
            ):
                return LwdSessionState.DOWN
            session = self._require_session(request)
            session.draining = True
            return session.status

    def report_dp_released(
        self, request: LwdPrepareRequest, dp_idx: int
    ) -> LwdSessionState:
        with self._lock:
            session = self._require_session(request)
            if not session.draining:
                raise LwdMembershipError("session is not DRAINING")
            if dp_idx not in request.dp_indices:
                raise LwdMembershipError("unknown DP")
            session.released_dps.add(dp_idx)
            if session.released_dps == set(request.dp_indices):
                del self._sessions[request.edge_name]
                self._released[request.edge_name] = request
                return LwdSessionState.DOWN
            return session.status

    def _check_descriptor(self, request: LwdPrepareRequest) -> None:
        if request.cloud_name != self.descriptor.cloud_name:
            raise LwdMembershipError("cloud name mismatch")
        if request.cloud_boot_id != self.descriptor.boot_id:
            raise LwdMembershipError("stale cloud boot_id")
        if request.descriptor_revision != self.descriptor.descriptor_revision:
            raise LwdMembershipError("stale descriptor revision")
        if request.capability_digest != self.descriptor.capability_digest:
            raise LwdMembershipError("capability mismatch")
        if request.dp_indices != tuple(range(len(self.descriptor.dp))):
            raise LwdMembershipError("PREPARE must cover every cloud DP")

    def _check_incarnation(
        self, existing: _LwdCloudSession, request: LwdPrepareRequest
    ) -> None:
        old = existing.request
        if old.edge_boot_id == request.edge_boot_id and old.session != request.session:
            raise LwdMembershipError("session conflicts with the edge boot")
        if old.edge_boot_id != request.edge_boot_id:
            return
        if old != request:
            raise LwdMembershipError("session fields cannot change")

    def _require_session(self, request: LwdPrepareRequest) -> _LwdCloudSession:
        existing = self._sessions.get(request.edge_name)
        if existing is None or existing.request != request:
            raise LwdMembershipError("fenced or unknown session")
        return existing


@dataclass(frozen=True)
class LwdEdgeView:
    descriptor: LwdCloudDescriptor
    session: str


class LwdEdgeMembership:
    def __init__(self, edge_name: str, edge_boot_id: str) -> None:
        self.edge_name = edge_name
        self.edge_boot_id = edge_boot_id
        self._views: dict[str, LwdEdgeView] = {}
        self._ready: dict[str, set[int]] = {}
        self._lock = threading.RLock()

    @property
    def discovered_clouds(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._views))

    def discover(self, descriptor: LwdCloudDescriptor) -> LwdEdgeView:
        with self._lock:
            existing = self._views.get(descriptor.cloud_name)
            if existing is not None:
                if existing.descriptor != descriptor:
                    raise LwdMembershipError("cloud name/boot conflict")
                return existing
            view = LwdEdgeView(descriptor, "")
            self._views[descriptor.cloud_name] = view
            self._ready[descriptor.cloud_name] = set()
            return view

    def prepare(self, descriptor: LwdCloudDescriptor, session: str) -> LwdEdgeView:
        with self._lock:
            current = self.discover(descriptor)
            if current.session and current.session != session:
                raise LwdMembershipError("session conflicts with this descriptor")
            view = LwdEdgeView(descriptor, session)
            self._views[descriptor.cloud_name] = view
            return view

    def begin_release(self, view: LwdEdgeView) -> None:
        with self._lock:
            current = self._views.get(view.descriptor.cloud_name)
            if current != view:
                raise LwdMembershipError("release requires the current session")
            self._ready[view.descriptor.cloud_name] = set()

    def complete_release(self, view: LwdEdgeView) -> None:
        with self._lock:
            current = self._views.get(view.descriptor.cloud_name)
            if current != view:
                raise LwdMembershipError("release requires the current session")
            self._views.pop(view.descriptor.cloud_name, None)
            self._ready.pop(view.descriptor.cloud_name, None)

    def mark_dp_ready(self, view: LwdEdgeView, dp_idx: int) -> None:
        with self._lock:
            current = self._views.get(view.descriptor.cloud_name)
            if current != view or not view.session:
                raise LwdMembershipError("fenced or unknown session")
            if dp_idx not in range(len(view.descriptor.dp)):
                raise LwdMembershipError("unknown DP")
            self._ready[view.descriptor.cloud_name].add(dp_idx)

    def ready(self, cloud_name: str, dp_idx: int) -> bool:
        with self._lock:
            return dp_idx in self._ready.get(cloud_name, set())

    def view(self, cloud_name: str) -> LwdEdgeView | None:
        with self._lock:
            return self._views.get(cloud_name)

    def require_ready(self, cloud_name: str, dp_idx: int) -> None:
        if not self.ready(cloud_name, dp_idx):
            raise LwdMembershipError(f"cloud DP is not READY: {cloud_name}/{dp_idx}")
