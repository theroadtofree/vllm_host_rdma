# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Edge discovery HTTP client and Engine-owned dynamic connection state."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol
from urllib.error import HTTPError

from .lwd_discovery import LwdJsonPoster, lwd_post_json
from .lwd_protocol import (
    LwdCloudDescriptor,
    LwdCloudDrainingError,
    LwdConnectionKey,
    LwdPrepareRequest,
    LwdRemoteReleaseError,
)
from .lwd_sessions import LwdEdgeView, LwdSessionVerdict

if TYPE_CHECKING:
    from vllm.config.lwd import LwdDPConnection


@dataclass
class LwdEdgeCommand:
    operation: Literal["connect", "activate", "release"]
    descriptor: LwdCloudDescriptor
    request: LwdPrepareRequest
    key: LwdConnectionKey | None = None
    drain_timeout_s: float | None = None
    future: Future[None] = field(default_factory=Future)


class LwdEdgeRuntime(Protocol):
    def build_connection(self, command: LwdEdgeCommand) -> LwdDPConnection: ...

    def open_host(self, connection: LwdDPConnection) -> None: ...

    def wait_host(self, connection: LwdDPConnection, timeout_s: float) -> bool: ...

    def start_control(
        self,
        connection: LwdDPConnection,
        request: LwdPrepareRequest,
        cloud_dp_size: int,
    ) -> None: ...

    def open_route(self, connection_id: LwdConnectionKey) -> None: ...

    def begin_release(
        self, connection_id: LwdConnectionKey, *, abort_requests: bool = True
    ) -> None: ...

    def abort_release(self, connection_id: LwdConnectionKey) -> None: ...

    def connection_idle(self, connection_id: LwdConnectionKey) -> bool: ...

    def finish_release(self, connection_id: LwdConnectionKey) -> None: ...

    def configure_prefix(self) -> None: ...


@dataclass
class _LwdEdgeConnecting:
    command: LwdEdgeCommand
    connection: LwdDPConnection
    deadline: float


class LwdEdgeRuntimeConnector:
    """Runs on the Engine thread; cloud params settle each pending Future."""

    def __init__(
        self,
        runtime: LwdEdgeRuntime,
        *,
        timeout_s: float,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._runtime = runtime
        self._timeout_s = timeout_s
        self._monotonic = monotonic
        self._connecting: dict[LwdConnectionKey, _LwdEdgeConnecting] = {}
        self._pending: dict[LwdConnectionKey, LwdEdgeCommand] = {}
        self._params_ready: set[LwdConnectionKey] = set()
        self._releasing: dict[LwdConnectionKey, LwdEdgeCommand] = {}
        self._release_waiters: dict[LwdConnectionKey, list[LwdEdgeCommand]] = {}
        self._retired: dict[LwdConnectionKey, str] = {}
        self._released: set[tuple[LwdConnectionKey, str]] = set()
        self._drain_deadlines: dict[LwdConnectionKey, float] = {}
        self._drain_aborted: set[LwdConnectionKey] = set()

    @property
    def pending(self) -> tuple[LwdConnectionKey, ...]:
        return (*self._connecting, *self._pending)

    @property
    def releasing(self) -> bool:
        return bool(self._releasing)

    @property
    def has_work(self) -> bool:
        return bool(self._connecting or self._pending or self._releasing)

    def has_pair(self, edge_name: str, cloud_name: str) -> bool:
        """Whether any command or release state still names this pair."""
        keys = (
            *self._connecting,
            *self._pending,
            *self._releasing,
            *self._release_waiters,
        )
        return any(
            key.edge_name == edge_name and key.cloud_name == cloud_name for key in keys
        )

    def handle(self, command: LwdEdgeCommand) -> None:
        try:
            if command.operation == "activate":
                self._runtime.configure_prefix()
                command.future.set_result(None)
            elif command.operation == "release":
                self._release(command)
            else:
                self._connect(command)
        except Exception as exc:
            if not command.future.done():
                command.future.set_exception(exc)
            raise

    def _connect(self, command: LwdEdgeCommand) -> None:
        key = command.key
        if key is None:
            raise ValueError("[LWD] a connection command requires its cloud DP")
        if self._retired.get(key) == command.request.session:
            raise RuntimeError("[LWD] a released session cannot be reconnected")
        if key in self._connecting or key in self._pending:
            return
        connection = self._runtime.build_connection(command)
        self._runtime.open_host(connection)
        self._connecting[key] = _LwdEdgeConnecting(
            command, connection, self._monotonic() + self._timeout_s
        )
        self.poll()

    def _release(self, command: LwdEdgeCommand) -> None:
        key = command.key
        if key is None:
            raise ValueError("[LWD] a release command requires its cloud DP")
        if command.drain_timeout_s is not None and command.drain_timeout_s < 0:
            raise ValueError("[LWD] drain_timeout_s must be non-negative")
        for commands in (self._connecting, self._pending):
            pending = commands.get(key)
            if pending is None:
                continue
            pending_command = (
                pending.command if isinstance(pending, _LwdEdgeConnecting) else pending
            )
            if pending_command.request.session != command.request.session:
                continue
            commands.pop(key, None)
            if not pending_command.future.done():
                pending_command.future.set_exception(
                    RuntimeError("[LWD] connection was released during preconnect")
                )
        self._params_ready.discard(key)
        if (key, command.request.session) in self._released:
            command.future.set_result(None)
            return
        if key in self._releasing:
            self._release_waiters.setdefault(key, []).append(command)
            return
        # The first release command drains the whole cloud at once. A DP whose
        # own release already completed must not be drained again: nothing
        # would clear that mark afterwards, and the edge would drop the params
        # of the cloud's next session on that DP.
        for connection_id in command.descriptor.connection_keys(
            command.request.edge_name
        ):
            if (connection_id, command.request.session) in self._released:
                continue
            self._runtime.begin_release(
                connection_id, abort_requests=command.drain_timeout_s is None
            )
        self._retired[key] = command.request.session
        if command.drain_timeout_s is not None:
            self._drain_deadlines[key] = self._monotonic() + command.drain_timeout_s
        self._releasing[key] = command
        self.poll()

    def poll(self) -> None:
        for key, connecting in tuple(self._connecting.items()):
            command = connecting.command
            try:
                if self._monotonic() >= connecting.deadline:
                    raise TimeoutError(
                        f"[LWD] Host connection {key} was not ready within "
                        f"{self._timeout_s}s"
                    )
                if not self._runtime.wait_host(connecting.connection, 0.0):
                    continue
                self._connecting.pop(key, None)
                self._runtime.start_control(
                    connecting.connection,
                    command.request,
                    command.descriptor.cloud_dp_size or len(command.descriptor.dp),
                )
                self._pending[key] = command
            except Exception as exc:
                self._connecting.pop(key, None)
                if not command.future.done():
                    command.future.set_exception(exc)
                raise
        for key, command in tuple(self._releasing.items()):
            deadline = self._drain_deadlines.get(key)
            if (
                deadline is not None
                and self._monotonic() >= deadline
                and key not in self._drain_aborted
            ):
                self._runtime.abort_release(key)
                self._drain_aborted.add(key)
            if not self._runtime.connection_idle(key):
                continue
            waiters = [command, *self._release_waiters.get(key, ())]
            try:
                self._runtime.finish_release(key)
            except Exception as exc:
                self._releasing.pop(key, None)
                self._release_waiters.pop(key, None)
                self._drain_deadlines.pop(key, None)
                self._drain_aborted.discard(key)
                for waiter in waiters:
                    if not waiter.future.done():
                        waiter.future.set_exception(exc)
                raise
            self._releasing.pop(key, None)
            self._release_waiters.pop(key, None)
            self._drain_deadlines.pop(key, None)
            self._drain_aborted.discard(key)
            self._released.add((key, command.request.session))
            for waiter in waiters:
                if not waiter.future.done():
                    waiter.future.set_result(None)

    def note_cloud_params(self, connection_id: LwdConnectionKey) -> bool:
        command = self._pending.get(connection_id)
        if command is None:
            return False
        self._params_ready.add(connection_id)
        keys = command.descriptor.connection_keys(command.request.edge_name)
        commands = [self._pending.get(key) for key in keys]
        if any(candidate is None for candidate in commands):
            return True
        if not self._params_ready.issuperset(keys):
            return True
        try:
            for key in keys:
                self._runtime.open_route(key)
        except Exception as exc:
            for key in keys:
                pending = self._pending.pop(key, None)
                self._params_ready.discard(key)
                if pending is not None and not pending.future.done():
                    pending.future.set_exception(exc)
            raise
        for key, pending in zip(keys, commands, strict=True):
            assert pending is not None
            self._pending.pop(key, None)
            self._params_ready.discard(key)
            pending.future.set_result(None)
        return True

    def close(self) -> None:
        pending = [
            *(connecting.command for connecting in self._connecting.values()),
            *self._pending.values(),
            *self._releasing.values(),
            *(
                command
                for waiters in self._release_waiters.values()
                for command in waiters
            ),
        ]
        self._connecting.clear()
        self._pending.clear()
        self._params_ready.clear()
        self._releasing.clear()
        self._release_waiters.clear()
        self._drain_deadlines.clear()
        self._drain_aborted.clear()
        for command in pending:
            if not command.future.done():
                command.future.set_exception(
                    RuntimeError("[LWD] edge engine stopped during preconnect")
                )


class LwdEdgeConnectionDriver:
    """Background-thread adapter: HTTP outside, Engine commands inside."""

    def __init__(
        self,
        submit: Callable[[LwdEdgeCommand], None],
        *,
        post_json: LwdJsonPoster = lwd_post_json,
        timeout_s: float,
        command_timeout_s: float | None = None,
        release_timeout_s: float | None = None,
    ) -> None:
        self._submit = submit
        self._post_json = post_json
        self._timeout_s = timeout_s
        self._command_timeout_s = (
            timeout_s if command_timeout_s is None else command_timeout_s
        )
        self._release_timeout_s = min(
            10.0, timeout_s if release_timeout_s is None else release_timeout_s
        )
        if self._release_timeout_s <= 0:
            raise ValueError("[LWD] release_timeout_s must be positive")
        self._descriptors: dict[str | LwdConnectionKey, LwdCloudDescriptor] = {}
        self._requests: dict[str | LwdConnectionKey, LwdPrepareRequest] = {}
        self._commands: dict[LwdConnectionKey, LwdEdgeCommand] = {}
        self._released: dict[LwdConnectionKey, str] = {}
        self._activated: set[str | LwdConnectionKey] = set()
        self._lock = threading.Lock()

    @staticmethod
    def _state_key(
        descriptor: LwdCloudDescriptor,
        request: LwdPrepareRequest,
        dp_idx: int | None = None,
    ) -> str | LwdConnectionKey:
        if descriptor.cloud_dp_size is None:
            return descriptor.cloud_name
        if dp_idx is None:
            dp_idx = descriptor.dp[0].dp_idx
        return LwdConnectionKey(request.edge_name, descriptor.cloud_name, dp_idx)

    def _request_for_view(self, view: LwdEdgeView) -> LwdPrepareRequest:
        with self._lock:
            for descriptor, request in zip(
                self._descriptors.values(), self._requests.values(), strict=True
            ):
                if descriptor == view.descriptor and request.session == view.session:
                    return request
        raise ValueError("[LWD] release requires the owning session")

    def prepare(
        self, descriptor: LwdCloudDescriptor, request: LwdPrepareRequest
    ) -> None:
        state_key = self._state_key(descriptor, request)
        with self._lock:
            if (
                self._descriptors.get(state_key) == descriptor
                and self._requests.get(state_key) == request
            ):
                return
        response = self._post_json(
            descriptor.coord_addr,
            descriptor.coord_port,
            "/v1/lwd/connections/prepare",
            request.to_dict(),
            self._timeout_s,
        )
        status = response.get("status")
        if status == "DRAINING" and response.get("session") != request.session:
            raise LwdCloudDrainingError(response["session"], request.session)
        if response.get("session") != request.session or status not in (
            "PRECONNECTING",
            "READY",
        ):
            raise ValueError("[LWD] cloud PREPARE returned an invalid session")
        with self._lock:
            self._descriptors[state_key] = descriptor
            self._requests[state_key] = request

    def connect(self, key: LwdConnectionKey, request: LwdPrepareRequest) -> None:
        with self._lock:
            if self._released.get(key) == request.session:
                raise RuntimeError("[LWD] a released session cannot be reconnected")
            command = self._commands.get(key)
            if command is not None and command.future.done():
                try:
                    command.future.result(timeout=0)
                except Exception:
                    self._commands.pop(key, None)
                    command = None
            if command is None:
                state_key: str | LwdConnectionKey = key
                if state_key not in self._descriptors:
                    state_key = key.cloud_name
                descriptor = self._descriptors[state_key]
                command = LwdEdgeCommand("connect", descriptor, request, key)
                self._commands[key] = command
                submit = True
            else:
                if command.request != request:
                    raise ValueError("[LWD] connection reused with another session")
                submit = False
        if submit:
            self._submit(command)
        command.future.result(timeout=self._command_timeout_s)

    def on_ready(self, view: LwdEdgeView) -> None:
        request = self._request_for_view(view)
        state_key = self._state_key(view.descriptor, request)
        with self._lock:
            if state_key in self._activated:
                return
            command = LwdEdgeCommand("activate", view.descriptor, request)
        self._submit(command)
        command.future.result(timeout=self._command_timeout_s)
        with self._lock:
            self._activated.add(state_key)

    def check_session(self, view: LwdEdgeView) -> LwdSessionVerdict:
        try:
            request = self._request_for_view(view)
        except ValueError:
            return LwdSessionVerdict.UNKNOWN
        state_key = self._state_key(view.descriptor, request)
        with self._lock:
            descriptor = self._descriptors.get(state_key)
        if descriptor != view.descriptor:
            return LwdSessionVerdict.UNKNOWN
        try:
            response = self._post_json(
                descriptor.coord_addr,
                descriptor.coord_port,
                "/v1/lwd/connections/status",
                request.to_dict(),
                self._timeout_s,
            )
        except HTTPError as exc:
            if exc.code == 409:
                return LwdSessionVerdict.GONE
            return LwdSessionVerdict.UNKNOWN
        except (OSError, TimeoutError, ValueError):
            return LwdSessionVerdict.UNKNOWN
        if not isinstance(response, dict) or response.get("session") != request.session:
            return LwdSessionVerdict.UNKNOWN
        status = response.get("status")
        if status in ("DOWN", "DRAINING"):
            return LwdSessionVerdict.GONE
        if status == "READY":
            return LwdSessionVerdict.LIVE
        return LwdSessionVerdict.UNKNOWN

    def release(
        self, view: LwdEdgeView, *, drain_timeout_s: float | None = None
    ) -> None:
        descriptor = view.descriptor
        request = self._request_for_view(view)
        state_key = self._state_key(descriptor, request)
        for key in descriptor.connection_keys(request.edge_name):
            with self._lock:
                first_release = self._released.get(key) != request.session
            if not first_release:
                continue
            release = LwdEdgeCommand(
                "release", descriptor, request, key, drain_timeout_s=drain_timeout_s
            )
            self._submit(release)
            release.future.result(timeout=self._release_timeout_s)
            with self._lock:
                self._released[key] = request.session
        try:
            response = self._post_json(
                descriptor.coord_addr,
                descriptor.coord_port,
                "/v1/lwd/connections/release",
                request.to_dict(),
                self._timeout_s,
            )
            self._check_release_response(response, request.session, allow_draining=True)
            deadline = time.monotonic() + self._release_timeout_s
            while True:
                response = self._post_json(
                    descriptor.coord_addr,
                    descriptor.coord_port,
                    "/v1/lwd/connections/status",
                    request.to_dict(),
                    min(self._timeout_s, max(deadline - time.monotonic(), 0.001)),
                )
                if response.get("status") == "DOWN":
                    self._check_release_response(response, request.session)
                    break
                self._check_release_response(
                    response, request.session, allow_draining=True
                )
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"[LWD] cloud {descriptor.cloud_name} stayed DRAINING"
                    )
                threading.Event().wait(min(0.05, deadline - time.monotonic()))
        except (OSError, TimeoutError, ValueError) as exc:
            raise LwdRemoteReleaseError(descriptor.cloud_name) from exc
        finally:
            with self._lock:
                self._activated.discard(state_key)
                self._descriptors.pop(state_key, None)
                self._requests.pop(state_key, None)
                for key in descriptor.connection_keys(request.edge_name):
                    self._commands.pop(key, None)

    @staticmethod
    def _check_release_response(
        response: object, session: str, *, allow_draining: bool = False
    ) -> None:
        if not isinstance(response, dict) or response.get("session") != session:
            raise ValueError("[LWD] cloud RELEASE returned an invalid session")
        valid = {"DOWN", "DRAINING"} if allow_draining else {"DOWN"}
        if response.get("status") not in valid:
            raise ValueError("[LWD] cloud RELEASE returned an invalid state")
