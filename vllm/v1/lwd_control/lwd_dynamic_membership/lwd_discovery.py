# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded, off-request-path discovery of cloud DP0 coordination listeners."""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass
from ipaddress import ip_network
from typing import TYPE_CHECKING, Any, Protocol
from urllib.request import Request, urlopen

from vllm.lwd_logger import lwd_logger

from .lwd_protocol import (
    LwdCloudDescriptor,
    LwdCloudDrainingError,
    LwdConnectionKey,
    LwdPrepareRequest,
    LwdRemoteReleaseError,
)
from .lwd_sessions import (
    LwdEdgeMembership,
    LwdEdgeView,
    LwdMembershipError,
    LwdSessionVerdict,
)

if TYPE_CHECKING:
    from vllm.config.lwd.topology import LwdDiscovery

LwdJsonGetter = Callable[[str, int, str, float], Mapping[str, Any]]
LwdJsonPoster = Callable[[str, int, str, Mapping[str, Any], float], Mapping[str, Any]]


def lwd_read_cloud_descriptor(
    addr: str,
    port: int,
    timeout: float,
    get_json: LwdJsonGetter,
    *,
    verify_discovery_endpoint: bool = False,
) -> LwdCloudDescriptor:
    raw = get_json(addr, port, "/v1/lwd/discovery", timeout)
    if set(raw) != set(LwdCloudDescriptor.discovery_fields):
        raise ValueError("[LWD] invalid cloud discovery response")
    if verify_discovery_endpoint and (
        raw["coord_addr"] != addr or raw["coord_port"] != port
    ):
        raise ValueError("[LWD] cloud discovery endpoint mismatch")
    described = get_json(addr, port, "/v1/lwd/descriptor", timeout)
    descriptor = LwdCloudDescriptor.from_dict(described)
    for field in LwdCloudDescriptor.discovery_fields:
        if raw[field] != getattr(descriptor, field):
            raise ValueError("[LWD] discovery and descriptor responses conflict")
    return descriptor


class LwdCloudScanner:
    def __init__(self, discovery: LwdDiscovery, get_json: LwdJsonGetter) -> None:
        self._discovery = discovery
        self._get_json = get_json

    @property
    def connect_concurrency(self) -> int:
        return self._discovery.connect_concurrency

    def scan_once(self) -> tuple[LwdCloudDescriptor, ...]:
        targets = self._targets()
        if not targets:
            return ()
        with ThreadPoolExecutor(
            max_workers=min(self._discovery.connect_concurrency, len(targets)),
            thread_name_prefix="lwd-cloud-discovery",
        ) as executor:
            found = tuple(executor.map(self._describe, targets))
        by_name: dict[str, LwdCloudDescriptor] = {}
        for descriptor in found:
            if descriptor is None:
                continue
            existing = by_name.get(descriptor.cloud_name)
            if existing is not None and existing != descriptor:
                raise LwdMembershipError(
                    f"cloud name/boot conflict: {descriptor.cloud_name}"
                )
            by_name[descriptor.cloud_name] = descriptor
        return tuple(by_name[name] for name in sorted(by_name))

    def _targets(self) -> tuple[tuple[str, int], ...]:
        targets: list[tuple[str, int]] = []
        seen: set[tuple[str, int]] = set()
        addresses = 0
        for cidr in self._discovery.cloud_cidrs:
            for address in ip_network(cidr, strict=False).hosts():
                if addresses >= self._discovery.max_addresses:
                    return tuple(targets)
                addresses += 1
                for port in self._discovery.coord_ports[:16]:
                    target = (str(address), port)
                    if target not in seen:
                        seen.add(target)
                        targets.append(target)
        return tuple(targets)

    def _describe(self, target: tuple[str, int]) -> LwdCloudDescriptor | None:
        addr, port = target
        try:
            return lwd_read_cloud_descriptor(
                addr,
                port,
                self._discovery.connect_timeout,
                self._get_json,
                verify_discovery_endpoint=True,
            )
        except (OSError, TimeoutError):
            return None


class _SourceAddressHTTPHandler(urllib.request.HTTPHandler):
    """HTTP handler whose connections bind the source address before
    connect (http.client HTTPConnection(source_address=...)) — the
    control-plane twin of libzmq's 'tcp://src:0;dst:port' connect syntax:
    under source-based policy routing the route lookup then carries this
    address instead of matching main's default route."""

    def __init__(self, source_address: str) -> None:
        super().__init__()
        self._source_address = source_address

    def http_open(self, req: urllib.request.Request) -> Any:
        def connect(host: str, **kwargs: Any) -> http.client.HTTPConnection:
            kwargs["source_address"] = (self._source_address, 0)
            return http.client.HTTPConnection(host, **kwargs)

        return self.do_open(connect, req)


def _source_bound_open(source_address: str) -> Callable[..., Any]:
    """``urlopen`` drop-in whose HTTP connections bind ``source_address``."""
    return urllib.request.build_opener(_SourceAddressHTTPHandler(source_address)).open


def lwd_get_json(
    addr: str,
    port: int,
    path: str,
    timeout: float,
    *,
    source_addr: str | None = None,
) -> Mapping[str, Any]:
    host = f"[{addr}]" if ":" in addr else addr
    open_url = urlopen if source_addr is None else _source_bound_open(source_addr)
    with open_url(f"http://{host}:{port}{path}", timeout=timeout) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise ValueError("[LWD] membership response must be a JSON object")
    return payload


def lwd_post_json(
    addr: str,
    port: int,
    path: str,
    payload: Mapping[str, Any],
    timeout: float,
    *,
    source_addr: str | None = None,
) -> Mapping[str, Any]:
    host = f"[{addr}]" if ":" in addr else addr
    request = Request(
        f"http://{host}:{port}{path}",
        data=json.dumps(payload, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    open_url = urlopen if source_addr is None else _source_bound_open(source_addr)
    with open_url(request, timeout=timeout) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError("[LWD] membership response must be a JSON object")
    return result


class LwdEdgeConnectionDriver(Protocol):
    def prepare(
        self, descriptor: LwdCloudDescriptor, request: LwdPrepareRequest
    ) -> None: ...

    def connect(self, key: LwdConnectionKey, request: LwdPrepareRequest) -> None: ...

    def on_ready(self, view: LwdEdgeView) -> None: ...

    def check_session(self, view: LwdEdgeView) -> LwdSessionVerdict: ...

    def release(self, view: LwdEdgeView) -> None: ...


@dataclass
class _LwdReleaseTask:
    view: LwdEdgeView
    future: Future[None]
    started_at: float
    reason: str


class LwdEdgeDiscovery:
    """Drive discovery and preconnect; callers use the membership as a read model."""

    def __init__(
        self,
        scanner: LwdCloudScanner,
        membership: LwdEdgeMembership,
        driver: LwdEdgeConnectionDriver,
        *,
        remove_missing_after_s: float = 60.0,
        monotonic: Callable[[], float] = time.monotonic,
        release_executor: Executor | None = None,
        retry_max_s: float = 60.0,
    ) -> None:
        self._scanner = scanner
        self._membership = membership
        self._driver = driver
        self._sessions: dict[str, str] = {}
        self._missing_since: dict[str, float] = {}
        self._remove_missing_after_s = remove_missing_after_s
        self._monotonic = monotonic
        self._release_executor = release_executor
        self._retry_max_s = retry_max_s
        self._releasing: dict[str, _LwdReleaseTask] = {}
        self._retired_sessions: dict[str, str] = {}
        self._release_failures: dict[str, int] = {}
        self._release_retry_after: dict[str, float] = {}
        self._preconnect_failures: dict[str, int] = {}
        self._next_preconnect_at: dict[str, float] = {}
        self._closed = False

    def run_once(self) -> tuple[str, ...]:
        if self._closed:
            return ()
        now = self._monotonic()
        self._reap_releases()
        descriptors = self._scanner.scan_once()
        present = {descriptor.cloud_name for descriptor in descriptors}
        ready_views: dict[str, LwdEdgeView] = {}
        for descriptor in descriptors:
            view = self._membership.view(descriptor.cloud_name)
            if view is not None and self._cloud_ready(descriptor.cloud_name):
                ready_views[descriptor.cloud_name] = view
        for descriptor in descriptors:
            if descriptor.cloud_name in self._releasing:
                continue
            if now < self._next_preconnect_at.get(descriptor.cloud_name, 0.0):
                continue
            started_at = self._monotonic()
            try:
                self._preconnect(descriptor)
            except LwdCloudDrainingError as exc:
                lwd_logger.info(
                    "[LWD] cloud preconnect waiting cloud=%s "
                    "previous_session=%s requested_session=%s",
                    descriptor.cloud_name,
                    exc.previous_session,
                    exc.requested_session,
                )
            except Exception as exc:  # noqa: BLE001
                attempts = self._preconnect_failures.get(descriptor.cloud_name, 0) + 1
                self._preconnect_failures[descriptor.cloud_name] = attempts
                retry_in = min(2 ** (attempts - 1), self._retry_max_s)
                self._next_preconnect_at[descriptor.cloud_name] = (
                    self._monotonic() + retry_in
                )
                lwd_logger.warning(
                    "[LWD] cloud preconnect failed cloud=%s elapsed=%.3fs "
                    "attempt=%d retry_in=%.1fs error=%r",
                    descriptor.cloud_name,
                    self._monotonic() - started_at,
                    attempts,
                    retry_in,
                    exc,
                )
        for cloud_name in tuple(self._membership.discovered_clouds):
            if cloud_name in present:
                self._missing_since.pop(cloud_name, None)
            else:
                self._release_missing(cloud_name, now)
        self._reconcile_ready_views(ready_views)
        self._reap_releases()
        return tuple(
            name
            for name in self._membership.discovered_clouds
            if self._cloud_ready(name)
        )

    def _reconcile_ready_views(self, ready_views: dict[str, LwdEdgeView]) -> None:
        logger = lwd_logger
        items = [
            (cloud_name, view)
            for cloud_name, view in ready_views.items()
            if cloud_name not in self._releasing
            and self._membership.view(cloud_name) == view
            and self._cloud_ready(cloud_name)
        ]
        if not items:
            return
        concurrency = min(len(items), getattr(self._scanner, "connect_concurrency", 1))
        if concurrency <= 1:
            for cloud_name, view in items:
                try:
                    verdict = self._driver.check_session(view)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "[LWD] cloud session check failed cloud=%s", cloud_name
                    )
                    continue
                self._handle_session_verdict(cloud_name, view, verdict)
            return
        with ThreadPoolExecutor(
            max_workers=concurrency, thread_name_prefix="lwd-edge-session-check"
        ) as executor:
            checks = [
                (
                    cloud_name,
                    view,
                    executor.submit(self._driver.check_session, view),
                )
                for cloud_name, view in items
            ]
            for cloud_name, view, future in checks:
                try:
                    verdict = future.result()
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "[LWD] cloud session check failed cloud=%s", cloud_name
                    )
                    continue
                self._handle_session_verdict(cloud_name, view, verdict)

    def _handle_session_verdict(
        self, cloud_name: str, view: LwdEdgeView, verdict: LwdSessionVerdict
    ) -> None:
        if cloud_name in self._releasing:
            return
        current = self._membership.view(cloud_name)
        if current != view or not self._cloud_ready(cloud_name):
            return
        if verdict is LwdSessionVerdict.GONE:
            lwd_logger.warning(
                "[LWD] cloud session invalid cloud=%s session=%s; scheduling release",
                cloud_name,
                view.session,
            )
            self._schedule_release(view, "session_invalid")

    def _release_missing(self, cloud_name: str, now: float) -> None:
        view = self._membership.view(cloud_name)
        if view is None:
            self._missing_since.pop(cloud_name, None)
            return
        if now < self._release_retry_after.get(cloud_name, 0.0):
            return
        missing_since = self._missing_since.setdefault(cloud_name, now)
        if now - missing_since < self._remove_missing_after_s:
            return
        self._schedule_release(view, "missing")

    def _schedule_release(self, view: LwdEdgeView, reason: str) -> None:
        cloud_name = view.descriptor.cloud_name
        if cloud_name in self._releasing:
            return
        self._membership.begin_release(view)
        started_at = self._monotonic()
        if self._release_executor is not None:
            future = self._release_executor.submit(self._driver.release, view)
        else:
            future = Future()
            try:
                self._driver.release(view)
            except Exception as exc:  # noqa: BLE001
                future.set_exception(exc)
            else:
                future.set_result(None)
        self._releasing[cloud_name] = _LwdReleaseTask(view, future, started_at, reason)

    def _reap_releases(self) -> None:
        now = self._monotonic()
        for cloud_name, task in tuple(self._releasing.items()):
            if not task.future.done():
                continue
            self._releasing.pop(cloud_name, None)
            try:
                task.future.result()
            except LwdRemoteReleaseError as exc:
                self._complete_release(task.view)
                lwd_logger.warning(
                    "[LWD] local release completed without remote DOWN cloud=%s "
                    "elapsed=%.3fs reason=%s error=%r",
                    cloud_name,
                    now - task.started_at,
                    task.reason,
                    exc,
                )
            except Exception as exc:  # noqa: BLE001
                attempts = self._release_failures.get(cloud_name, 0) + 1
                self._release_failures[cloud_name] = attempts
                retry_in = min(2 ** (attempts - 1), self._retry_max_s)
                self._release_retry_after[cloud_name] = now + retry_in
                lwd_logger.warning(
                    "[LWD] release failed cloud=%s elapsed=%.3fs "
                    "attempt=%d retry_in=%.1fs reason=%s error=%r",
                    cloud_name,
                    now - task.started_at,
                    attempts,
                    retry_in,
                    task.reason,
                    exc,
                )
            else:
                self._complete_release(task.view)
                lwd_logger.info(
                    "[LWD] dynamic link down edge=%s cloud=%s session=%s dp=%s "
                    "reason=%s elapsed_ms=%.0f",
                    self._membership.edge_name,
                    task.view.descriptor.cloud_name,
                    task.view.session,
                    [endpoint.dp_idx for endpoint in task.view.descriptor.dp],
                    task.reason,
                    (now - task.started_at) * 1000.0,
                )

    def _complete_release(self, view: LwdEdgeView) -> None:
        cloud_name = view.descriptor.cloud_name
        self._membership.complete_release(view)
        self._sessions.pop(cloud_name, None)
        self._retired_sessions[cloud_name] = view.session
        self._missing_since.pop(cloud_name, None)
        self._release_failures.pop(cloud_name, None)
        self._release_retry_after.pop(cloud_name, None)
        self._preconnect_failures.pop(cloud_name, None)
        self._next_preconnect_at.pop(cloud_name, None)

    def _cloud_ready(self, cloud_name: str) -> bool:
        if cloud_name in self._releasing:
            return False
        view = self._membership.view(cloud_name)
        return view is not None and all(
            self._membership.ready(cloud_name, endpoint.dp_idx)
            for endpoint in view.descriptor.dp
        )

    def has_local_link_state(self, cloud_name: str) -> bool:
        """Whether discovery still owns membership or retry/release state."""
        return (
            self._membership.view(cloud_name) is not None
            or cloud_name in self._sessions
            or cloud_name in self._releasing
            or cloud_name in self._next_preconnect_at
            or cloud_name in self._release_retry_after
        )

    def _preconnect(self, descriptor: LwdCloudDescriptor) -> None:
        current = self._membership.view(descriptor.cloud_name)
        if current is not None and current.descriptor != descriptor:
            self._schedule_release(current, "replacement")
            return
        if self._cloud_ready(descriptor.cloud_name):
            self._preconnect_failures.pop(descriptor.cloud_name, None)
            self._next_preconnect_at.pop(descriptor.cloud_name, None)
            return
        started_at = self._monotonic()
        session = self._sessions.setdefault(descriptor.cloud_name, uuid.uuid4().hex)
        view = self._membership.prepare(descriptor, session)
        request = LwdPrepareRequest(
            protocol_version=descriptor.protocol_version,
            edge_name=self._membership.edge_name,
            edge_boot_id=self._membership.edge_boot_id,
            cloud_name=descriptor.cloud_name,
            cloud_boot_id=descriptor.boot_id,
            descriptor_revision=descriptor.descriptor_revision,
            dp_indices=tuple(endpoint.dp_idx for endpoint in descriptor.dp),
            session=session,
            capability_digest=descriptor.capability_digest,
        )
        self._driver.prepare(descriptor, request)
        pending = [
            key
            for key in descriptor.connection_keys(self._membership.edge_name)
            if not self._membership.ready(key.cloud_name, key.dp_idx)
        ]
        if pending:
            # A cloud opens its routes only after every DP is ready. Submit all
            # Engine commands concurrently instead of letting DP0 wait for DP1.
            with ThreadPoolExecutor(
                max_workers=len(pending), thread_name_prefix="lwd-edge-connect"
            ) as executor:
                tuple(
                    executor.map(
                        lambda key: self._driver.connect(key, request), pending
                    )
                )
            for key in pending:
                self._membership.mark_dp_ready(view, key.dp_idx)
        self._driver.on_ready(view)
        previous_session = self._retired_sessions.pop(descriptor.cloud_name, None)
        lwd_logger.info(
            "[LWD] dynamic link up edge=%s cloud=%s session=%s dp=%s "
            "endpoint=%s:%d reconnect=%s elapsed_ms=%.0f",
            self._membership.edge_name,
            descriptor.cloud_name,
            session,
            [endpoint.dp_idx for endpoint in descriptor.dp],
            descriptor.coord_addr,
            descriptor.coord_port,
            previous_session is not None,
            (self._monotonic() - started_at) * 1000.0,
        )
        if previous_session is not None:
            lwd_logger.info(
                "[LWD] reconnect cloud=%s -old_session=%s +new_session=%s",
                descriptor.cloud_name,
                previous_session,
                session,
            )
        self._preconnect_failures.pop(descriptor.cloud_name, None)
        self._next_preconnect_at.pop(descriptor.cloud_name, None)

    def close(self) -> None:
        self._closed = True
        if self._release_executor is not None:
            self._release_executor.shutdown(wait=True)


class LwdEdgeDiscoveryService:
    def __init__(
        self,
        discovery: LwdEdgeDiscovery,
        *,
        scan_interval_s: float = 5.0,
        missing_retry_max_seconds: float = 60.0,
    ) -> None:
        self._discovery = discovery
        self._scan_interval_s = scan_interval_s
        self._missing_retry_max_seconds = missing_retry_max_seconds
        self._stop = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._thread = self._new_thread()

    def _new_thread(self) -> threading.Thread:
        return threading.Thread(
            target=self._run, name="lwd-edge-discovery", daemon=True
        )

    def start(self) -> None:
        with self._lifecycle_lock:
            if not self._thread.is_alive():
                self._thread.start()
                lwd_logger.info(
                    "[LWD] dynamic cloud discovery started edge=%s "
                    "scan_interval_s=%.1f retry_max_s=%.1f",
                    self._discovery._membership.edge_name,
                    self._scan_interval_s,
                    self._missing_retry_max_seconds,
                )

    def _run(self) -> None:
        interval = self._scan_interval_s
        while True:
            with self._lifecycle_lock:
                if self._stop.is_set():
                    return
            try:
                self._discovery.run_once()
                interval = self._scan_interval_s
            except Exception:  # noqa: BLE001
                lwd_logger.exception("[LWD] cloud discovery failed")
                interval = min(interval * 2, self._missing_retry_max_seconds)
            self._stop.wait(interval)

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
            lwd_logger.info(
                "[LWD] dynamic cloud discovery stopped edge=%s",
                self._discovery._membership.edge_name,
            )
        self._discovery.close()

    def pause(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def resume(self) -> None:
        with self._lifecycle_lock:
            self._stop.clear()
            if not self._thread.is_alive():
                self._thread = self._new_thread()
                self._thread.start()

    def is_alive(self) -> bool:
        return self._thread.is_alive()
