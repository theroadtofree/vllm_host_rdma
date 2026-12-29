# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Cloud-side HTTP coordination.

The direct mode exposes per-DP probe/activate routes. Explicit gateway mode
uses the same bridge and listeners but serves the single-stream contract from
``lwd_gateway_control``. One bridge owns all per-DP command queues and the
shared event queue in both modes.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import json
import queue
import socket
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from dataclasses import dataclass, field
from dataclasses import replace as dataclass_replace
from functools import partial
from ipaddress import ip_address
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_control.control_cloud_scheduler.prefix.lwd_probe_answer import (
    lwd_answer_probe,
)
from vllm.v1.lwd_control.lwd_comm.lwd_id_adapter import (
    parse_lwd_identity_header,
    wrap_req_id,
)
from vllm.v1.lwd_control.lwd_comm.lwd_mm_identity import (
    compute_processor_fingerprint,
    mm_abi_header_value,
    negotiate_lwd_protocol,
)
from vllm.v1.lwd_control.lwd_comm.lwd_prefix import (
    HEADER_CLOUD_ID,
    HEADER_EDGE_ID,
    HEADER_ENGINE_INDEX,
    HEADER_MM_ABI,
    HEADER_PROBE_NONCE,
    HEADER_PROTOCOL,
    HEADER_REQUEST_ID,
    LWD_REQUEST_EXECUTION_TIMEOUT_S,
    PROBE_HEADROOM_S,
    PROTOCOL_VERSION,
    PROTOCOL_VERSION_MM,
    LwdPrefixManifest,
    LwdProbeResult,
    LwdUsage,
)

_USAGE_HEARTBEAT_INTERVAL = 10.0
_USAGE_ADMISSION_TIMEOUT_S = 600.0
_GATEWAY_USAGE_ADMISSION_TIMEOUT_S = 30.0
_CLOUD_PROBE_POLL_BUDGET = 32
_SERVER_START_TIMEOUT = 30.0
_SERVER_STOP_TIMEOUT = 5.0


@dataclass
class _LwdUsageRegistration:
    engine_index: int
    prefix_nonce: int
    future: asyncio.Future[LwdUsage | None]
    gateway: bool = False
    started: asyncio.Event = field(default_factory=asyncio.Event)


class LwdCloudControlBridge:
    """Dispatch direct-DP probe and winner usage events to asyncio futures."""

    def __init__(
        self,
        command_queue: Any,
        event_queue: Any,
        membership_reporter: Any | None = None,
        static_plan_cloud: Any | None = None,
    ) -> None:
        if isinstance(command_queue, (list, tuple)):
            self._command_queues = list(command_queue)
        else:
            self._command_queues = [command_queue]
        if not self._command_queues:
            raise ValueError("cloud control requires at least one command queue")
        self._event_queue = event_queue
        self._membership_reporter = membership_reporter
        self._static_plan_cloud = static_plan_cloud
        self._probe_futures: dict[str, tuple[int, asyncio.Future[LwdProbeResult]]] = {}
        self._usage_futures: dict[str, _LwdUsageRegistration] = {}
        self._lwd_orphan_usage_events = 0
        self._prefix_nonce = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self._closed = False
        self._dispatch_thread = threading.Thread(
            target=self._dispatch_events, name="lwd-ctrl-dispatch", daemon=True
        )

    def start(self) -> None:
        if self._membership_reporter is not None:
            self._membership_reporter.start()
        self._dispatch_thread.start()

    def close(self) -> None:
        """Stop dispatching and fail all pending futures."""
        self._closed = True
        if self._membership_reporter is not None:
            self._membership_reporter.close()
        with self._lock:
            pending = [future for _, future in self._probe_futures.values()] + [
                registration.future for registration in self._usage_futures.values()
            ]
            self._probe_futures.clear()
            self._usage_futures.clear()
            loop = self._loop
        alive = [future for future in pending if not future.done()]
        if loop is None or not alive:
            return

        def _fail_pending() -> None:
            for future in alive:
                if future.done():
                    continue
                future.set_exception(RuntimeError("cloud control plane stopped"))
                future.exception()

        try:
            loop.call_soon_threadsafe(_fail_pending)
        except RuntimeError:
            lwd_logger.info(
                "[LWD][ctrl] close: loop already stopped, drop %d waiters",
                len(alive),
            )

    async def probe(
        self,
        dp_idx: int,
        manifest: LwdPrefixManifest,
        *,
        reply_key: str,
        timeout: float = 20.0,
    ) -> LwdProbeResult:
        """Peek one DP without creating a reservation or usage registration."""
        if not 0 <= dp_idx < len(self._command_queues):
            raise IndexError(f"invalid cloud DP index {dp_idx}")
        if not reply_key:
            raise ValueError("reply_key must not be empty")
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._closed:
                raise RuntimeError("cloud control plane stopped")
            self._loop = loop
            stale = self._probe_futures.pop(reply_key, None)
            probe_future: asyncio.Future[LwdProbeResult] = loop.create_future()
            self._probe_futures[reply_key] = (dp_idx, probe_future)
        if stale is not None and not stale[1].done():
            stale[1].set_exception(
                RuntimeError(f"probe reply key {reply_key} was superseded")
            )
        now = time.monotonic()
        self._command_queues[dp_idx].put(
            {
                "type": "probe",
                "manifest": manifest,
                "engine_index": dp_idx,
                "reply_key": reply_key,
                "t_cmd": now,
                "deadline": now + timeout,
            }
        )
        try:
            return await asyncio.wait_for(probe_future, timeout)
        except BaseException:
            with self._lock:
                registered = self._probe_futures.get(reply_key)
                if registered is not None and registered[1] is probe_future:
                    self._probe_futures.pop(reply_key, None)
            raise

    def activate(
        self, request_id: str, dp_idx: int, prefix_nonce: int | None = None
    ) -> _LwdUsageRegistration:
        """Register one DP/nonce usage generation before response headers."""
        loop = asyncio.get_running_loop()
        gateway = prefix_nonce is None
        with self._lock:
            if self._closed:
                raise RuntimeError("cloud control plane stopped")
            self._loop = loop
            if prefix_nonce is None:
                self._prefix_nonce += 1
                prefix_nonce = self._prefix_nonce
            stale = self._usage_futures.pop(request_id, None)
            registration = _LwdUsageRegistration(
                engine_index=dp_idx,
                prefix_nonce=prefix_nonce,
                future=loop.create_future(),
                gateway=gateway,
            )
            self._usage_futures[request_id] = registration
        if stale is not None and not stale.future.done():
            lwd_logger.warning(
                "[LWD][ctrl] duplicate activate req=%s: superseding usage",
                request_id,
            )
            stale.future.set_result(None)
        return registration

    def registration(self, request_id: str) -> _LwdUsageRegistration | None:
        with self._lock:
            return self._usage_futures.get(request_id)

    async def wait_usage(
        self,
        request_id: str,
        timeout: float = _USAGE_ADMISSION_TIMEOUT_S,
        *,
        registration: _LwdUsageRegistration | None = None,
    ) -> LwdUsage | None:
        """Bound only admission; started requests wait for real terminal usage."""
        with self._lock:
            current = self._usage_futures.get(request_id)
        if current is None or (
            registration is not None and current is not registration
        ):
            if current is None:
                lwd_logger.warning(
                    "[LWD][ctrl] usage wait without activation req=%s", request_id
                )
            return None
        registration = current
        started_wait = asyncio.create_task(registration.started.wait())
        try:
            done, _ = await asyncio.wait(
                {registration.future, started_wait},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if registration.future in done:
                return registration.future.result()
            if started_wait in done:
                return await registration.future
            lwd_logger.warning("[LWD][ctrl] usage admission timeout req=%s", request_id)
            return None
        finally:
            started_wait.cancel()
            with self._lock:
                if self._usage_futures.get(request_id) is registration:
                    self._usage_futures.pop(request_id, None)

    async def wait_gateway_usage(
        self,
        request_id: str,
        *,
        admission_timeout: float = _GATEWAY_USAGE_ADMISSION_TIMEOUT_S,
        execution_timeout: float = LWD_REQUEST_EXECUTION_TIMEOUT_S,
        registration: _LwdUsageRegistration,
    ) -> LwdUsage | None:
        """Bound gateway admission and started execution independently."""
        with self._lock:
            current = self._usage_futures.get(request_id)
        if current is not registration:
            return None
        started_wait = asyncio.create_task(registration.started.wait())
        waiters: set[asyncio.Future[Any]] = {registration.future, started_wait}
        try:
            completed, _ = await asyncio.wait(
                waiters,
                timeout=admission_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if registration.future in completed:
                return registration.future.result()
            if started_wait not in completed:
                lwd_logger.warning(
                    "[LWD][ctrl] usage admission timeout req=%s", request_id
                )
                return None
            try:
                return await asyncio.wait_for(
                    registration.future, timeout=execution_timeout
                )
            except TimeoutError:
                lwd_logger.warning(
                    "[LWD][ctrl] usage execution timeout req=%s", request_id
                )
                return None
        finally:
            started_wait.cancel()
            await asyncio.gather(started_wait, return_exceptions=True)
            with self._lock:
                if self._usage_futures.get(request_id) is registration:
                    self._usage_futures.pop(request_id, None)

    def release(
        self,
        request_id: str,
        registration: _LwdUsageRegistration | None = None,
    ) -> None:
        """Release an activation generation, preserving a newer activation."""
        with self._lock:
            current = self._usage_futures.get(request_id)
            if registration is None or current is registration:
                self._usage_futures.pop(request_id, None)

    def _dispatch_events(self) -> None:
        """Forward the single shared event stream to the shared asyncio loop."""
        while not self._closed:
            try:
                event = self._event_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            kind = event.get("type")
            if kind == "static_plan_peer_lost":
                edge_id = event.get("edge_id")
                dp_idx = event.get("dp_idx")
                if (
                    self._static_plan_cloud is not None
                    and isinstance(edge_id, int)
                    and not isinstance(edge_id, bool)
                    and isinstance(dp_idx, int)
                    and not isinstance(dp_idx, bool)
                ):
                    self._static_plan_cloud.report_lost_edge_peer(edge_id, dp_idx)
                continue
            if kind in (
                "membership_ready",
                "membership_released",
                "membership_timeout",
            ):
                self._submit_membership_report(event)
                continue
            request_id = event.get("request_id")
            with self._lock:
                if kind == "probe":
                    registered = request_id in self._probe_futures
                else:
                    registered = request_id in self._usage_futures
                loop = self._loop
            lwd_logger.debug(
                "[LWD][ctrl] dispatch got event type=%s req=%s ok=%s engine=%s",
                kind,
                request_id,
                event.get("ok"),
                event.get("engine_index"),
            )
            if loop is None:
                if not self._closed:
                    lwd_logger.warning(
                        "[LWD][ctrl] %s event req=%s dropped: "
                        "control event loop is unavailable",
                        kind,
                        request_id,
                    )
                if kind in ("usage", "usage_start"):
                    self._lwd_note_orphan_usage(kind, event)
                continue
            if not registered:
                lwd_logger.debug(
                    "[LWD][ctrl] drop late %s event req=%s: waiter already released",
                    kind,
                    request_id,
                )
                if kind in ("usage", "usage_start"):
                    self._lwd_note_orphan_usage(kind, event)
                continue
            try:
                loop.call_soon_threadsafe(self._deliver_event, event)
            except RuntimeError:
                lwd_logger.info("[LWD][ctrl] dispatch stopping: loop closed")
                return

    def _submit_membership_report(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        request = event.get("request")
        dp_idx = event.get("dp_idx")
        if (
            kind
            not in (
                "membership_ready",
                "membership_released",
                "membership_timeout",
            )
            or not isinstance(dp_idx, int)
            or isinstance(dp_idx, bool)
            or not 0 <= dp_idx < len(self._command_queues)
            or request is None
        ):
            lwd_logger.error("[LWD][ctrl] invalid membership event: %r", event)
            return
        try:
            if self._membership_reporter is None:
                raise RuntimeError("membership reporter is not configured")
            self._membership_reporter.submit(kind, request, dp_idx)
        except Exception as exc:  # noqa: BLE001
            lwd_logger.warning(
                "[LWD][ctrl] membership report submission failed: %s", exc
            )
            self._command_queues[dp_idx].put(
                {
                    "type": "membership_report_result",
                    "kind": kind,
                    "request": request,
                    "dp_idx": dp_idx,
                    "ok": False,
                    "error": str(exc),
                }
            )

    def _lwd_note_orphan_usage(self, kind: str, event: dict[str, Any]) -> None:
        """A usage event without a registration cannot be billed: the cloud
        already released its finished record, so make the loss visible."""
        if kind != "usage":
            # usage_start without a registration is routine: the generation was
            # superseded or aborted before activation.
            lwd_logger.debug(
                "[LWD][ctrl] usage_start without registration req=%s",
                event.get("request_id"),
            )
            return
        usage = event.get("usage")
        with self._lock:
            self._lwd_orphan_usage_events += 1
            dropped = self._lwd_orphan_usage_events
        lwd_logger.error(
            "[LWD][ctrl] BILLING_ALERT orphan usage without registration req=%s "
            "nonce=%s engine=%s prompt=%s completion=%s cached=%s dropped=%d",
            event.get("request_id"),
            event.get("prefix_nonce"),
            event.get("engine_index"),
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            getattr(usage, "cached_tokens", None),
            dropped,
        )

    def _deliver_event(self, event: dict[str, Any]) -> None:
        """Settle futures only on the event-loop thread."""
        kind = event.get("type")
        request_id = event.get("request_id")
        if kind == "probe":
            with self._lock:
                registered = self._probe_futures.get(request_id)
                if registered is None or registered[0] != event.get("engine_index"):
                    return
                self._probe_futures.pop(request_id, None)
                future = registered[1]
            if future.done():
                return
            if event.get("ok"):
                future.set_result(event.get("result"))
            else:
                future.set_exception(RuntimeError(event.get("error") or "probe failed"))
            return
        if kind in ("usage_start", "usage"):
            with self._lock:
                registration = self._usage_futures.get(request_id)
            if registration is None:
                self._lwd_note_orphan_usage(kind, event)
                return
            if registration.prefix_nonce != event.get("prefix_nonce"):
                self._lwd_note_orphan_usage(kind, event)
                return
            if registration.engine_index != event.get("engine_index"):
                if registration.gateway:
                    lwd_logger.error(
                        "[LWD][ctrl] reject gateway usage from wrong DP req=%s "
                        "expected=%d actual=%s",
                        request_id,
                        registration.engine_index,
                        event.get("engine_index"),
                    )
                    if not registration.future.done():
                        registration.future.set_result(None)
                self._lwd_note_orphan_usage(kind, event)
                return
            if kind == "usage_start":
                registration.started.set()
                return
            future = registration.future
            if future.done():
                lwd_logger.warning(
                    "[LWD][ctrl] usage event arrived too late req=%s", request_id
                )
                return
            future.set_result(event.get("usage"))


class LwdCloudControlProcessor:
    """Engine-thread fallback: non-blocking poll answering probes on the
    engine thread (see ``prefix.lwd_probe_responder`` for the off-thread path)."""

    def __init__(
        self,
        pending_queue: Any,
        event_queue: Any,
        poll_budget: int = _CLOUD_PROBE_POLL_BUDGET,
        membership_handler: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._pending_queue = pending_queue
        self._event_queue = event_queue
        self._poll_budget = poll_budget
        self._membership_handler = membership_handler

    def poll(self, coordinator: Any) -> int:
        consumed = 0
        while consumed < self._poll_budget:
            try:
                command = self._pending_queue.get_nowait()
            except queue.Empty:
                break
            consumed += 1
            if command.get("type") != "probe":
                if self._membership_handler is not None:
                    self._membership_handler(command)
                continue
            self._event_queue.put(lwd_answer_probe(command, coordinator))
        return consumed


def _negotiate_lwd_protocol_headers(
    headers: Mapping[str, str],
    expected_mm_abi: str | None,
    *,
    enforce_mm_abi_match: bool,
) -> str | None:
    normalized = {k.lower(): v for k, v in headers.items()}
    return negotiate_lwd_protocol(
        normalized.get(HEADER_PROTOCOL.lower()),
        normalized.get(HEADER_MM_ABI.lower()),
        expected_mm_abi=expected_mm_abi,
        enforce_mm_abi_match=enforce_mm_abi_match,
    )


def _sse_data(obj: Any) -> str:
    return f"data: {json.dumps(obj, separators=(',', ':'))}\n\n"


def _build_chunk(request_id: str, model: str, usage: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [],
        "usage": usage,
    }


def _required_decimal_header(headers: Mapping[str, str], name: str) -> int:
    value = headers.get(name.lower())
    if value is None:
        raise ValueError(f"missing required header {name}")
    if not (value.isascii() and value.isdecimal()):
        raise ValueError(f"{name} must be a non-negative ASCII decimal integer")
    return int(value)


def _required_identity_header(
    headers: Mapping[str, str], name: str, *, named: bool
) -> int | str:
    value = headers.get(name.lower())
    if value is None:
        raise ValueError(f"missing required header {name}")
    return parse_lwd_identity_header(value, named=named)


def _validate_cloud_dp_identity(
    cloud_id: int | str, dp_idx: int, *, named_identities: bool
) -> None:
    if dp_idx < 0:
        raise ValueError("dp_idx must be non-negative")
    if named_identities:
        if not isinstance(cloud_id, str):
            raise ValueError("named cloud_id must be a string")
        parse_lwd_identity_header(cloud_id, named=True)
    elif not isinstance(cloud_id, int) or cloud_id < 0:
        raise ValueError("cloud_id must be a non-negative integer")


def create_lwd_cloud_control_app(
    bridge: LwdCloudControlBridge,
    cloud_id: int | str,
    dp_idx: int,
    processor_fingerprint: bytes | None = None,
    *,
    enforce_mm_abi_match: bool = True,
    probe_timeout: float = 25.0,
    named_identities: bool = False,
) -> Any:
    """Build one fixed-DP app with short probe and activate/usage routes."""
    _validate_cloud_dp_identity(cloud_id, dp_idx, named_identities=named_identities)
    app = FastAPI()
    expected_mm_abi = (
        mm_abi_header_value(processor_fingerprint)
        if processor_fingerprint is not None
        else None
    )

    async def parse_request(
        request: Request,
    ) -> tuple[LwdPrefixManifest, Mapping[str, Any], str, str | None, int]:
        headers = dict(request.headers)
        body = await request.json()
        if not isinstance(body, Mapping):
            raise ValueError("request body must be a JSON object")
        mm_abi_header = _negotiate_lwd_protocol_headers(
            headers,
            expected_mm_abi,
            enforce_mm_abi_match=enforce_mm_abi_match,
        )
        parse_headers: Mapping[str, str] = headers
        if mm_abi_header is not None:
            parse_headers = {
                k: v for k, v in headers.items() if k.lower() != HEADER_PROTOCOL.lower()
            }
            parse_headers[HEADER_PROTOCOL] = PROTOCOL_VERSION
        manifest = LwdPrefixManifest.from_openai_request(parse_headers, body)
        headers_lc = {k.lower(): v for k, v in headers.items()}
        edge_id = _required_identity_header(
            headers_lc, HEADER_EDGE_ID, named=named_identities
        )
        probe_nonce = _required_decimal_header(headers_lc, HEADER_PROBE_NONCE)
        actual_cloud_id = _required_identity_header(
            headers_lc, HEADER_CLOUD_ID, named=named_identities
        )
        if actual_cloud_id != cloud_id:
            raise ValueError(f"{HEADER_CLOUD_ID} does not match this DP listener")
        actual_dp_idx = _required_decimal_header(headers_lc, HEADER_ENGINE_INDEX)
        if actual_dp_idx != dp_idx:
            raise ValueError(f"{HEADER_ENGINE_INDEX} does not match this DP listener")
        display_request_id = manifest.request_id
        manifest = dataclass_replace(
            manifest, request_id=wrap_req_id(edge_id, display_request_id)
        )
        return manifest, body, display_request_id, mm_abi_header, probe_nonce

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/lwd/probe")
    async def probe(request: Request) -> Any:
        try:
            manifest, _, display_id, mm_abi, nonce = await parse_request(request)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"error": f"bad request: {exc}"}, status_code=400)
        reply_key = f"{manifest.request_id}#probe:{nonce}:{cloud_id}:{dp_idx}"
        try:
            result = await bridge.probe(
                dp_idx, manifest, reply_key=reply_key, timeout=probe_timeout
            )
        except TimeoutError as exc:
            lwd_logger.warning(
                "[LWD][ctrl] probe timeout req=%s dp=%d: %s",
                manifest.request_id,
                dp_idx,
                exc,
            )
            return JSONResponse({"error": str(exc)}, status_code=503)
        except Exception as exc:  # noqa: BLE001
            lwd_logger.exception("[LWD][ctrl] handler probe raised")
            return JSONResponse({"error": str(exc)}, status_code=503)
        result = dataclass_replace(
            result,
            request_id=display_id,
            cloud_id=cloud_id,
            engine_index=dp_idx,
        )
        protocol = PROTOCOL_VERSION_MM if mm_abi is not None else PROTOCOL_VERSION
        control_message = result.to_control_message(protocol, mm_abi)
        headers_out = result.to_headers()
        headers_out[HEADER_PROTOCOL] = protocol
        if mm_abi is not None:
            headers_out[HEADER_MM_ABI] = mm_abi
        return JSONResponse(control_message, headers=headers_out)

    @app.post("/v1/lwd/activate")
    async def activate(request: Request) -> Any:
        try:
            manifest, body, display_id, mm_abi, nonce = await parse_request(request)
            registration = bridge.activate(manifest.request_id, dp_idx, nonce)
        except ValueError as exc:
            return JSONResponse({"error": f"bad request: {exc}"}, status_code=400)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"error": str(exc)}, status_code=503)
        model = body.get("model", "edge-cloud-prefix")

        async def events_inner() -> AsyncIterator[str]:
            usage_task = asyncio.create_task(
                bridge.wait_usage(manifest.request_id, registration=registration)
            )
            try:
                while not usage_task.done():
                    done, _ = await asyncio.wait(
                        {usage_task}, timeout=_USAGE_HEARTBEAT_INTERVAL
                    )
                    if not done:
                        yield ": edge-cloud-usage-pending\n\n"
                usage = usage_task.result()
            except asyncio.CancelledError:
                usage_task.cancel()
                await asyncio.gather(usage_task, return_exceptions=True)
                raise
            if usage is None:
                lwd_logger.error(
                    "[LWD][ctrl] usage unavailable req=%s: ending without usage",
                    manifest.request_id,
                )
                yield ": edge-cloud-usage-unavailable\n\n"
                yield "data: [DONE]\n\n"
                return
            yield _sse_data(_build_chunk(display_id, model, usage.to_openai_dict()))
            yield "data: [DONE]\n\n"

        async def events() -> AsyncIterator[str]:
            try:
                async for frame in events_inner():
                    yield frame
            finally:
                bridge.release(manifest.request_id, registration)

        protocol = PROTOCOL_VERSION_MM if mm_abi is not None else PROTOCOL_VERSION
        headers_out = {
            HEADER_PROTOCOL: protocol,
            HEADER_REQUEST_ID: display_id,
            HEADER_CLOUD_ID: str(cloud_id),
            HEADER_ENGINE_INDEX: str(dp_idx),
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
        if mm_abi is not None:
            headers_out[HEADER_MM_ABI] = mm_abi
        return StreamingResponse(
            events(), media_type="text/event-stream", headers=headers_out
        )

    return app


def _bind_control_sockets(endpoints: list[tuple[str, int]]) -> list[socket.socket]:
    sockets: list[socket.socket] = []
    try:
        for host, coord_port in endpoints:
            family = socket.AF_INET6 if ":" in host else socket.AF_INET
            listener = socket.socket(family, socket.SOCK_STREAM)
            try:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((host, coord_port))
                listener.listen(socket.SOMAXCONN)
            except BaseException:
                listener.close()
                raise
            sockets.append(listener)
    except BaseException:
        for listener in sockets:
            listener.close()
        raise
    return sockets


@dataclass
class LwdCloudControlHandle:
    command_queues: list[Any]
    event_queue: Any
    startup: Any | None = None

    def __iter__(self) -> Iterator[Any]:
        # Preserve the original two-value unpacking API for static deployments.
        yield self.command_queues
        yield self.event_queue


def _dynamic_cloud(vllm_config: Any, *, dp: Any | None = None) -> tuple[Any, Any]:
    lwd_config = vllm_config.lwd_config
    parallel_config = vllm_config.parallel_config
    topology = lwd_config.topology
    static_plan = topology.is_static_edge_share_plan
    if not topology.dynamic_membership and not static_plan:
        return None, None
    from vllm.v1.lwd_control.lwd_dynamic_membership import (
        LwdCloudDescriptor,
        LwdCloudStartup,
        LwdDPEndpoint,
        LwdLocalCloud,
    )
    from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_static_plan import (
        LwdStaticPlanCloud,
        lwd_static_cloud_name,
        lwd_static_edge_name,
        lwd_static_plan_coord_endpoint,
    )

    on_demand = topology.on_demand_membership
    if static_plan:
        instance = lwd_config.instance
        name = lwd_static_cloud_name(instance.id)
        cloud_dps = instance.dp
        coord_addr, coord_port = lwd_static_plan_coord_endpoint(cloud_dps[0])
        allowed_edges = {
            lwd_static_edge_name(link.edge)
            for link in topology.instance_links or ()
            if link.cloud == instance.id
        }
        cloud_type: type[Any] = LwdStaticPlanCloud
    else:
        assert topology.dp is not None
        name = lwd_config.instance.name
        assert name is not None
        if on_demand:
            if dp is None:
                raise ValueError("on-demand cloud descriptors require one local DP")
            cloud_dps = (dp,)
        else:
            cloud_dps = topology.dp
        coord_addr = cloud_dps[0].addr
        coord_port = cloud_dps[0].coord_port
        allowed_edges = set()
        cloud_type = LwdLocalCloud
    fingerprint = compute_processor_fingerprint(vllm_config.model_config)
    revision = lwd_config.shared_config_revision or topology.digest
    descriptor = LwdCloudDescriptor(
        protocol_version=1,
        cloud_name=name,
        boot_id=uuid.uuid4().hex,
        config_revision=revision,
        coord_addr=coord_addr,
        coord_port=coord_port,
        capability_digest=f"{revision}:{fingerprint.hex()}",
        dp=tuple(
            LwdDPEndpoint(
                item.dp_idx,
                item.addr,
                item.ctrl_port,
                item.data_port,
                None if on_demand else item.coord_port,
            )
            for item in cloud_dps
        ),
        cloud_dp_size=lwd_config.cloud_dp_size if on_demand else None,
    )
    if static_plan:
        cloud = cloud_type(
            descriptor,
            allowed_edges,
            peer_liveness_timeout_s=(topology.control_plane.peer_liveness_timeout_s),
        )
    else:
        cloud = cloud_type(descriptor)
    startup = None
    if on_demand:
        startup = LwdCloudStartup(cloud, (cloud_dps[0].dp_idx,))
    elif parallel_config.data_parallel_rank == 0:
        startup = LwdCloudStartup(cloud, range(len(cloud_dps)))
    return cloud, startup


def start_lwd_cloud_control_server(
    vllm_config: Any,
) -> LwdCloudControlHandle | tuple[None, None]:
    """Start local DP listeners on one loop, or fail the cloud startup."""
    lwd_config = getattr(vllm_config, "lwd_config", None)
    if lwd_config is None:
        return None, None
    coord_cfg = getattr(lwd_config, "coordination", None)
    if coord_cfg is None or not coord_cfg.enabled or lwd_config.role != "cloud":
        return None, None

    cloud_dps = tuple(lwd_config.instance.dp)
    if not cloud_dps:
        raise ValueError("cloud coordination requires at least one DP")
    dynamic = lwd_config.topology.dynamic_membership
    on_demand = lwd_config.topology.on_demand_membership
    if not on_demand:
        for queue_idx, dp in enumerate(cloud_dps):
            if dp.dp_idx != queue_idx:
                raise ValueError("cloud DP indices must be contiguous and zero-based")
    from vllm.v1.lwd_control.lwd_dynamic_membership import (
        LwdCloudMembership,
        LwdCloudStartupGroup,
        lwd_local_dps,
        mount_lwd_dynamic_membership,
    )
    from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_static_plan import (
        lwd_static_plan_mark_ready,
        lwd_static_plan_mark_released,
    )

    parallel_config = vllm_config.parallel_config
    local_dps = (
        cloud_dps
        if on_demand
        else lwd_local_dps(
            cloud_dps,
            parallel_config.data_parallel_rank,
            parallel_config.data_parallel_size_local,
        )
    )
    dynamic_cloud = None
    dynamic_clouds: dict[int, Any] = {}
    dynamic_startup = None
    plan_membership = lwd_config.topology.is_static_edge_share_plan
    if dynamic and on_demand:
        startups = {}
        for dp in local_dps:
            cloud, startup = _dynamic_cloud(vllm_config, dp=dp)
            dynamic_clouds[dp.dp_idx] = cloud
            startups[dp.dp_idx] = startup
        dynamic_startup = LwdCloudStartupGroup(startups)
    elif dynamic or plan_membership:
        dynamic_cloud, dynamic_startup = _dynamic_cloud(vllm_config)
        dynamic_clouds = {dp.dp_idx: dynamic_cloud for dp in local_dps}

    import uvicorn

    from vllm.utils.system_utils import get_mp_context
    from vllm.v1.lwd_control.lwd_dynamic_membership import lwd_post_json
    from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_membership_reporter import (
        LwdMembershipReporter,
        LwdMembershipReportRouter,
    )

    mp_ctx = get_mp_context()
    local_dp_indices = {dp.dp_idx for dp in local_dps}
    cloud_dp_size = lwd_config.cloud_dp_size or len(cloud_dps)
    command_queues = [
        mp_ctx.Queue() if dp_idx in local_dp_indices else None
        for dp_idx in range(cloud_dp_size)
    ]
    event_queue = mp_ctx.Queue()
    report_routers: dict[int, Any] = {}
    membership_reporter = None
    if dynamic:
        owns_dp0 = 0 in local_dp_indices
        for dp in local_dps:
            dynamic_cloud = dynamic_clouds[dp.dp_idx]
            report_routers[dp.dp_idx] = LwdMembershipReportRouter(
                dynamic_cloud,
                dynamic_cloud.descriptor.coord_addr,
                dynamic_cloud.descriptor.coord_port,
                coord_cfg.connect_timeout,
                lwd_post_json,
                owns_dp0=on_demand or owns_dp0,
            )

        def route_report(kind: str, report: Any) -> Any:
            return report_routers[report.dp_idx].submit(kind, report)

        def complete_report(command: dict[str, Any]) -> None:
            command_queue = command_queues[command["dp_idx"]]
            assert command_queue is not None
            command_queue.put(command)

        membership_reporter = LwdMembershipReporter(route_report, complete_report)
    bridge = LwdCloudControlBridge(
        command_queues,
        event_queue,
        membership_reporter=membership_reporter,
        static_plan_cloud=dynamic_cloud if plan_membership else None,
    )
    cloud_probe_timeout = max(coord_cfg.probe_timeout - PROBE_HEADROOM_S, 1.0)
    # The front-end never builds the model, so its hf_config is still the
    # pre-worker one the edge snapshots in _lwd_prepare.
    fingerprint = compute_processor_fingerprint(vllm_config.model_config)
    lwd_logger.info(
        "[mm-abi] role=cloud instance_id=%s fingerprint=%s",
        lwd_config.instance_id,
        mm_abi_header_value(fingerprint),
    )
    mode = "gateway" if lwd_config.topology.gateway.enabled else "direct"
    app_factory = create_lwd_cloud_control_app
    if lwd_config.topology.gateway.enabled:
        from vllm.v1.lwd_control.control_cloud_scheduler.lwd_gateway_control import (
            create_lwd_gateway_control_app,
        )

        app_factory = create_lwd_gateway_control_app

    def forward_dynamic(command_type: str, request: Any) -> None:
        for dp in cloud_dps:
            command = {"type": command_type, "request": request}
            if dp.dp_idx in local_dp_indices:
                command_queue = command_queues[dp.dp_idx]
                assert command_queue is not None
                command_queue.put(command)
            else:
                lwd_post_json(
                    dp.addr,
                    dp.coord_port,
                    f"/v1/lwd/internal/connections/"
                    f"{command_type.removeprefix('membership_')}",
                    request.to_dict(),
                    coord_cfg.connect_timeout,
                )

    def enqueue_dynamic(dp_idx: int, command_type: str, request: Any) -> None:
        command_queue = command_queues[dp_idx]
        assert command_queue is not None
        command_queue.put({"type": command_type, "request": request})

    def handle_dynamic(dp_idx: int, command_type: str, request: Any) -> None:
        if not on_demand and dp_idx == 0:
            forward_dynamic(command_type, request)
        else:
            enqueue_dynamic(dp_idx, command_type, request)

    if dynamic:
        listen_address = ip_address(coord_cfg.listen_host)
        if listen_address.is_unspecified or listen_address.is_multicast:
            raise ValueError(
                "[LWD] dynamic membership requires a concrete coordination "
                "listen_host because member and prefix listeners use separate addresses"
            )

    listener_apps: list[tuple[Any, str, int]] = []
    for dp in local_dps:
        if dp.coord_port is None:
            raise ValueError(f"cloud DP {dp.dp_idx} has no coord_port")
        dynamic_cloud = dynamic_clouds.get(dp.dp_idx)
        membership_kwargs: dict[str, Any] = {}
        if on_demand:
            assert dynamic_cloud is not None
            assert dp.ctrl_port is not None and dp.data_port is not None
            descriptor = dynamic_cloud.descriptor
            membership_kwargs["cloud_membership"] = LwdCloudMembership(
                cloud_dp_size=cloud_dp_size,
                coord_port=dp.coord_port,
                dp_addr=dp.addr,
                ctrl_port=dp.ctrl_port,
                data_port=dp.data_port,
                boot_id=descriptor.boot_id,
                config_revision=descriptor.config_revision,
                capability_digest=descriptor.capability_digest,
            )
            membership_kwargs["membership_ready"] = partial(
                getattr, dynamic_cloud, "self_ready"
            )
        app = app_factory(
            bridge,
            lwd_config.instance.name if dynamic else lwd_config.instance.id,
            dp.dp_idx,
            fingerprint,
            enforce_mm_abi_match=coord_cfg.enforce_mm_abi_match,
            probe_timeout=cloud_probe_timeout,
            named_identities=dynamic,
            **membership_kwargs,
        )
        if dynamic_cloud is not None:
            if plan_membership:
                mount_lwd_dynamic_membership(
                    app,
                    dynamic_cloud,
                    dp_idx=dp.dp_idx,
                    on_prepare=partial(lwd_static_plan_mark_ready, dynamic_cloud),
                    on_release=partial(lwd_static_plan_mark_released, dynamic_cloud),
                )
            else:
                report_router = report_routers[dp.dp_idx]
                member_app = FastAPI()
                mount_lwd_dynamic_membership(
                    member_app,
                    dynamic_cloud,
                    dp_idx=dp.dp_idx,
                    on_prepare=partial(handle_dynamic, dp.dp_idx, "prepare"),
                    on_release=partial(handle_dynamic, dp.dp_idx, "release"),
                    on_ready=partial(report_router.submit, "membership_ready"),
                    on_released=partial(report_router.submit, "membership_released"),
                    on_timeout=partial(report_router.submit, "membership_timeout"),
                    on_demand=on_demand,
                )
                if ip_address(dp.addr) == listen_address:
                    app.include_router(member_app.router)
                else:
                    listener_apps.append((member_app, dp.addr, dp.coord_port))
        listener_apps.append((app, coord_cfg.listen_host, dp.coord_port))

    servers = [
        uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        for app, _, _ in listener_apps
    ]
    sockets = _bind_control_sockets([(host, port) for _, host, port in listener_apps])
    bridge.start()
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    startup_errors: list[BaseException] = []

    async def serve_all() -> None:
        tasks = [
            asyncio.create_task(server.serve(sockets=[listener]))
            for server, listener in zip(servers, sockets, strict=True)
        ]
        try:
            while not all(server.started for server in servers):
                if any(task.done() for task in tasks):
                    raise RuntimeError("a cloud control listener exited during startup")
                await asyncio.sleep(0.01)
            ready.set()
            await asyncio.gather(*tasks)
        except BaseException as exc:
            if not ready.is_set():
                startup_errors.append(exc)
                ready.set()
            else:
                lwd_logger.error("[LWD] cloud control server stopped: %s", exc)
        finally:
            for server in servers:
                server.should_exit = True
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def run_servers() -> None:
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(serve_all())
        except BaseException as exc:  # noqa: BLE001
            if not ready.is_set():
                startup_errors.append(exc)
                ready.set()
        finally:
            loop.close()

    server_thread = threading.Thread(
        target=run_servers, name="lwd-cloud-ctrl", daemon=True
    )
    server_thread.start()
    closed = threading.Event()

    def close() -> None:
        if closed.is_set():
            return
        closed.set()
        bridge.close()
        if loop.is_running():

            def request_shutdown() -> None:
                for server in servers:
                    server.should_exit = True

            loop.call_soon_threadsafe(request_shutdown)
        server_thread.join(timeout=_SERVER_STOP_TIMEOUT)
        for listener in sockets:
            with contextlib.suppress(OSError):
                listener.close()

    if not ready.wait(timeout=_SERVER_START_TIMEOUT):
        close()
        raise TimeoutError("cloud control listeners did not become ready")
    if startup_errors:
        close()
        raise RuntimeError("failed to start all cloud control listeners") from (
            startup_errors[0]
        )
    atexit.register(close)
    lwd_logger.info(
        "[LWD] cloud control HTTP ready on %s ports=%s cloud_id=%s dp_size=%d mode=%s",
        coord_cfg.listen_host,
        [dp.coord_port for dp in local_dps],
        lwd_config.instance.name or lwd_config.instance.id,
        len(local_dps),
        mode,
    )
    return LwdCloudControlHandle(command_queues, event_queue, dynamic_startup)
