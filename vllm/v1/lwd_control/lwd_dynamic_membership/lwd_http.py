# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP0 HTTP adapter for dynamic membership, separate from inference routes."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .lwd_protocol import LwdDPReport, LwdPrepareRequest
from .lwd_sessions import (
    LwdLocalCloud,
    LwdMembershipError,
    LwdPrepareResponse,
    LwdSessionState,
)

logger = logging.getLogger(__name__)

LwdMembershipCallback = Callable[[LwdPrepareRequest], None]
LwdReadyCallback = Callable[[LwdDPReport], LwdPrepareResponse]
LwdReleasedCallback = Callable[[LwdDPReport], LwdSessionState]


def _error(exc: Exception) -> JSONResponse:
    if isinstance(exc, LwdMembershipError):
        not_ready = str(exc).startswith("NOT_READY")
        code = "NOT_READY" if not_ready else "SESSION_CONFLICT"
        return JSONResponse(
            {"error": code, "detail": str(exc)},
            status_code=503 if not_ready else 409,
        )
    return JSONResponse({"error": "BAD_REQUEST", "detail": str(exc)}, status_code=400)


def _report_builder_result(future: asyncio.Future[None]) -> None:
    try:
        future.result()
    except Exception:  # noqa: BLE001
        logger.exception("[LWD] asynchronous connection preparation failed")


def _submit(callback: Callable[..., Any], *args: Any) -> asyncio.Future[Any]:
    return asyncio.get_running_loop().run_in_executor(None, callback, *args)


def create_lwd_dynamic_membership_app(
    cloud: LwdLocalCloud,
    *,
    on_prepare: LwdMembershipCallback | None = None,
    on_release: LwdMembershipCallback | None = None,
) -> FastAPI:
    """Serve only DP0 discovery/session routes; UCX work stays off this loop."""
    app = FastAPI()

    @app.get("/v1/lwd/discovery")
    async def discovery() -> Any:
        try:
            return cloud.describe().discovery_dict()
        except (ValueError, LwdMembershipError) as exc:
            return _error(exc)

    @app.get("/v1/lwd/descriptor")
    async def descriptor() -> Any:
        try:
            described = cloud.describe()
        except (ValueError, LwdMembershipError) as exc:
            return _error(exc)
        return JSONResponse(
            described.to_dict(), headers={"ETag": f'"{described.descriptor_revision}"'}
        )

    async def parse(request: Request) -> LwdPrepareRequest:
        return LwdPrepareRequest.from_dict(await request.json())

    @app.post("/v1/lwd/connections/prepare")
    async def prepare(request: Request) -> JSONResponse:
        try:
            parsed = await parse(request)
            accepted = cloud.prepare(parsed)
            if accepted.status is LwdSessionState.DRAINING:
                previous = cloud.draining_request(parsed.edge_name)
                if previous is None or previous.session != accepted.session:
                    raise LwdMembershipError("DRAINING session disappeared")
                if on_release is not None:
                    _submit(on_release, previous).add_done_callback(
                        _report_builder_result
                    )
            elif on_prepare is not None:
                _submit(on_prepare, parsed).add_done_callback(_report_builder_result)
        except (ValueError, LwdMembershipError) as exc:
            return _error(exc)
        return JSONResponse(
            {"status": accepted.status.value, "session": accepted.session},
            status_code=200 if accepted.status is LwdSessionState.READY else 202,
        )

    @app.post("/v1/lwd/connections/status")
    async def status(request: Request) -> JSONResponse:
        try:
            current = cloud.status(await parse(request))
        except (ValueError, LwdMembershipError) as exc:
            return _error(exc)
        return JSONResponse(
            {"status": current.status.value, "session": current.session}
        )

    @app.post("/v1/lwd/connections/release")
    async def release(request: Request) -> JSONResponse:
        try:
            parsed = await parse(request)
            previous = cloud.status(parsed).status
            state = cloud.release(parsed)
            if on_release is not None and previous not in (
                LwdSessionState.DRAINING,
                LwdSessionState.DOWN,
            ):
                _submit(on_release, parsed).add_done_callback(_report_builder_result)
        except (ValueError, LwdMembershipError) as exc:
            return _error(exc)
        return JSONResponse(
            {"status": state.value, "session": parsed.session}, status_code=202
        )

    return app


def _create_lwd_internal_membership_app(
    on_prepare: LwdMembershipCallback | None,
    on_release: LwdMembershipCallback | None,
    on_ready: LwdReadyCallback | None,
    on_released: LwdReleasedCallback | None,
    on_timeout: Callable[[LwdDPReport], Any] | None = None,
) -> FastAPI:
    app = FastAPI()

    async def accept(
        request: Request, callback: LwdMembershipCallback | None
    ) -> JSONResponse:
        try:
            parsed = LwdPrepareRequest.from_dict(await request.json())
        except (ValueError, TypeError) as exc:
            return _error(exc)
        if callback is None:
            return _error(ValueError("internal connection command is not configured"))
        _submit(callback, parsed).add_done_callback(_report_builder_result)
        return JSONResponse(
            {"status": "PRECONNECTING", "session": parsed.session}, status_code=202
        )

    @app.post("/v1/lwd/internal/connections/prepare")
    async def prepare(request: Request) -> JSONResponse:
        return await accept(request, on_prepare)

    @app.post("/v1/lwd/internal/connections/release")
    async def release(request: Request) -> JSONResponse:
        return await accept(request, on_release)

    async def report(request: Request, callback: Callable[[LwdDPReport], Any]) -> Any:
        try:
            parsed = LwdDPReport.from_dict(await request.json())
            accepted = await _submit(callback, parsed)
        except (ValueError, TypeError, LwdMembershipError) as exc:
            return _error(exc)
        status = (
            accepted.status if isinstance(accepted, LwdPrepareResponse) else accepted
        )
        return JSONResponse(
            {"status": status.value, "session": parsed.request.session},
            status_code=200
            if status in (LwdSessionState.READY, LwdSessionState.DOWN)
            else 202,
        )

    @app.post("/v1/lwd/internal/connections/ready")
    async def ready(request: Request) -> JSONResponse:
        if on_ready is None:
            return _error(ValueError("READY reporting is not configured"))
        return await report(request, on_ready)

    @app.post("/v1/lwd/internal/connections/released")
    async def released(request: Request) -> JSONResponse:
        if on_released is None:
            return _error(ValueError("release reporting is not configured"))
        return await report(request, on_released)

    @app.post("/v1/lwd/internal/connections/timeout")
    async def timeout(request: Request) -> JSONResponse:
        if on_timeout is None:
            return _error(ValueError("timeout reporting is not configured"))
        return await report(request, on_timeout)

    return app


def mount_lwd_dynamic_membership(
    app: FastAPI,
    cloud: LwdLocalCloud,
    *,
    dp_idx: int,
    on_prepare: LwdMembershipCallback | None = None,
    on_release: LwdMembershipCallback | None = None,
    on_ready: LwdReadyCallback | None = None,
    on_released: LwdReleasedCallback | None = None,
    on_timeout: Callable[[LwdDPReport], Any] | None = None,
) -> None:
    if dp_idx == 0:
        membership_app = create_lwd_dynamic_membership_app(
            cloud, on_prepare=on_prepare, on_release=on_release
        )
        app.include_router(membership_app.router)
        membership_app = _create_lwd_internal_membership_app(
            None, None, on_ready, on_released, on_timeout
        )
    else:
        membership_app = _create_lwd_internal_membership_app(
            on_prepare, on_release, on_ready, on_released, on_timeout
        )
    app.include_router(membership_app.router)
