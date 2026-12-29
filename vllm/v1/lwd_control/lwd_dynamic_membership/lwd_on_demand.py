# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-triggered lifecycle for one edge-to-cloud DP connection."""

from __future__ import annotations

import uuid
from collections.abc import Callable

from .lwd_connection_pool import LwdOnDemandConnectionPool
from .lwd_discovery import LwdJsonPoster, lwd_post_json
from .lwd_edge_driver import (
    LwdEdgeCommand,
    LwdEdgeRuntime,
    LwdEdgeRuntimeConnector,
)
from .lwd_edge_driver import (
    LwdEdgeConnectionDriver as LwdEdgeDriver,
)
from .lwd_protocol import LwdCloudDescriptor, LwdConnectionKey, LwdPrepareRequest
from .lwd_sessions import LwdEdgeMembership, LwdEdgeView


class LwdOnDemandEdgeLifecycle:
    def __init__(self, membership: LwdEdgeMembership, driver: LwdEdgeDriver) -> None:
        self._membership = membership
        self._driver = driver
        self._views: dict[LwdConnectionKey, LwdEdgeView] = {}

    def connect(
        self, key: LwdConnectionKey, descriptor: LwdCloudDescriptor
    ) -> LwdEdgeView:
        if descriptor.connection_keys(key.edge_name) != (key,):
            raise ValueError("[LWD] on-demand descriptor must contain exactly its DP")
        view = self._views.get(key)
        if view is not None and view.descriptor != descriptor:
            raise ValueError(f"[LWD] descriptor conflict for {key}")
        if view is None:
            view = self._membership.prepare(descriptor, uuid.uuid4().hex)
            self._views[key] = view
        request = LwdPrepareRequest(
            protocol_version=descriptor.protocol_version,
            edge_name=self._membership.edge_name,
            edge_boot_id=self._membership.edge_boot_id,
            cloud_name=descriptor.cloud_name,
            cloud_boot_id=descriptor.boot_id,
            descriptor_revision=descriptor.descriptor_revision,
            dp_indices=(key.dp_idx,),
            session=view.session,
            capability_digest=descriptor.capability_digest,
        )
        self._driver.prepare(descriptor, request)
        self._driver.connect(key, request)
        self._membership.mark_dp_ready(view, key.dp_idx)
        self._driver.on_ready(view)
        return view

    def release(self, view: LwdEdgeView, *, drain_timeout_s: float) -> None:
        key = view.descriptor.connection_keys(self._membership.edge_name)[0]
        self._membership.begin_release(view)
        try:
            self._driver.release(view, drain_timeout_s=drain_timeout_s)
        finally:
            self._complete_release(key, view)

    def _complete_release(self, key: LwdConnectionKey, view: LwdEdgeView) -> None:
        try:
            self._membership.complete_release(view)
        finally:
            self._views.pop(key, None)


def lwd_create_on_demand_pool(
    *,
    runtime: LwdEdgeRuntime,
    submit: Callable[[LwdEdgeCommand], None],
    edge_name: str,
    http_timeout_s: float,
    handshake_timeout_s: float,
    post_json: LwdJsonPoster = lwd_post_json,
) -> tuple[LwdEdgeRuntimeConnector, LwdOnDemandConnectionPool]:
    connector = LwdEdgeRuntimeConnector(runtime, timeout_s=handshake_timeout_s)
    driver = LwdEdgeDriver(
        submit,
        post_json=post_json,
        timeout_s=http_timeout_s,
        command_timeout_s=min(60.0, handshake_timeout_s),
    )
    lifecycle = LwdOnDemandEdgeLifecycle(
        LwdEdgeMembership(edge_name, uuid.uuid4().hex), driver
    )
    return connector, LwdOnDemandConnectionPool(edge_name, lifecycle)
