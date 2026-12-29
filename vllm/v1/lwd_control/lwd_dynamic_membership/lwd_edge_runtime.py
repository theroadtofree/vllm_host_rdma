# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real Engine adapter and background discovery assembly for dynamic edges."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from vllm.lwd_logger import lwd_logger

from .lwd_discovery import (
    LwdCloudScanner,
    LwdEdgeDiscovery,
    LwdEdgeDiscoveryService,
    lwd_get_json,
    lwd_post_json,
)
from .lwd_edge_driver import (
    LwdEdgeCommand,
    LwdEdgeConnectionDriver,
    LwdEdgeRuntimeConnector,
)
from .lwd_on_demand import lwd_create_on_demand_pool
from .lwd_protocol import LwdConnectionKey
from .lwd_sessions import LwdEdgeMembership

if TYPE_CHECKING:
    from vllm.config.lwd import LwdConnectionId, LwdDPConnection
    from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
        LwdEdgeEngineCore,
    )

    from .lwd_connection_pool import LwdOnDemandConnectionPool


def _lwd_make_connection(command: LwdEdgeCommand) -> LwdDPConnection:
    from vllm.config.lwd import LwdConnectionId, LwdDP, LwdDPConnection

    key = command.key
    assert key is not None
    endpoint = next(
        endpoint for endpoint in command.descriptor.dp if endpoint.dp_idx == key.dp_idx
    )
    coord_port = endpoint.coord_port
    if coord_port is None and (
        key.dp_idx == 0 or command.descriptor.cloud_dp_size is not None
    ):
        coord_port = command.descriptor.coord_port
    cloud = LwdDP(
        dp_idx=endpoint.dp_idx,
        addr=endpoint.addr,
        ctrl_port=endpoint.ctrl_port,
        data_port=endpoint.data_port,
        coord_port=coord_port,
    )
    return LwdDPConnection(
        LwdConnectionId(key.edge_name, key.cloud_name, key.dp_idx), command.edge, cloud
    )


def _lwd_make_zmq_path(addr: str, port: int, source_addr: str | None = None) -> str:
    from vllm.v1.lwd_control.lwd_comm.lwd_zmq_path import make_lwd_zmq_path

    return make_lwd_zmq_path("tcp", addr, port, source_addr=source_addr)


@dataclass(frozen=True)
class LwdEdgeParamsReady:
    connection_id: LwdConnectionKey

    @classmethod
    def from_connection_id(cls, connection_id: LwdConnectionId) -> LwdEdgeParamsReady:
        if not isinstance(connection_id.edge_id, str) or not isinstance(
            connection_id.cloud_id, str
        ):
            raise ValueError("[LWD] dynamic params require named instances")
        return cls(
            LwdConnectionKey(
                connection_id.edge_id, connection_id.cloud_id, connection_id.dp_idx
            )
        )


class LwdEdgeRuntimeAdapter:
    """Calls real Engine/Worker objects only from the Engine thread."""

    _runtime_label = "dynamic"

    def __init__(
        self,
        engine: LwdEdgeEngineCore,
        *,
        connection_factory: Callable[[LwdEdgeCommand], LwdDPConnection] = (
            _lwd_make_connection
        ),
        zmq_path: Callable[[str, int, str | None], str] = _lwd_make_zmq_path,
    ) -> None:
        self._engine = engine
        self._connection_factory = connection_factory
        self._zmq_path = zmq_path
        self._release_request_ids: dict[tuple[str, int], tuple[str, ...]] = {}
        self._connection_pool: LwdOnDemandConnectionPool | None = None

    def bind_connection_pool(self, pool: LwdOnDemandConnectionPool) -> None:
        self._connection_pool = pool

    @property
    def edge_name(self) -> str:
        name = self._engine.lwd_config.instance.name
        assert name is not None
        return name

    def _runtime_key(self, connection_id: LwdConnectionKey) -> tuple[int | str, int]:
        return (connection_id.cloud_name, connection_id.dp_idx)

    def build_connection(self, command: LwdEdgeCommand) -> LwdDPConnection:
        key = command.key
        if key is None or key.edge_name != self.edge_name:
            raise ValueError("[LWD] dynamic connection belongs to another edge")
        runtime_key = (key.cloud_name, key.dp_idx)
        existing = self._engine._lwd_runtime_connections.get(runtime_key)
        if existing is not None:
            return existing
        command.edge = self._engine.lwd_config.instance.dp[0]
        connection = self._connection_factory(command)
        self._engine._lwd_runtime_connections[runtime_key] = connection
        self._engine.scheduler.lwd_add_runtime_connection(connection.connection_id)
        self._engine._lwd_register_probe_cloud(connection)
        return connection

    def open_host(self, connection: LwdDPConnection) -> None:
        results = self._engine.model_executor.collective_rpc(
            "lwd_build_runtime_connection", args=(connection,)
        )
        self._require_one_worker("build", connection.connection_id, results)

    def wait_host(self, connection: LwdDPConnection, timeout_s: float) -> bool:
        results = self._engine.model_executor.collective_rpc(
            "lwd_wait_runtime_connection", args=(connection.connection_id, timeout_s)
        )
        if sum(result is False for result in results) == 1 and all(
            result in (None, False) for result in results
        ):
            return False
        self._require_one_worker("wait", connection.connection_id, results)
        return True

    def _require_one_worker(
        self,
        operation: str,
        connection_id: LwdConnectionId,
        results: list[Any],
        *,
        allow_absent: bool = False,
    ) -> None:
        present = sum(result is True for result in results)
        if (present != 1 and not (allow_absent and present == 0)) or any(
            result not in (None, True) for result in results
        ):
            raise RuntimeError(
                f"[LWD] {self._runtime_label} Host {operation} for {connection_id} "
                "requires "
                f"exactly one Worker endpoint; results={results!r}"
            )

    def start_control(
        self, connection: LwdDPConnection, request: Any, cloud_dp_size: int
    ) -> None:
        from vllm.v1.lwd_control.lwd_comm.lwd_control_plane import LwdEdgeControlPlane
        from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdLinkRegistration
        from vllm.v1.lwd_control.lwd_comm.lwd_source_addr import lwd_ctrl_dp_source

        plane = self._engine._lwd_control_plane
        assert isinstance(plane, LwdEdgeControlPlane)
        cloud = connection.cloud
        assert cloud.ctrl_port is not None
        pool = self._connection_pool
        on_session_revoked = (
            partial(
                pool.invalidate,
                LwdConnectionKey(
                    self.edge_name,
                    request.cloud_name,
                    connection.connection_id.dp_idx,
                ),
                request.session,
            )
            if pool is not None
            else None
        )
        plane.add_link(
            # The edge dials the cloud: THIS connection's edge DP addr as the
            # source (libzmq 'tcp://src:0;dst:port' connect syntax), the
            # dynamic-membership twin of the engine's increment add_link.
            self._zmq_path(
                cloud.addr,
                cloud.ctrl_port,
                lwd_ctrl_dp_source(connection.edge.addr),
            ),
            connection.connection_id,
            cloud_dp_size,
            registration=LwdLinkRegistration(
                edge_name=request.edge_name,
                edge_boot_id=request.edge_boot_id,
                session_id=request.session,
                cloud_name=request.cloud_name,
                cloud_boot_id=request.cloud_boot_id,
                descriptor_revision=request.descriptor_revision,
                capability_digest=request.capability_digest,
            ),
            on_session_revoked=on_session_revoked,
        )

    def open_route(self, connection_id: LwdConnectionKey) -> None:
        runtime_key = self._runtime_key(connection_id)
        connection = self._engine._lwd_runtime_connections[runtime_key]
        real_id = connection.connection_id
        params = self._engine._lwd_cloud_params.get(real_id)
        if params is None:
            raise RuntimeError(f"[LWD] {real_id} has no scheduling limits")
        self._engine._lwd_check_cloud_params(real_id, params)
        self._check_prefix(real_id, params)
        self._engine._lwd_serviceable_connections.add(runtime_key)
        self._engine.scheduler.lwd_add_runtime_route(real_id)

    def _check_prefix(self, connection_id: LwdConnectionId, params: Any) -> None:
        enabled = self._engine._lwd_prefix_enabled
        if enabled != params.prefix_caching:
            raise RuntimeError(
                f"[LWD] prefix caching mismatch on {connection_id}: "
                f"edge={enabled} cloud={params.prefix_caching}"
            )
        capability = self._capability(params)
        for existing_id in tuple(self._engine._lwd_cloud_params):
            if existing_id == connection_id:
                continue
            runtime_key = (existing_id.cloud_id, existing_id.dp_idx)
            if runtime_key not in self._engine._lwd_serviceable_connections:
                continue
            other = self._engine._lwd_cloud_params[existing_id]
            if capability != self._capability(other):
                raise RuntimeError(
                    f"[LWD] inconsistent prefix capabilities: {connection_id}"
                )

    @staticmethod
    def _capability(params: Any) -> tuple[int, int, bool, bool]:
        return (
            params.hash_block_size,
            params.prefix_alignment_tokens,
            params.prefix_alignment_required,
            params.prefix_use_eagle,
        )

    def configure_prefix(self) -> None:
        if self._engine._lwd_cloud_params:
            self._engine._lwd_configure_prefix_cache()

    def begin_release(
        self, connection_id: LwdConnectionKey, *, abort_requests: bool = True
    ) -> None:
        real_id = self._connection_id(connection_id)
        runtime_key = self._runtime_key(connection_id)
        self._engine._lwd_draining_connections.add(runtime_key)
        self._engine._lwd_serviceable_connections.discard(runtime_key)
        request_ids = self._engine.scheduler.lwd_begin_connection_release(real_id)
        self._release_request_ids[runtime_key] = request_ids
        if abort_requests:
            self._engine._lwd_abort_dynamic_requests(real_id, request_ids)

    def abort_release(self, connection_id: LwdConnectionKey) -> None:
        real_id = self._connection_id(connection_id)
        runtime_key = (connection_id.cloud_name, connection_id.dp_idx)
        request_ids = self._release_request_ids.get(runtime_key, ())
        self._engine._lwd_abort_dynamic_requests(real_id, request_ids)

    def connection_idle(self, connection_id: LwdConnectionKey) -> bool:
        real_id = self._connection_id(connection_id)
        return self._engine.scheduler.lwd_connection_idle(
            real_id
        ) and self._engine._lwd_connection_batches_empty(real_id)

    def finish_release(self, connection_id: LwdConnectionKey) -> None:
        real_id = self._connection_id(connection_id)
        try:
            results = self._engine.model_executor.collective_rpc(
                "lwd_remove_runtime_connection", args=(real_id,)
            )
            self._require_one_worker("remove", real_id, results, allow_absent=True)
        except Exception:
            # A worker whose channel thread is stuck in a network-bound
            # syscall cannot finish shutdown within its 2s budget; the IOs
            # were popped from _UCX_IOS regardless of the failure, so they
            # will never be reused. The engine-state release below must
            # still complete -- aborting here (the old behavior) left the
            # runtime connection registered-but-not-serviceable, which
            # wedged every later request on this cloud.
            lwd_logger.exception(
                "[LWD] runtime data-plane removal for %s incomplete; "
                "finishing the engine-state release anyway",
                real_id,
            )
        done = threading.Event()
        self._engine._lwd_control_plane.remove_link(real_id, done=done)
        if not done.wait(30.0):
            raise TimeoutError(f"[LWD] control link removal timed out: {real_id}")
        self._engine.scheduler.lwd_finish_connection_release(real_id)
        runtime_key = self._runtime_key(connection_id)
        self._engine._lwd_runtime_connections.pop(runtime_key, None)
        self._engine._lwd_serviceable_connections.discard(runtime_key)
        self._engine._lwd_cloud_params.pop(real_id, None)
        self._engine._lwd_clouds.pop(real_id, None)
        if self._engine._lwd_mixed is not None:
            self._engine._lwd_mixed.clear_connection(real_id)
        self._engine._lwd_probe_manager.unregister_connection(real_id)
        self._engine._lwd_heartbeat.forget(real_id)
        # A later connection with the same name is a fresh session: do not
        # carry the old incarnation's epoch, Range metadata answering state or
        # DOWN recovery stream into it.
        self._engine._lwd_connection_epochs.pop(real_id, None)
        self._engine._lwd_range_metadata.pop(real_id, None)
        self._engine._lwd_down_recovery.forget(real_id)
        self._engine._lwd_draining_connections.discard(runtime_key)
        self._release_request_ids.pop(runtime_key, None)
        self.configure_prefix()

    def _connection_id(self, connection_id: LwdConnectionKey) -> LwdConnectionId:
        connection = self._engine._lwd_runtime_connections.get(
            self._runtime_key(connection_id)
        )
        if connection is not None:
            return connection.connection_id
        from vllm.config.lwd import LwdConnectionId

        return LwdConnectionId(
            connection_id.edge_name, connection_id.cloud_name, connection_id.dp_idx
        )


def lwd_create_edge_on_demand_pool(
    engine: LwdEdgeEngineCore,
) -> tuple[LwdEdgeRuntimeConnector, LwdOnDemandConnectionPool]:
    topology = engine.lwd_config.topology
    name = engine.lwd_config.instance.name
    assert name is not None

    def submit(command: LwdEdgeCommand) -> None:
        from vllm.v1.engine import EngineCoreRequestType

        engine.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, command))

    from vllm.v1.lwd_control.lwd_comm.lwd_source_addr import lwd_ctrl_http_source

    source_addr = lwd_ctrl_http_source(engine.lwd_config)
    runtime = LwdEdgeRuntimeAdapter(engine)
    connector, pool = lwd_create_on_demand_pool(
        runtime=runtime,
        submit=submit,
        edge_name=name,
        http_timeout_s=topology.gateway.connect_timeout,
        handshake_timeout_s=topology.control_plane.handshake_timeout_s,
        post_json=(
            partial(lwd_post_json, source_addr=source_addr)
            if source_addr
            else lwd_post_json
        ),
    )
    runtime.bind_connection_pool(pool)
    return connector, pool


def lwd_start_edge_discovery(
    engine: LwdEdgeEngineCore,
) -> tuple[LwdEdgeRuntimeConnector, LwdEdgeDiscoveryService]:
    command_timeout_s = min(
        60.0, engine.lwd_config.topology.control_plane.handshake_timeout_s
    )
    discovery = engine.lwd_config.topology.discovery
    assert discovery is not None
    name = engine.lwd_config.instance.name
    assert name is not None
    runtime = LwdEdgeRuntimeAdapter(engine)
    connector = LwdEdgeRuntimeConnector(
        runtime,
        timeout_s=engine.lwd_config.topology.control_plane.handshake_timeout_s,
    )

    def submit(command: LwdEdgeCommand) -> None:
        from vllm.v1.engine import EngineCoreRequestType

        engine.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, command))

    # Bind the edge's control-plane source IP on every discovery/driver
    # HTTP egress (policy routing): one source only exists while every DP
    # of the instance shares one addr — distinct addrs stay unbound.
    from vllm.v1.lwd_control.lwd_comm.lwd_source_addr import lwd_ctrl_http_source

    source_addr = lwd_ctrl_http_source(engine.lwd_config)
    driver = LwdEdgeConnectionDriver(
        submit,
        timeout_s=discovery.connect_timeout,
        command_timeout_s=command_timeout_s,
        post_json=(
            partial(lwd_post_json, source_addr=source_addr)
            if source_addr
            else lwd_post_json
        ),
    )
    membership = LwdEdgeMembership(name, uuid.uuid4().hex)
    scanner = LwdCloudScanner(
        discovery,
        (
            partial(lwd_get_json, source_addr=source_addr)
            if source_addr
            else lwd_get_json
        ),
    )
    service = LwdEdgeDiscoveryService(
        LwdEdgeDiscovery(
            scanner,
            membership,
            driver,
            remove_missing_after_s=discovery.remove_missing_after_s,
            release_executor=ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lwd-edge-release"
            ),
        ),
        scan_interval_s=discovery.scan_interval_s,
        missing_retry_max_seconds=discovery.missing_retry_max_seconds,
    )
    lwd_logger.info(
        "[LWD] dynamic edge timeouts discovery_http=%.1fs "
        "handshake=%.1fs command=%.1fs release=%.1fs",
        discovery.connect_timeout,
        engine.lwd_config.topology.control_plane.handshake_timeout_s,
        command_timeout_s,
        driver._release_timeout_s,
    )
    service.start()
    return connector, service
