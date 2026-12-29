# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan membership runtime for the static shared edge_share engine."""

from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from vllm.lwd_logger import lwd_logger

from .lwd_discovery import (
    LwdEdgeDiscovery,
    LwdEdgeDiscoveryService,
    lwd_get_json,
    lwd_post_json,
    lwd_read_cloud_descriptor,
)
from .lwd_edge_driver import (
    LwdEdgeCommand,
    LwdEdgeConnectionDriver,
    LwdEdgeRuntimeConnector,
)
from .lwd_edge_runtime import LwdEdgeRuntimeAdapter
from .lwd_protocol import LwdCloudDescriptor, LwdConnectionKey
from .lwd_sessions import LwdEdgeMembership
from .lwd_static_plan import (
    lwd_static_cloud_name,
    lwd_static_edge_name,
    lwd_static_plan_coord_endpoint,
)

if TYPE_CHECKING:
    from vllm.config.lwd import LwdConnectionId, LwdDPConnection
    from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
        LwdEdgeEngineCore,
    )

_PLAN_POLL_INTERVAL_S = 1.0
_CONNECT_TIMEOUT_S = 0.5
_SCAN_INTERVAL_S = 5.0
_MISSING_RETRY_MAX_S = 60.0
_REMOVE_MISSING_AFTER_S = 60.0


@dataclass(frozen=True)
class LwdStaticEdgeSharePlanReloadTick:
    """WAKEUP payload: the engine thread re-reads the static plan file."""


class _LwdStaticPlanScanner:
    """Probe one statically configured cloud coordinator endpoint."""

    def __init__(
        self,
        target: tuple[str, int],
        cloud_instance: Any,
        timeout_s: float,
        get_json: Callable[..., Any] = lwd_get_json,
    ) -> None:
        from .lwd_protocol import LwdDPEndpoint

        self._target = target
        self._cloud_name = lwd_static_cloud_name(cloud_instance.id)
        self._expected_dp = tuple(
            LwdDPEndpoint(dp.dp_idx, dp.addr, dp.ctrl_port, dp.data_port, dp.coord_port)
            for dp in cloud_instance.dp
        )
        self._timeout_s = timeout_s
        self._get_json = get_json

    @property
    def connect_concurrency(self) -> int:
        # A static plan scanner owns one target: keep its discovery probing and
        # session checks serial; separate pair services still run independently.
        return 1

    def scan_once(self) -> tuple[LwdCloudDescriptor, ...]:
        addr, port = self._target
        try:
            descriptor = lwd_read_cloud_descriptor(
                addr,
                port,
                self._timeout_s,
                self._get_json,
            )
        except (OSError, TimeoutError):
            return ()
        if descriptor.cloud_name != self._cloud_name:
            return ()
        if (
            descriptor.coord_addr,
            descriptor.coord_port,
        ) != (self._target[0], self._target[1]):
            raise ValueError("[LWD] cloud descriptor coordinator mismatch")
        if descriptor.dp != self._expected_dp:
            raise ValueError("[LWD] cloud descriptor DP list mismatch")
        return (descriptor,)


@dataclass
class _LwdStaticPlanLink:
    edge_id: int
    cloud_id: int
    edge_name: str
    cloud_name: str
    membership: LwdEdgeMembership
    discovery: LwdEdgeDiscovery
    service: LwdEdgeDiscoveryService


class _LwdStaticPlanEdgeRuntime(LwdEdgeRuntimeAdapter):
    """Map the dynamic membership adapter onto numeric static connections."""

    _runtime_label = "static"

    def __init__(self, engine: LwdEdgeEngineCore) -> None:
        super().__init__(engine)
        self._topology = engine.lwd_config.topology

    def set_topology(self, topology: Any) -> None:
        self._topology = topology

    @staticmethod
    def _static_ids(key: LwdConnectionKey) -> tuple[int, int]:
        edge_prefix, _, edge_text = key.edge_name.partition("-")
        cloud_prefix, _, cloud_text = key.cloud_name.partition("-")
        if edge_prefix != "edge" or cloud_prefix != "cloud":
            raise ValueError("[LWD] invalid static plan membership identity")
        return int(edge_text), int(cloud_text)

    def _runtime_key(self, connection_id: LwdConnectionKey) -> tuple[int, int]:
        _edge_id, cloud_id = self._static_ids(connection_id)
        return (cloud_id, connection_id.dp_idx)

    def build_connection(self, command: LwdEdgeCommand) -> LwdDPConnection:
        from vllm.config.lwd import LwdConnectionId, LwdDPConnection

        key = command.key
        if key is None:
            raise ValueError("[LWD] static plan connection requires its cloud DP")
        edge_id, cloud_id = self._static_ids(key)
        edge = self._topology.instance("edge", edge_id)
        cloud = self._topology.instance("cloud", cloud_id)
        if not any(
            link.edge == edge_id and link.cloud == cloud_id
            for link in self._topology.instance_links or ()
        ):
            raise ValueError(
                f"[LWD] membership pair is not in the static plan: "
                f"edge {edge_id} - cloud {cloud_id}"
            )
        runtime_key = (cloud_id, key.dp_idx)
        existing = self._engine._lwd_runtime_connections.get(runtime_key)
        if existing is not None:
            return existing
        connection = LwdDPConnection(
            LwdConnectionId(edge_id, cloud_id, key.dp_idx),
            edge.dp[key.dp_idx],
            cloud.dp[key.dp_idx],
        )
        self._engine._lwd_runtime_connections[runtime_key] = connection
        self._engine.scheduler.lwd_add_runtime_connection(connection.connection_id)
        self._engine._lwd_register_probe_cloud(connection)
        return connection

    def start_control(
        self, connection: LwdDPConnection, request: Any, cloud_dp_size: int
    ) -> None:
        from vllm.v1.lwd_control.lwd_comm.lwd_control_plane import (
            LwdEdgeControlPlane,
        )
        from vllm.v1.lwd_control.lwd_comm.lwd_source_addr import lwd_ctrl_dp_source
        from vllm.v1.lwd_control.lwd_comm.lwd_zmq_path import make_lwd_zmq_path

        plane = self._engine._lwd_control_plane
        assert isinstance(plane, LwdEdgeControlPlane)
        cloud = connection.cloud
        assert cloud.ctrl_port is not None
        plane.add_link(
            make_lwd_zmq_path(
                "tcp",
                cloud.addr,
                cloud.ctrl_port,
                source_addr=lwd_ctrl_dp_source(connection.edge.addr),
            ),
            connection.connection_id,
            cloud_dp_size,
        )

    def _connection_id(self, connection_id: LwdConnectionKey) -> LwdConnectionId:
        edge_id, cloud_id = self._static_ids(connection_id)
        connection = self._engine._lwd_runtime_connections.get(
            self._runtime_key(connection_id)
        )
        if connection is not None:
            return connection.connection_id
        from vllm.config.lwd import LwdConnectionId

        return LwdConnectionId(edge_id, cloud_id, connection_id.dp_idx)


class LwdStaticEdgeSharePlanRuntime:
    """Own the shared engine's per-pair discovery and static plan revisions."""

    def __init__(self, engine: LwdEdgeEngineCore) -> None:
        self._engine = engine
        self._topology = engine.lwd_config.topology
        self._command_timeout_s = min(
            60.0, self._topology.control_plane.handshake_timeout_s
        )
        self._boot_id = uuid.uuid4().hex
        self._links: dict[int, _LwdStaticPlanLink] = {}
        self._runtime = _LwdStaticPlanEdgeRuntime(engine)
        self._connector = LwdEdgeRuntimeConnector(
            self._runtime,
            timeout_s=self._topology.control_plane.handshake_timeout_s,
        )
        self._watch_stop = threading.Event()
        self._watch_thread: threading.Thread | None = None
        self._closed = False

    @property
    def connector(self) -> LwdEdgeRuntimeConnector:
        return self._connector

    @property
    def current_topology(self) -> Any:
        return self._topology

    def start(self) -> None:
        assert self._topology.instance_links is not None
        for link in self._topology.instance_links:
            self._create_link(link.edge, link.cloud)
        self._start_plan_watcher()
        lwd_logger.info(
            "[LWD] static edge_share plan runtime started: edges=%s",
            [link.edge for link in self._topology.instance_links],
        )

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._watch_stop.set()
        watcher = self._watch_thread
        if watcher is not None and watcher.is_alive():
            watcher.join(timeout=5.0)
        for link in tuple(self._links.values()):
            link.service.stop()
        self._links.clear()

    def _submit(self, command: LwdEdgeCommand) -> None:
        from vllm.v1.engine import EngineCoreRequestType

        self._engine.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, command))

    @staticmethod
    def _http_source(edge: Any) -> str | None:
        from vllm.v1.lwd_control.lwd_comm.lwd_source_addr import lwd_ctrl_dp_source

        addrs = {dp.addr for dp in edge.dp}
        if len(addrs) != 1:
            return None
        return lwd_ctrl_dp_source(next(iter(addrs)))

    def _create_link(self, edge_id: int, cloud_id: int) -> None:
        if edge_id in self._links:
            raise RuntimeError(
                f"[LWD] static edge_share link edge instance_id={edge_id} "
                "already exists"
            )
        edge = self._topology.instance("edge", edge_id)
        cloud = self._topology.instance("cloud", cloud_id)
        edge_name = lwd_static_edge_name(edge_id)
        cloud_name = lwd_static_cloud_name(cloud_id)
        coord_endpoint = lwd_static_plan_coord_endpoint(cloud.dp[0])
        source_addr = self._http_source(edge)
        scanner = _LwdStaticPlanScanner(
            coord_endpoint,
            cloud,
            _CONNECT_TIMEOUT_S,
            get_json=(
                partial(lwd_get_json, source_addr=source_addr)
                if source_addr
                else lwd_get_json
            ),
        )
        membership = LwdEdgeMembership(edge_name, self._boot_id)
        driver = LwdEdgeConnectionDriver(
            self._submit,
            timeout_s=_CONNECT_TIMEOUT_S,
            command_timeout_s=self._command_timeout_s,
            post_json=(
                partial(lwd_post_json, source_addr=source_addr)
                if source_addr
                else lwd_post_json
            ),
        )
        discovery = LwdEdgeDiscovery(
            scanner,  # type: ignore[arg-type]
            membership,
            driver,
            remove_missing_after_s=_REMOVE_MISSING_AFTER_S,
            release_executor=ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"lwd-static-edge-release-{edge_id}",
            ),
            retry_max_s=_MISSING_RETRY_MAX_S,
        )
        service = LwdEdgeDiscoveryService(
            discovery,
            scan_interval_s=_SCAN_INTERVAL_S,
            missing_retry_max_seconds=_MISSING_RETRY_MAX_S,
        )
        self._links[edge_id] = _LwdStaticPlanLink(
            edge_id=edge_id,
            cloud_id=cloud_id,
            edge_name=edge_name,
            cloud_name=cloud_name,
            membership=membership,
            discovery=discovery,
            service=service,
        )
        service.start()

    def _start_plan_watcher(self) -> None:
        try:
            self._plan_mtime_ns: int | None = os.stat(
                self._engine.lwd_config.path
            ).st_mtime_ns
        except OSError:
            self._plan_mtime_ns = None
        self._watch_thread = threading.Thread(
            target=self._watch_plan_file,
            name="lwd-static-edge-share-plan-watch",
            daemon=True,
        )
        self._watch_thread.start()

    def _watch_plan_file(self) -> None:
        path = self._engine.lwd_config.path
        while not self._watch_stop.wait(_PLAN_POLL_INTERVAL_S):
            try:
                mtime_ns = os.stat(path).st_mtime_ns
            except OSError:
                continue
            if mtime_ns == self._plan_mtime_ns:
                continue
            self._plan_mtime_ns = mtime_ns
            from vllm.v1.engine import EngineCoreRequestType

            self._engine.input_queue.put_nowait(
                (
                    EngineCoreRequestType.WAKEUP,
                    LwdStaticEdgeSharePlanReloadTick(),
                )
            )

    def handle_plan_reload(self) -> None:
        if self._closed:
            return
        from vllm.config.lwd.topology import (
            LwdStaticEdgeSharePlanUpdate,
            LwdTopology,
            LwdTopologyUpdateRejected,
            diff_static_edge_share_plan,
        )

        try:
            candidate = LwdTopology.from_file(self._engine.lwd_config.path)
        except ValueError as exc:
            lwd_logger.error(
                "[LWD] static edge_share plan rejected: invalid file: %s", exc
            )
            return
        except OSError as exc:
            lwd_logger.error(
                "[LWD] static edge_share plan rejected: unreadable file: %s", exc
            )
            return
        if candidate.digest == self._topology.digest:
            lwd_logger.info("[LWD] static edge_share plan file changed with no effect")
            return
        verdict = diff_static_edge_share_plan(self._topology, candidate)
        if isinstance(verdict, LwdTopologyUpdateRejected):
            lwd_logger.error(
                "[LWD] static edge_share plan rejected: %s", verdict.reason
            )
            return
        assert isinstance(verdict, LwdStaticEdgeSharePlanUpdate)
        try:
            self._apply_update(verdict, candidate)
        except Exception:
            lwd_logger.exception(
                "[LWD] static edge_share plan update failed; keeping current plan"
            )

    def _link_alive(
        self, edge_id: int, cloud_id: int, edge_name: str, cloud_name: str
    ) -> bool:
        link = self._links.get(edge_id)
        if link is not None and link.discovery.has_local_link_state(cloud_name):
            return True
        if any(
            connection.connection_id.edge_id == edge_id
            and connection.connection_id.cloud_id == cloud_id
            for connection in tuple(self._engine._lwd_runtime_connections.values())
        ):
            return True
        return self._connector.has_pair(edge_name, cloud_name)

    def _apply_update(self, update: Any, new_topology: Any) -> bool:
        removed_specs = [
            (
                link.edge,
                link.cloud,
                lwd_static_edge_name(link.edge),
                lwd_static_cloud_name(link.cloud),
            )
            for link in update.removed_links
        ]
        alive = [spec for spec in removed_specs if self._link_alive(*spec)]
        if alive:
            lwd_logger.error(
                "[LWD] static edge_share plan rejected: removed pair still alive: %s",
                alive,
            )
            return False
        paused: list[_LwdStaticPlanLink] = []
        try:
            for edge_id, _cloud_id, _edge_name, _cloud_name in removed_specs:
                link = self._links.get(edge_id)
                if link is None:
                    continue
                link.service.pause()
                paused.append(link)
            if any(link.service.is_alive() for link in paused):
                lwd_logger.error(
                    "[LWD] static edge_share plan rejected: could not quiesce "
                    "discovery for removed pairs"
                )
                for link in paused:
                    link.service.resume()
                return False
            alive = [spec for spec in removed_specs if self._link_alive(*spec)]
            if alive:
                lwd_logger.error(
                    "[LWD] static edge_share plan rejected: removed pair still "
                    "alive after pause: %s",
                    alive,
                )
                for link in paused:
                    link.service.resume()
                return False
        except Exception:
            for link in paused:
                try:
                    link.service.resume()
                except Exception:
                    lwd_logger.exception(
                        "[LWD] failed to resume discovery after plan rejection"
                    )
            raise
        for link in paused:
            link.service.stop()
        for edge_id, _cloud_id, _edge_name, _cloud_name in removed_specs:
            self._links.pop(edge_id, None)
        self._topology = new_topology
        self._runtime.set_topology(new_topology)
        for link in update.added_links:
            self._create_link(link.edge, link.cloud)
        lwd_logger.info(
            "[LWD] static edge_share plan applied: +%s -%s",
            [link.edge for link in update.added_links],
            [link.edge for link in update.removed_links],
        )
        return True


def lwd_start_static_edge_share_plan(
    engine: LwdEdgeEngineCore,
) -> tuple[LwdEdgeRuntimeConnector, LwdStaticEdgeSharePlanRuntime]:
    topology = engine.lwd_config.topology
    if not topology.is_static_edge_share_plan:
        raise ValueError(
            "[LWD] static edge_share plan runtime requires a static edge_share plan"
        )
    if engine.lwd_config.instance_id != 0:
        raise ValueError(
            "[LWD] static edge_share shared engine must run edge 0 primary"
        )
    runtime = LwdStaticEdgeSharePlanRuntime(engine)
    runtime.start()
    return runtime.connector, runtime
