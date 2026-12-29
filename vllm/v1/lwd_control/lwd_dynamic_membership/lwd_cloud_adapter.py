# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real cloud Engine seams used by the dynamic membership state machine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.lwd_logger import lwd_logger

from .lwd_protocol import (
    LwdConnectionKey,
    LwdPrepareRequest,
    LwdRequestOwnershipError,
)

if TYPE_CHECKING:
    from vllm.config.lwd import LwdConnectionId, LwdDPConnection
    from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_engine import (
        LwdCloudEngineCoreMixin,
    )


class LwdCloudEngineAdapter:
    """Keep Worker RPC, MQ ownership and ZMQ revocation on the Engine thread."""

    def __init__(self, engine: LwdCloudEngineCoreMixin) -> None:
        self._engine = engine

    def key(self, request: LwdPrepareRequest) -> LwdConnectionKey:
        return LwdConnectionKey(
            request.edge_name, request.cloud_name, self._engine._lwd_engine_index
        )

    def _connection(self, key: LwdConnectionKey) -> LwdDPConnection:
        connection = self._engine._lwd_dynamic_connection(key.edge_name)
        expected = (key.cloud_name, key.dp_idx)
        actual = (
            connection.connection_id.cloud_id,
            connection.connection_id.dp_idx,
        )
        if actual != expected:
            raise ValueError(
                f"[LWD] dynamic connection {actual} does not belong to {expected}"
            )
        return connection

    @staticmethod
    def _require_one_worker(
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
                f"[LWD] dynamic Host {operation} for {connection_id} requires "
                f"exactly one Worker endpoint; results={results!r}"
            )

    def prepare_connection(
        self, request: LwdPrepareRequest, key: LwdConnectionKey
    ) -> None:
        if request.cloud_name != self._engine.lwd_config.instance.name:
            raise ValueError("[LWD] internal PREPARE reached the wrong cloud")
        connection = self._connection(key)
        results = self._engine.model_executor.collective_rpc(
            "lwd_build_runtime_connection", args=(connection,)
        )
        self._require_one_worker("build", connection.connection_id, results)
        self._engine._lwd_wire_runtime_hint_mq(connection.connection_id)
        if connection.connection_id not in self._engine._lwd_done_mqs:
            raise RuntimeError(
                f"[LWD] dynamic Host MQ wiring failed for {connection.connection_id}"
            )
        results = self._engine.model_executor.collective_rpc(
            "lwd_reset_peer_connection", args=(connection.connection_id,)
        )
        self._require_one_worker("reset", connection.connection_id, results)
        from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import (
            LwdLinkRegistration,
        )

        self._engine._lwd_control_plane.allow_dynamic_edge(
            LwdLinkRegistration(
                edge_name=request.edge_name,
                edge_boot_id=request.edge_boot_id,
                session_id=request.session,
                cloud_name=request.cloud_name,
                cloud_boot_id=request.cloud_boot_id,
                descriptor_revision=request.descriptor_revision,
                capability_digest=request.capability_digest,
            )
        )

    def wait_connection(self, key: LwdConnectionKey) -> None:
        connection_id = self._connection(key).connection_id
        results = self._engine.model_executor.collective_rpc(
            "lwd_wait_runtime_connection", args=(connection_id, 0.0)
        )
        self._require_one_worker("wait", connection_id, results)

    def report_ready(self, request: LwdPrepareRequest, dp_idx: int) -> bool:
        return self._report("membership_ready", request, dp_idx)

    def report_released(self, request: LwdPrepareRequest, dp_idx: int) -> bool:
        return self._report("membership_released", request, dp_idx)

    def _report(self, kind: str, request: LwdPrepareRequest, dp_idx: int) -> bool:
        event_queue = self._engine.cloud_control_event_queue
        if event_queue is None:
            raise RuntimeError("[LWD] dynamic membership has no DP report queue")
        event_queue.put({"type": kind, "request": request, "dp_idx": dp_idx})
        return False

    def report_timed_out(self, request: LwdPrepareRequest, dp_idx: int) -> bool:
        return self._report("membership_timeout", request, dp_idx)

    def stale_peers(self, timeout_s: float) -> set[str]:
        plane = self._engine._lwd_control_plane
        return {peer.instance_id for peer in plane.stale_peers(timeout_s)}

    def retire_requests(self, key: LwdConnectionKey) -> None:
        self._engine._lwd_retire_connection_requests(
            self._connection(key).connection_id
        )

    def expire_connection(self, key: LwdConnectionKey) -> None:
        connection_id = self._connection(key).connection_id
        self._engine._lwd_retire_connection_requests(connection_id)
        request_ids = self._engine._lwd_ledger.expire_connection(
            connection_id,
            lambda request_id: self._owns_request(key, request_id),
        )
        active_ids = [
            request_id
            for request_id in request_ids
            if request_id in self._engine.scheduler.requests
        ]
        if active_ids:
            self._engine.abort_requests(active_ids)

    def connection_idle(self, key: LwdConnectionKey) -> bool:
        self._engine._lwd_drain_irecv_completions()
        connection_id = self._connection(key).connection_id
        ledger = self._engine._lwd_ledger
        if ledger.pending_seqnos.get(connection_id):
            return False
        if any(
            self._engine._lwd_connection_of(peer) == connection_id
            for peer in ledger.request_routes.values()
        ):
            return False
        if any(
            self._owns_request(key, request_id)
            for request_id in self._engine.scheduler.requests
        ):
            return False
        if any(
            self._owns_request(key, request_id)
            for request_id in ledger.retired_pending_add
        ):
            return False
        for notify in self._engine.scheduler.pending_c2e:
            for request_id in notify.req_ids:
                peer = ledger.request_routes.get(
                    request_id
                ) or ledger.retired_routes.get(request_id)
                if peer is None:
                    if self._owns_request(key, request_id):
                        return False
                elif self._engine._lwd_connection_of(peer) == connection_id:
                    return False
        return True

    @staticmethod
    def _owns_request(key: LwdConnectionKey, request_id: str) -> bool:
        try:
            key.request_parts(request_id)
        except LwdRequestOwnershipError:
            return False
        except ValueError:
            return True
        return True

    def remove_connection(self, key: LwdConnectionKey) -> None:
        connection_id = self._connection(key).connection_id
        # [drain-trace] error level on purpose: the default log config only
        # shows error, and these action markers make the remove leg of the
        # release flow observable during network-break reproduction.
        lwd_logger.error(
            "[drain-trace] remove ENTERED conn=%s", connection_id
        )
        try:
            results = self._engine.model_executor.collective_rpc(
                "lwd_remove_runtime_connection", args=(connection_id,)
            )
            self._require_one_worker("remove", connection_id, results, allow_absent=True)
            lwd_logger.error(
                "[drain-trace] remove rpc OK conn=%s results=%r",
                connection_id,
                results,
            )
        except Exception:
            # Mirror of the edge's finish_release tolerance. A worker whose
            # channel thread is stuck in a network-bound syscall cannot
            # finish shutdown within its 2s budget; its IOs were popped from
            # _UCX_IOS regardless of the failure (lwd_remove_runtime_
            # connection pops even on a failed shutdown), so they will
            # never be reused. The connection-state cleanup below MUST
            # still complete -- aborting here left the drain wedged in
            # DRAINING and the edge's every preconnect got 409 Conflict
            # with no path back. (A worker that never ran the RPC at all
            # -- dead executor -- leaves its IOs registered; that class
            # has no data plane anyway and only a process restart
            # recovers it.)
            lwd_logger.exception(
                "[LWD] dynamic cloud data-plane removal for %s incomplete; "
                "finishing the connection-state release anyway",
                connection_id,
            )
        for queues in (self._engine._lwd_hint_mqs, self._engine._lwd_done_mqs):
            mq = queues.pop(connection_id, None)
            if mq is not None:
                mq.shutdown()
        ledger = self._engine._lwd_ledger
        ledger.retired_routes = {
            request_id: peer
            for request_id, peer in ledger.retired_routes.items()
            if self._engine._lwd_connection_of(peer) != connection_id
        }
        ledger.latest_seqnos.pop(connection_id, None)
        ledger.failed_connections.discard(connection_id)
        forget = getattr(self._engine, "_lwd_forget_dynamic_connection", None)
        if forget is not None:
            forget(
                connection_id,
                lambda request_id: self._owns_request(key, request_id),
            )
        self._engine._lwd_seen_connections.discard(connection_id)
        self._engine._lwd_edges = {
            peer
            for peer in self._engine._lwd_edges
            if self._engine._lwd_connection_of(peer) != connection_id
        }
        lwd_logger.error(
            "[drain-trace] remove CLEANUP DONE conn=%s", connection_id
        )

    def revoke_connection(self, key: LwdConnectionKey) -> None:
        lwd_logger.error("[drain-trace] revoke ENTERED key=%s", key)
        self._engine._lwd_control_plane.revoke_dynamic_edge(key.edge_name)
