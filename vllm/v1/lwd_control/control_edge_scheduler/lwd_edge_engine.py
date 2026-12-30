# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Edge engine core: the control plane to every cloud DP rank, the check of
each cloud's scheduling limits and the request entry (edge admission +
announcement to the routed cloud DP rank; communication stays in the engine).

Stepping is the native step_with_batch_queue, adapted at construction: host
comm sizes the queue for dynamic scale-out (max instances x 2 slots), device
comm uses a depth-3 queue with one slot dynamically reserved for UNEMBED;
is_pooling_model=True (no native sample_tokens) and an executor proxy (a
normally completed batch returning None becomes a placeholder).

Startup blocks until every cloud DP rank accepted the handshake and sent its
scheduling limits, within one handshake timeout; any failure stops the
engine. There is no self-healing: restart the whole group.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any

from vllm.config.lwd import LwdConnectionId, LwdTopologyIncrement
from vllm.config.lwd.topology import (
    LWD_PEER_PROGRESS_TIMEOUT_S,
    LwdDPConnection,
)
from vllm.distributed.lwd.lwd_data_plane import lwd_get_data_plane
from vllm.distributed.lwd.lwd_payload_scrambler import lwd_register_scramble_peer
from vllm.distributed.lwd.lwd_types import LwdChannelType
from vllm.exceptions import VLLMValidationError
from vllm.lwd_logger import lwd_logger
from vllm.outputs import RequestError
from vllm.v1.core.sched.output import LwdBatchType
from vllm.v1.engine import (
    EngineCoreOutputs,
    EngineCoreRequest,
    EngineCoreRequestType,
    FinishReason,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_executor_proxy import (
    LwdEdgeExecutorProxy,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_prefix_control import (
    LwdEdgePrefixControl,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_probe import (
    LwdEdgeProbeManager,
    LwdProbeCompletion,
    LwdProbeSubmission,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_scheduler import (
    LwdEdgeScheduler,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_gateway_activation import (
    LwdGatewayActivationManager,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_heartbeat import (
    LwdHeartbeatMonitor,
    LwdHeartbeatVerdict,
)
from vllm.v1.lwd_control.control_scheduler.lwd_base_engine import (
    LwdBaseEngineCore,
)
from vllm.v1.lwd_control.control_scheduler.lwd_base_scheduler import LwdReqPhase
from vllm.v1.lwd_control.lwd_comm.lwd_control_plane import (
    LwdEdgeControlPlane,
    LwdPeerNotRegisteredError,
)
from vllm.v1.lwd_control.lwd_comm.lwd_data_plane_hooks import (
    notify_data_plane_added,
)
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LWD_SAMPLING_DEFAULTS,
    LwdAbortNotify,
    LwdC2eNotify,
    LwdCloudHeartbeat,
    LwdCloudParamsNotify,
    LwdEdgeToCloudMessage,
    LwdExtra,
    LwdGrammarStatusNotify,
    LwdMessage,
    LwdPing,
    LwdPong,
    LwdPrefixReadyNotify,
    LwdRangeNotify,
    LwdRefillNotify,
    LwdRequestNotify,
    LwdSeqnoDiscardItem,
    LwdSeqnoDiscardRequest,
    LwdSeqnoDiscardResponse,
    lwd_decode_cloud_to_edge,
    lwd_encode_message,
    lwd_encode_reasoning_parser_kwargs,
    lwd_encode_structured_outputs,
)
from vllm.v1.lwd_control.lwd_comm.lwd_mm_identity import (
    compute_processor_fingerprint,
    mm_abi_header_value,
)
from vllm.v1.lwd_control.lwd_comm.lwd_prefix import (
    LWD_REQUEST_EXECUTION_PER_TOKEN_S,
    LWD_REQUEST_EXECUTION_TIMEOUT_S,
)
from vllm.v1.lwd_control.lwd_comm.lwd_restart_hooks import notify_cloud_restarted
from vllm.v1.lwd_control.lwd_comm.lwd_seqno_recovery import (
    LWD_MAX_CONTROL_GAP,
    LwdSeqnoRecovery,
)
from vllm.v1.lwd_control.lwd_comm.lwd_source_addr import lwd_ctrl_dp_source
from vllm.v1.lwd_control.lwd_comm.lwd_zmq_path import make_lwd_zmq_path
from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_connection_pool import (
    LwdOnDemandConnectionPool,
)
from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_discovery import (
    LwdEdgeDiscoveryService,
)
from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_edge_driver import (
    LwdEdgeCommand,
    LwdEdgeRuntimeConnector,
)
from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_edge_runtime import (
    LwdEdgeParamsReady,
    lwd_create_edge_on_demand_pool,
    lwd_start_edge_discovery,
)
from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_protocol import LwdConnectionKey
from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_static_edge_share_runtime import (
    LwdStaticEdgeSharePlanReloadTick,
    LwdStaticEdgeSharePlanRuntime,
    lwd_start_static_edge_share_plan,
)
from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_static_plan import (
    lwd_static_cloud_name,
    lwd_static_edge_name,
)
from vllm.v1.lwd_control.lwd_exceptions import LwdTransferFailedError
from vllm.v1.lwd_control.lwd_mixed.lwd_edge_mixed import LwdEdgeMixedGrammar
from vllm.v1.lwd_control.lwd_mixed.lwd_replay import LwdMixedReplay
from vllm.v1.lwd_control.lwd_mixed.lwd_trusted_planner import (
    LwdMixedGrammarError,
    LwdTrustedGrammarPlanner,
)
from vllm.v1.lwd_observability import lwd_observability
from vllm.v1.request import Request
from vllm.v1.worker.lwd_edge.lwd_edge_mm_cache import (
    LWD_MM_HASH_CACHE_MAX_BYTES,
    request_vision_tokens,
    vision_token_bytes,
)

# Device comm reserves the last of three slots for UNEMBED when DOWN is
# pending. Without DOWN, EMBED can use all three.
LWD_EDGE_BATCH_QUEUE_DEPTH = 3
# Host comm (UCX) scales the instance count dynamically, so the queue is
# sized once for the maximum deployment instead of the assembly-time
# connection count: LWD_EDGE_HOST_MAX_INSTANCES x slots. 2 slots is the
# per-connection
# end-to-end window (the cloud's early-recv pump caps in-flight UP chunks
# per connection at 2); deeper per-connection queuing only accumulates
# behind its backpressure.
LWD_EDGE_HOST_MAX_INSTANCES = 4
LWD_EDGE_HOST_SLOTS_PER_INSTANCE = 2
LWD_PREFIX_READY_TIMEOUT_S = 60.0
# Liveness sweep rate limit: the verdict's latency granularity.
_LWD_SWEEP_INTERVAL_S = 1.0
# Seconds without ANY cloud activity (heartbeat or a valid business frame)
# before the edge tears that cloud DP's data-plane links down and gates new
# requests to it; the next heartbeat or business frame releases the gate.
# Also bounds the in-flight failure latency of the teardown. This threshold
# and the cloud's heartbeat cadence (LWD_HELLO_INTERVAL_S in
# lwd_cloud_engine) are the two halves of ONE liveness contract — the
# judge's threshold and the sender's pace — so any change must consider
# both files together. Business traffic is a second, independent evidence
# of life: a heartbeat frame queued behind a busy outbound FIFO must not
# make a healthy cloud look dead.
_LWD_DOWN_STREAM_IDLE_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class _LwdEdgeRequestProgress:
    updated_at: float
    first_down_deadline: float
    down_started: bool = False


class _LwdHeartbeatSweepTick:
    """`WAKEUP` payload: the IO-thread liveness driver says a silence
    verdict is due on an engine that may be idle; the engine thread (the
    single writer) runs the sweep."""


_LWD_HEARTBEAT_SWEEP_TICK = _LwdHeartbeatSweepTick()


class LwdUnsupportedRequestError(VLLMValidationError):
    """The edge cannot honor a requested capability."""


class LwdEdgeEngineCore(LwdBaseEngineCore):
    """Edge PO engine: control plane to every cloud DP rank, cloud limits
    check and native stepping."""

    lwd_scheduler_cls = LwdEdgeScheduler
    lwd_role = "edge"
    scheduler: LwdEdgeScheduler

    def __init__(self, *args: Any, lwd_dp_size: int, **kwargs: Any) -> None:
        # This edge engine process's generation: an engine instance
        # attribute -- _lwd_assemble passes it into the control-plane
        # spec (hence into every static hello). The payload scrambler
        # registers the session the connection's hello carried (a
        # dynamic link's hello carries its per-cloud session), so both
        # ends derive the same factors. A fresh UUID per process start
        # is what rotates them on an edge restart without any operator
        # action.
        self._lwd_session_id = uuid.uuid4().hex
        super().__init__(*args, lwd_dp_size=lwd_dp_size, **kwargs)

    def _lwd_prepare(self, vllm_config: Any) -> None:
        # Hash the MM identity pre-worker, like the cloud front-end does:
        # Ascend model construction normalizes hf_config in place.
        self._lwd_processor_fingerprint: bytes | None = None
        coordination = vllm_config.lwd_config.coordination
        if coordination is None or not coordination.enabled:
            return
        fingerprint = compute_processor_fingerprint(vllm_config.model_config)
        lwd_logger.info(
            "[mm-abi] role=edge instance_id=%s fingerprint=%s",
            vllm_config.lwd_config.instance_id,
            mm_abi_header_value(fingerprint),
        )
        self._lwd_processor_fingerprint = fingerprint

    def _lwd_assemble(self) -> None:
        # Runtime-added connections (elastic scale-out), keyed by
        # (cloud_id, dp_idx): the engine thread puts, the control-plane IO
        # thread only gets — a keyed read cannot observe a half-applied add.
        self._lwd_runtime_connections: dict[tuple[int | str, int], LwdDPConnection] = {}
        # The session each settled connection's hello actually carried:
        # the scrambler re-registration (peer-up and heartbeat) must replay
        # exactly that value, since the cloud registers the same session
        # from the hello -- a dynamic link's hello carries its per-cloud
        # session, a static one the engine's own.
        self._lwd_connection_sessions: dict[LwdConnectionId, str] = {}
        # Only connections whose data-plane links are ready open for service.
        # A refused build keeps the connection control-plane only; the next
        # detected increment retries that half.
        self._lwd_serviceable_connections: set[tuple[int | str, int]] = set()
        self._lwd_draining_connections: set[tuple[int | str, int]] = set()
        self._lwd_dynamic_connector: LwdEdgeRuntimeConnector | None = None
        self._lwd_dynamic_service: (
            LwdEdgeDiscoveryService | LwdStaticEdgeSharePlanRuntime | None
        ) = None
        self._lwd_on_demand_pool: LwdOnDemandConnectionPool | None = None
        self._lwd_prefix_enabled = bool(
            self.vllm_config.cache_config.enable_prefix_caching
        )
        self._lwd_check_tenant_key_setup()
        self._lwd_prefix_control = (
            LwdEdgePrefixControl(self, LWD_PREFIX_READY_TIMEOUT_S)
            if self._lwd_prefix_enabled
            else None
        )
        self._lwd_cloud_params: dict[LwdConnectionId, LwdCloudParamsNotify] = {}
        self._lwd_mixed: LwdEdgeMixedGrammar | None = None
        if self.lwd_config.topology.feature_ctrl.mixed_structured_output:
            self._lwd_mixed = LwdEdgeMixedGrammar(
                planner=LwdTrustedGrammarPlanner.from_config(self.vllm_config),
                cloud_params=self._lwd_cloud_params,
                replay=LwdMixedReplay(self.vllm_config),
                send=self._lwd_try_send,
            )
        gateway = self.lwd_config.topology.gateway
        lwd_logger.info(
            "[LWD] coordination mode=%s gateway_url=%s",
            "gateway" if gateway.enabled else "direct",
            gateway.url if gateway.enabled else "-",
        )
        if self.lwd_config.topology.on_demand_membership:
            self._lwd_dynamic_connector, self._lwd_on_demand_pool = (
                lwd_create_edge_on_demand_pool(self)
            )
        manager_cls = (
            LwdGatewayActivationManager if gateway.enabled else LwdEdgeProbeManager
        )
        manager_options = (
            {"connection_pool": self._lwd_on_demand_pool} if gateway.enabled else {}
        )
        self._lwd_probe_manager = manager_cls(
            self.vllm_config,
            lambda: self.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None)),
            processor_fingerprint=self._lwd_processor_fingerprint,
            **manager_options,
        )
        self._lwd_probe_chains: dict[str, list[bytes]] = {}
        self._lwd_rejection_reasons: dict[str, tuple[int, str, str]] = {}
        self._lwd_skipped_abort_notifies: dict[LwdConnectionId, int] = {}
        # Bytes one vision token costs in the edge encoder cache; admission
        # refuses a request whose media does not fit next to the live set.
        self._lwd_mm_token_bytes: int | None = vision_token_bytes(
            self.vllm_config.model_config.hf_config,
            self.vllm_config.model_config.dtype,
        )
        if self._lwd_mm_token_bytes is None:
            lwd_logger.warning(
                "[LWD] encoder cache byte budget not enforced: the vision "
                "config does not expose out_hidden_size"
            )
        else:
            lwd_logger.info(
                "[LWD] encoder cache budget %d bytes = %d vision tokens "
                "(%d bytes per token)",
                LWD_MM_HASH_CACHE_MAX_BYTES,
                LWD_MM_HASH_CACHE_MAX_BYTES // self._lwd_mm_token_bytes,
                self._lwd_mm_token_bytes,
            )
        self._lwd_ping_seqno = 0
        self._lwd_connection_epochs: dict[LwdConnectionId, int] = {}
        self._lwd_range_metadata: dict[
            LwdConnectionId, dict[int, tuple[float, LwdRangeNotify]]
        ] = {}
        self._lwd_request_progress: dict[str, _LwdEdgeRequestProgress] = {}
        self._lwd_last_progress_sweep = 0.0
        host_plane = self.lwd_config.topology.deployment.data_plane_host
        # A missing DOWN frame blocks every later DOWN receive on this
        # connection until the recv watchdog fires.  Use the same effective
        # budget as the cloud's UP watchdog so the symmetric data loss
        # scenarios behave identically on both receiving sides.
        self._lwd_down_stream_idle_timeout_s = (
            host_plane.request_progress_idle_timeout_s
            if host_plane is not None
            else max(_LWD_DOWN_STREAM_IDLE_TIMEOUT_S, 60.0)
        )
        self._lwd_down_recovery = LwdSeqnoRecovery(
            "lwd_down",
            self._lwd_send_seqno_query,
            self._lwd_schedule_seqno_discard,
            self._lwd_reset_connection,
            gap_timeout_s=(
                host_plane.seqno_gap_timeout_s if host_plane is not None else 5.0
            ),
            query_timeout_s=(
                host_plane.control_query_timeout_s if host_plane is not None else 10.0
            ),
        )
        self.scheduler.lwd_on_tokens = self._lwd_note_down_progress
        self.scheduler.lwd_on_finish = self._lwd_finish_request
        self.scheduler.lwd_has_pending = lambda: (
            self._lwd_probe_manager.pending
            or self._lwd_down_recovery.pending
            or bool(self._lwd_prefix_control and self._lwd_prefix_control.pending)
            or bool(self._lwd_mixed and self._lwd_mixed.pending)
        )
        self._lwd_cloud_params_received = threading.Event()
        # Liveness is owned by LwdHeartbeatMonitor, created BEFORE the
        # control plane starts: its IO thread dispatches payloads into this
        # engine immediately, and a frame arriving mid-assembly (long
        # handshake or params waits) must land in an existing monitor, not
        # a half-constructed object. The engine only wires the monitor to
        # its consumers; it holds no liveness state of its own.
        self._lwd_heartbeat = LwdHeartbeatMonitor(
            LWD_PEER_PROGRESS_TIMEOUT_S,
            _LWD_SWEEP_INTERVAL_S,
            teardown_on_silent=not (
                self.lwd_config.topology.dynamic_membership
                or self.lwd_config.topology.is_static_edge_share_plan
            ),
            probe=self._lwd_send_ping,
        )
        self._lwd_sweep_tick_queued = False
        self._lwd_heartbeat_lock = threading.Lock()
        self._lwd_pending_heartbeat_verdict: LwdHeartbeatVerdict | None = None
        self._lwd_pending_heartbeat_retire_routes: set[LwdConnectionId] = set()
        self._lwd_applied_heartbeat_generation = 0
        self._lwd_retired_heartbeat_routes: set[LwdConnectionId] = set()
        self._lwd_heartbeat.subscribe(self._lwd_enqueue_heartbeat_verdict)
        # Adopted-cloud state must exist before the control plane starts:
        # a cloud's scheduling limits can arrive mid-assembly (the startup
        # wait below is exactly that arrival), and the params handler
        # adopts into these — same reason the liveness accounts live here.
        self._lwd_clouds: dict[LwdConnectionId, LwdPeer] = {}
        plane = self._lwd_start_control_plane(generation=self._lwd_session_id)
        assert isinstance(plane, LwdEdgeControlPlane)
        plan_mode = self.lwd_config.topology.is_static_edge_share_plan
        handshake_timeout_s = plane.spec.config.handshake_timeout_s
        # Assembly-time anchor: while this wait runs the engine serves
        # NOTHING (no io loop yet), so a request sent during it produces
        # zero engine logs by design — this line is how you tell that
        # state apart from a stuck engine thread.
        if plan_mode:
            lwd_logger.info(
                "[edge] static edge_share plan runtime active "
                "(scene=edge_share data_plane_comm=host "
                "data_plane_host.deployment=in_process); starts with zero "
                "active pairs and the member runtime admits each cloud when ready"
            )
        else:
            lwd_logger.info(
                "[edge] waiting for cloud handshakes: %d planned connections "
                "(timeout %.0fs)",
                len(self.lwd_config.initial_connections),
                handshake_timeout_s,
            )
            deadline = time.monotonic() + handshake_timeout_s
            self._lwd_clouds.update(plane.wait_until_ready(handshake_timeout_s))
            # Seed the accounts for the discovered connections (a beat that
            # already arrived mid-assembly wins over the seeding). tuple()
            # snapshot: _lwd_clouds also gains entries on the control-plane
            # IO thread (a cloud's limits adopt mid-assembly), and a
            # Python-level dict iteration raises on that insert while
            # tuple(dict) completes in C.
            for connection in tuple(self._lwd_clouds):
                self._lwd_heartbeat.note_adopted(connection)
            expected = len(self._lwd_clouds)
            while len(self._lwd_cloud_params) < expected:
                if not self._lwd_cloud_params_received.wait(
                    max(0.0, deadline - time.monotonic())
                ):
                    missing = expected - len(self._lwd_cloud_params)
                    raise RuntimeError(
                        f"[LWD] edge engine init failed: {missing} of "
                        f"{expected} cloud DP ranks accepted the handshake "
                        f"but sent no scheduling limits within "
                        f"{handshake_timeout_s}s"
                    )
                self._lwd_cloud_params_received.clear()
            # Snapshot: a straggler cloud completes its handshake after the
            # wait and its limits land on the IO thread while this loop runs.
            for connection, params in tuple(self._lwd_cloud_params.items()):
                self._lwd_adopt_cloud(connection, self._lwd_clouds[connection], params)
            if (
                not self.lwd_config.topology.dynamic_membership
                or self._lwd_cloud_params
            ):
                self._lwd_configure_prefix_cache()
        self.scheduler.lwd_send_to_cloud = self._lwd_send_to_cloud
        self.scheduler.lwd_refill_abort = self._lwd_abort_refill
        self.is_pooling_model = True
        if self.lwd_config.topology.is_host_comm:
            # Host comm scales instances dynamically, so size for the
            # maximum once (see LWD_EDGE_HOST_MAX_INSTANCES); the queue
            # survives scale-out without re-assembly.
            self.batch_queue_size = (
                LWD_EDGE_HOST_MAX_INSTANCES * LWD_EDGE_HOST_SLOTS_PER_INSTANCE
            )
        else:
            self.batch_queue_size = LWD_EDGE_BATCH_QUEUE_DEPTH
        self.batch_queue = deque(maxlen=self.batch_queue_size)
        self.scheduler.lwd_embed_queue_has_capacity = self._lwd_embed_queue_has_capacity
        self.step_fn = self.step_with_batch_queue
        self.model_executor = LwdEdgeExecutorProxy(self.model_executor)
        if plan_mode:
            self._lwd_dynamic_connector, self._lwd_dynamic_service = (
                lwd_start_static_edge_share_plan(self)
            )
        elif (
            self.lwd_config.topology.dynamic_membership
            and not self.lwd_config.topology.on_demand_membership
        ):
            self._lwd_dynamic_connector, self._lwd_dynamic_service = (
                lwd_start_edge_discovery(self)
            )
        lwd_logger.info(
            "[edge] engine assembled: %d cloud DP ranks, native batch-queue "
            "stepping depth=%d",
            len(self._lwd_clouds),
            self.batch_queue_size,
        )

    def _lwd_enqueue_heartbeat_verdict(self, verdict: LwdHeartbeatVerdict) -> None:
        with self._lwd_heartbeat_lock:
            pending = self._lwd_pending_heartbeat_verdict
            newest_generation = max(
                self._lwd_applied_heartbeat_generation,
                pending.generation if pending is not None else 0,
            )
            if verdict.generation <= newest_generation:
                return
            self._lwd_pending_heartbeat_retire_routes.update(verdict.failed_routes)
            self._lwd_pending_heartbeat_verdict = verdict
        # A full queue already guarantees engine activity; step also drains
        # the latest slot, so no state is lost with the wakeup.
        with contextlib.suppress(queue.Full):
            self.input_queue.put_nowait(
                (EngineCoreRequestType.WAKEUP, "heartbeat_verdict")
            )

    def _lwd_apply_heartbeat_verdict(self) -> None:
        with self._lwd_heartbeat_lock:
            verdict = self._lwd_pending_heartbeat_verdict
            self._lwd_pending_heartbeat_verdict = None
            retire_routes = self._lwd_pending_heartbeat_retire_routes
            self._lwd_pending_heartbeat_retire_routes = set()
            if (
                verdict is None
                or verdict.generation <= self._lwd_applied_heartbeat_generation
            ):
                return
            self._lwd_applied_heartbeat_generation = verdict.generation
        try:
            self.scheduler.lwd_update_silent_routes(verdict.silent_routes)
        except Exception:
            lwd_logger.exception("[LWD] applying silent heartbeat routes failed")
        try:
            self._lwd_apply_silent_clouds(verdict)
        except Exception:
            lwd_logger.exception("[LWD] applying silent heartbeat clouds failed")
        try:
            self._lwd_retire_failed_routes(retire_routes)
        except Exception:
            lwd_logger.exception("[LWD] retiring failed heartbeat routes failed")

    def _lwd_retire_failed_routes(self, failed_routes: set[LwdConnectionId]) -> None:
        failed = failed_routes - self._lwd_retired_heartbeat_routes
        self._lwd_retired_heartbeat_routes = set(failed_routes)
        for connection in failed:
            self._lwd_reset_connection(connection, "heartbeat confirmed silent")

    def _lwd_check_tenant_key_setup(self) -> None:
        # TODO(lwd): tenant_key_file is a stopgap. When tenant identity moves
        # to a different mechanism, remove or rework this gate. Prefix caching
        # off leaves the key unread; with it on, a missing key falls back to a
        # shared escaped key (warning only) but a configured yet unreadable key
        # is fatal — fail fast so the operator fixes it and restarts.
        coordination = self.lwd_config.coordination
        if coordination is None or not coordination.enabled:
            return
        if not self._lwd_prefix_enabled:
            return
        if not coordination.tenant_key_file:
            lwd_logger.warning(
                "[LWD] prefix caching is on but tenant_key_file is unset; "
                "requests fall back to a shared escaped key"
            )
            return
        try:
            with open(coordination.tenant_key_file, "rb") as key_file:
                key_file.read()
        except OSError as exc:
            raise ValueError(
                "[LWD] tenant key file unavailable: "
                f"{coordination.tenant_key_file} ({exc}); fix the tenant key "
                "configuration and restart the service"
            ) from exc

    def _lwd_apply_silent_clouds(self, verdict: LwdHeartbeatVerdict) -> None:
        """Route the cloud-grained verdict to the active probe sink.

        Direct and gateway coordination modes install different managers.
        Dispatch by type so a gateway deployment never calls a
        direct-probe-only method, which would raise on every monitor emit
        (one per sweep) and be logged as a subscriber failure. An unknown
        manager is a wiring error, not a state to silently ignore.
        """
        manager = self._lwd_probe_manager
        if isinstance(manager, (LwdEdgeProbeManager, LwdGatewayActivationManager)):
            manager.set_silent_clouds(verdict.silent_clouds)
        else:
            raise TypeError(
                "[LWD] unsupported probe manager for the liveness verdict: "
                f"{type(manager).__name__}"
            )

    def _lwd_apply_topology_increment(self, increment: LwdTopologyIncrement) -> None:
        """Elastic scale-out: build both halves of every new connection —
        the control plane (DEALER + handshake + bookkeeping), then the
        data plane (UCX links), which on success opens the connection for
        service. Idempotent per connection: serviceable connections replay
        silently; a connection whose data-plane build was refused retries
        only that half on the next detected increment."""
        plane = self._lwd_control_plane
        assert isinstance(plane, LwdEdgeControlPlane)
        scene = self.lwd_config.topology.deployment.scene
        for connection in increment.new_connections:
            # In lwd_cluster each edge engine serves only its own
            # instance's connections (other engines watch the same file
            # and apply their own). In edge_share the shared engine owns
            # EVERY logical edge — including ones the increment adds
            # beyond its own startup snapshot — so only lwd_cluster
            # filters, and by instance identity, never by the startup
            # connection set.
            if (
                scene == "lwd_cluster"
                and connection.connection_id.edge_id != self.lwd_config.instance_id
            ):
                lwd_logger.error(
                    "[LWD] topology increment %s skipped: owned by edge %d "
                    "(this engine serves edge %d)",
                    connection.connection_id,
                    connection.connection_id.edge_id,
                    self.lwd_config.instance_id,
                )
                continue
            key = (
                connection.connection_id.cloud_id,
                connection.connection_id.dp_idx,
            )
            if key in self._lwd_runtime_connections:
                if key not in self._lwd_serviceable_connections:
                    self._lwd_open_runtime_connection_for_service(connection)
                continue
            if connection.cloud.ctrl_port is None:
                lwd_logger.error(
                    "[LWD] topology increment %s dropped: the cloud DP has "
                    "no ctrl_port",
                    connection.connection_id,
                )
                continue
            self._lwd_register_probe_cloud(connection)
            self._lwd_runtime_connections[key] = connection
            self.scheduler.lwd_add_runtime_connection(connection.connection_id)
            plane.add_link(
                # THIS connection's edge DP addr as the source (libzmq
                # 'tcp://src:0;dst:port' connect syntax): host comm permits
                # per-DP addrs on one edge, each pairing through its own
                # egress under source-based policy routing.
                make_lwd_zmq_path(
                    "tcp",
                    connection.cloud.addr,
                    connection.cloud.ctrl_port,
                    source_addr=lwd_ctrl_dp_source(connection.edge.addr),
                ),
                connection.connection_id,
                len(
                    increment.new_topology.instance(
                        "cloud", connection.connection_id.cloud_id
                    ).dp
                ),
            )
            lwd_logger.error(
                "[LWD] topology increment applied (control plane): "
                "connection %s -> %s:%s",
                connection.connection_id,
                connection.cloud.addr,
                connection.cloud.ctrl_port,
            )
            self._lwd_open_runtime_connection_for_service(connection)

    def _lwd_register_probe_cloud(self, connection: LwdDPConnection) -> None:
        """Elastic scale-out: teach the probe manager the adopted cloud
        DP's coordination endpoint, so probe targeting — and the routing
        preference probes produce — spreads over every adopted cloud
        instead of staying pinned to the startup set. The endpoint is this
        DP's routable address and ``coord_port`` — the same host the
        control-plane DEALER dials."""
        if self.lwd_config.topology.on_demand_membership:
            # The gateway owns prefix probing for on-demand links.
            self._lwd_probe_manager.register_connection(connection.connection_id, "")
            return
        cloud_dp = connection.cloud
        if cloud_dp.coord_port is None:
            # An edge_share-scale cloud runs without a coordination block:
            # no probe targeting for it, by design.
            lwd_logger.error(
                "[LWD] probe target %s not registered: the cloud DP has no "
                "coordination endpoint",
                connection.connection_id,
            )
            return
        url = f"http://{cloud_dp.addr}:{cloud_dp.coord_port}"
        # First registration wins: a later replay of the same increment
        # confirms the rotation membership without rewriting the URL.
        self._lwd_probe_manager.register_connection(connection.connection_id, url)
        lwd_logger.error(
            "[LWD] probe target registered: connection=%s url=%s rotation=%s "
            "(probes — and the routing preference they produce — now "
            "spread over every adopted cloud)",
            connection.connection_id,
            url,
            self._lwd_probe_manager.rotation(),
        )

    def _lwd_open_runtime_connection_for_service(
        self, connection: LwdDPConnection
    ) -> None:
        """Build the connection's data-plane links; on success open it for
        service (admission gate + routing candidates). A refusal — budget,
        NPU assembly — keeps the connection control-plane only: the gate
        keeps rejecting it, and the next detected increment retries this
        half."""
        started = time.monotonic()
        lwd_logger.error(
            "[LWD] data-plane build start for %s (the engine thread waits "
            "for the build to return; requests are not served until it "
            "does)",
            connection.connection_id,
        )
        if not notify_data_plane_added(connection):
            lwd_logger.error(
                "[LWD] data-plane build refused for %s (%.1fs); the connection "
                "stays control-plane only (retried on the next topology "
                "change)",
                connection.connection_id,
                time.monotonic() - started,
            )
            return
        key = (
            connection.connection_id.cloud_id,
            connection.connection_id.dp_idx,
        )
        self._lwd_serviceable_connections.add(key)
        self.scheduler.lwd_add_runtime_route(connection.connection_id)
        lwd_logger.error(
            "[LWD] runtime connection %s open for service (data plane up, %.1fs)",
            connection.connection_id,
            time.monotonic() - started,
        )

    def _lwd_embed_queue_has_capacity(self) -> bool:
        if self.lwd_config.topology.is_host_comm:
            return True
        batch_queue = self.batch_queue
        assert batch_queue is not None
        remaining = self.batch_queue_size - len(batch_queue)
        return remaining > 1 or (
            remaining == 1 and not self.scheduler.unembed_notify_queue
        )

    def _lwd_configure_prefix_cache(self) -> None:
        if not self._lwd_cloud_params:
            return
        capabilities: set[tuple[int, int, bool, bool]] = set()
        # Snapshot: a straggler cloud's limits can land on the IO thread
        # while this engine-thread loop runs.
        for dp_idx, params in tuple(self._lwd_cloud_params.items()):
            if self._lwd_prefix_enabled != params.prefix_caching:
                raise RuntimeError(
                    f"[LWD] prefix caching mismatch on dp{dp_idx}: "
                    f"edge={self._lwd_prefix_enabled} "
                    f"cloud={params.prefix_caching}"
                )
            capabilities.add(
                (
                    params.hash_block_size,
                    params.prefix_alignment_tokens,
                    params.prefix_alignment_required,
                    params.prefix_use_eagle,
                )
            )
        control = getattr(self, "_lwd_prefix_control", None)
        if control is None:
            return
        if len(capabilities) != 1:
            raise RuntimeError(
                f"[LWD] inconsistent prefix capabilities across cloud DP ranks: "
                f"{sorted(capabilities)}"
            )
        params = next(iter(self._lwd_cloud_params.values()))
        control.configure(params)
        self.scheduler._lwd_prefix_hash_block_size = control.hash_block_size

    def shutdown(self) -> None:
        service = getattr(self, "_lwd_dynamic_service", None)
        if service is not None:
            service.stop()
        connector = getattr(self, "_lwd_dynamic_connector", None)
        if connector is not None:
            connector.close()
        recovery = getattr(self, "_lwd_down_recovery", None)
        if recovery is not None:
            recovery.close()
        heartbeat = getattr(self, "_lwd_heartbeat", None)
        if heartbeat is not None:
            heartbeat.close()
        control = getattr(self, "_lwd_prefix_control", None)
        if control is not None:
            control.shutdown()
        # Reached after a failed assembly too, before the manager exists.
        manager = getattr(self, "_lwd_probe_manager", None)
        if manager is not None:
            manager.close()
        mixed = getattr(self, "_lwd_mixed", None)
        if mixed is not None:
            mixed.close()
        super().shutdown()

    def _lwd_decode(self, payload: bytes) -> tuple[LwdMessage, LwdExtra]:
        return lwd_decode_cloud_to_edge(payload)

    def _lwd_connection_of(self, peer: LwdPeer) -> LwdConnectionId:
        # Runtime-added connections first (keyed read on the IO thread),
        # then the immutable planned set.
        runtime = self._lwd_runtime_connections.get((peer.instance_id, peer.dp_rank))
        if runtime is not None:
            return runtime.connection_id
        return next(
            connection
            for connection in self.lwd_config.initial_connections
            if (connection.connection_id.cloud_id, connection.connection_id.dp_idx)
            == (peer.instance_id, peer.dp_rank)
        ).connection_id

    def _lwd_handle_peer_registered(
        self, peer: LwdPeer, *, session_id: str, boot_id: str
    ) -> None:
        """Engine thread: bind the settled cloud's generation pair into the
        payload scrambler, recording the session for the heartbeat
        re-registration (which must replay the same value the connection's
        hello carried). The wakeup ordering guarantees this lands before
        any flight on the connection; a flight that still finds no pair is
        a wiring bug and fails loudly there."""
        connection = self._lwd_connection_of(peer)
        self._lwd_connection_sessions[connection] = session_id
        lwd_register_scramble_peer(connection, session_id=session_id, boot_id=boot_id)

    def _lwd_send_ping(self, connection: LwdConnectionId) -> None:
        peer = self._lwd_clouds.get(connection)
        plane = self._lwd_control_plane
        if peer is None or plane is None:
            return
        self._lwd_ping_seqno += 1
        plane.send_async(
            peer,
            lwd_encode_message(LwdPing(probe_id=self._lwd_ping_seqno)),
            liveness=True,
        )

    def _lwd_send_seqno_query(
        self, connection: LwdConnectionId, epoch: int, start: int, end: int
    ) -> None:
        peer = self._lwd_clouds.get(connection)
        plane = self._lwd_control_plane
        if peer is None or plane is None:
            raise RuntimeError(f"seqno query peer missing for {connection}")
        request = LwdSeqnoDiscardRequest(
            channel=LwdChannelType.DOWN.value,
            start_seqno=start,
            end_seqno=end,
            epoch=epoch,
        )
        if not plane.send_async(peer, lwd_encode_message(request)):
            raise RuntimeError(f"seqno query queue full for {connection}")

    def _lwd_schedule_seqno_discard(
        self,
        connection: LwdConnectionId,
        epoch: int,
        start: int,
        end: int,
        reason: str,
    ) -> None:
        lwd_logger.warning(
            "[LWD] DOWN metadata query failed conn=%s epoch=%d range=[%d,%d) "
            "reason=%s; keeping the gap pending for heartbeat-based recovery",
            connection,
            epoch,
            start,
            end,
            reason,
        )

    def _lwd_reset_connection(self, connection: LwdConnectionId, reason: str) -> None:
        lwd_logger.error("[LWD] reset %s: %s", connection, reason)
        self._lwd_forget_skipped_aborts(connection)
        notify_cloud_restarted(connection.cloud_id, connection.dp_idx, reason)
        epoch = self._lwd_connection_epochs.get(connection, 0)
        self._lwd_connection_epochs[connection] = epoch + 1
        self.input_queue.put_nowait(
            (EngineCoreRequestType.WAKEUP, (connection, "retire_connection", epoch))
        )

    def _lwd_handle_seqno_query(
        self, connection: LwdConnectionId, query: LwdSeqnoDiscardRequest
    ) -> None:
        if (
            query.epoch != self._lwd_connection_epochs.get(connection, 0)
            or query.channel != LwdChannelType.UP.value
            or query.start_seqno < 0
            or query.end_seqno <= query.start_seqno
            or query.end_seqno - query.start_seqno > LWD_MAX_CONTROL_GAP
        ):
            return
        items: list[LwdSeqnoDiscardItem] = []
        for seqno in range(query.start_seqno, query.end_seqno):
            entry = self._lwd_range_metadata.get(connection, {}).get(seqno)
            state = "metadata" if entry is not None else "not_found"
            notify = entry[1] if entry is not None else None
            items.append(
                LwdSeqnoDiscardItem(
                    seqno=seqno,
                    state=state,
                    range_items=list(notify.items) if notify is not None else [],
                )
            )
        response = LwdSeqnoDiscardResponse(
            channel=query.channel,
            start_seqno=query.start_seqno,
            end_seqno=query.end_seqno,
            epoch=query.epoch,
            items=items,
        )
        peer = self._lwd_clouds.get(connection)
        plane = self._lwd_control_plane
        if (
            peer is not None
            and plane is not None
            and not plane.send_async(peer, lwd_encode_message(response))
        ):
            lwd_logger.error(
                "[LWD] Range metadata response queue full conn=%s range=[%d,%d)",
                connection,
                query.start_seqno,
                query.end_seqno,
            )

    def _lwd_handle_seqno_response(
        self, connection: LwdConnectionId, response: LwdSeqnoDiscardResponse
    ) -> None:
        if response.channel != LwdChannelType.DOWN.value or not (
            self._lwd_down_recovery.valid_response(
                connection,
                response.epoch,
                response.start_seqno,
                response.end_seqno,
            )
        ):
            return
        self._lwd_discard_seqnos(
            connection,
            response.epoch,
            response.start_seqno,
            response.end_seqno,
            "metadata response",
            response.items,
        )

    def _lwd_discard_seqnos(
        self,
        connection: LwdConnectionId,
        epoch: int,
        start: int,
        end: int,
        reason: str,
        items: list[LwdSeqnoDiscardItem] | None = None,
    ) -> None:
        result = self._lwd_down_recovery.discard_range(connection, start, end, epoch)
        if not result.discarded and not result.ready:
            return
        metadata = {item.seqno: item for item in items or ()}
        owner_unknown = sum(
            seqno not in metadata or metadata[seqno].state != "metadata"
            for seqno in result.discarded
        )
        if owner_unknown:
            lwd_logger.error(
                "[LWD] DOWN metadata unavailable conn=%s epoch=%d range=[%d,%d) "
                "owner_unknown=%d; retiring the connection to prevent partial output",
                connection,
                epoch,
                start,
                end,
                owner_unknown,
            )
            if epoch == self._lwd_connection_epochs.get(connection, 0):
                try:
                    self._lwd_reset_connection(
                        connection, "DOWN metadata unavailable for discarded output"
                    )
                except Exception:
                    lwd_logger.exception(
                        "[LWD] failed to schedule unknown-owner reset conn=%s; "
                        "retiring its requests directly",
                        connection,
                    )
                    try:
                        self._lwd_retire_connection(connection, epoch)
                    except Exception:
                        lwd_logger.exception(
                            "[LWD] direct unknown-owner retirement failed conn=%s",
                            connection,
                        )
            return
        try:
            active: dict[str, Any] = {}
            for seqno in result.discarded:
                lwd_get_data_plane().skip_seqno(
                    LwdChannelType.DOWN, seqno, connection, op="recv"
                )
                self.model_executor.collective_rpc(
                    "lwd_skip_down_recv_seqno", args=(connection, seqno)
                )
                lwd_logger.info(
                    "[LWD] DOWN worker skip RPC completed conn=%s seqno=%d",
                    connection,
                    seqno,
                )
                item = metadata.get(seqno)
                if item is None or item.state != "metadata":
                    continue
                for index, request_id in enumerate(item.req_ids):
                    nonce = (
                        item.prefix_nonces[index]
                        if index < len(item.prefix_nonces)
                        else 0
                    )
                    request = self.scheduler.requests.get(request_id)
                    if (
                        request is not None
                        and getattr(request, "lwd_prefix_nonce", 0) == nonce
                    ):
                        active[request_id] = request
            if active:
                self._lwd_abort_with_outputs(list(active.values()))
            lwd_logger.error(
                "[LWD] DOWN interval discarded conn=%s epoch=%d range=[%d,%d) "
                "seqnos=%s reason=%s owner_unknown=%d aborted=%d",
                connection,
                epoch,
                start,
                end,
                result.discarded,
                reason,
                owner_unknown,
                len(active),
            )
            for notify in result.ready:
                self._lwd_queue_down_notify(connection, notify)
            self.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))
        except Exception:
            lwd_logger.exception(
                "[LWD] recovered interval cleanup failed conn=%s epoch=%d; "
                "retiring the connection",
                connection,
                epoch,
            )
            if epoch == self._lwd_connection_epochs.get(connection, 0):
                try:
                    self._lwd_reset_connection(
                        connection, "recovered interval cleanup failed"
                    )
                except Exception:
                    lwd_logger.exception(
                        "[LWD] failed to schedule recovery reset conn=%s", connection
                    )

    def _lwd_first_down_deadline(self, request_id: str, now: float) -> float:
        request = self.scheduler.requests.get(request_id)
        max_tokens = getattr(request, "max_tokens", 0) or 0
        return (
            now
            + LWD_REQUEST_EXECUTION_TIMEOUT_S
            + max_tokens * LWD_REQUEST_EXECUTION_PER_TOKEN_S
        )

    def _lwd_note_down_progress(self, request: Request) -> None:
        now = time.monotonic()
        previous = self._lwd_request_progress.get(request.request_id)
        self._lwd_request_progress[request.request_id] = _LwdEdgeRequestProgress(
            now,
            first_down_deadline=(
                previous.first_down_deadline
                if previous is not None
                else self._lwd_first_down_deadline(request.request_id, now)
            ),
            down_started=True,
        )

    def _lwd_queue_down_notify(
        self, connection: LwdConnectionId, notify: LwdC2eNotify
    ) -> None:
        now = time.monotonic()
        for index, request_id in enumerate(notify.req_ids):
            request = self.scheduler.requests.get(request_id)
            if request is None:
                continue
            if notify.prefix_nonces:
                if index >= len(notify.prefix_nonces):
                    continue
                nonce = notify.prefix_nonces[index]
                if getattr(request, "lwd_prefix_nonce", 0) != nonce:
                    continue
            self._lwd_request_progress[request_id] = _LwdEdgeRequestProgress(
                now,
                first_down_deadline=self._lwd_first_down_deadline(request_id, now),
                down_started=True,
            )
        self.scheduler.unembed_notify_queue.append((connection, notify))

    def _lwd_abort_with_outputs(self, requests: list[Any]) -> None:
        self.abort_requests([request.request_id for request in requests])
        by_client: dict[int, list[str]] = {}
        for request in requests:
            by_client.setdefault(request.client_index, []).append(request.request_id)
        for client_index, request_ids in by_client.items():
            self._send_abort_outputs_to_client(request_ids, client_index)

    def _lwd_retire_connection(self, connection: LwdConnectionId, epoch: int) -> None:
        self._lwd_forget_skipped_aborts(connection)
        request_ids = [
            request_id
            for request_id, request in tuple(self.scheduler.requests.items())
            if self.scheduler._lwd_dp_of_settling(request_id) == connection
            and getattr(request, "lwd_link_epoch", 0) == epoch
        ]
        if request_ids:
            self._lwd_abort_with_outputs(
                [self.scheduler.requests[rid] for rid in request_ids]
            )
        self.scheduler.unembed_notify_queue = deque(
            (owner, notify)
            for owner, notify in self.scheduler.unembed_notify_queue
            if owner != connection
        )
        # Never answer a new epoch's Range query from the retired epoch's
        # metadata rows.
        self._lwd_range_metadata.pop(connection, None)
        self._lwd_down_recovery.reset(connection)

    def _lwd_dispatch_message(
        self, peer: LwdPeer, msg: LwdMessage, extra: LwdExtra
    ) -> bool:
        """Cloud limits -> record and wake the startup wait; heartbeats ->
        liveness accounts; c2e -> scheduler notify queue + WAKEUP; anything
        else is unknown. Every accepted frame also refreshes the cloud DP's
        activity evidence in the heartbeat monitor, so a cloud that is
        answering requests is never judged dead because its heartbeat was
        delayed."""
        if (peer.instance_id, peer.dp_rank) in self._lwd_draining_connections:
            return True
        if isinstance(msg, LwdCloudHeartbeat):
            connection = self._lwd_connection_of(peer)
            self._lwd_heartbeat.note_activity(connection, heartbeat_boot_id=msg.boot_id)
            # Every beat re-registers the generation pair: after a cloud
            # restart the new accept settles no new peer (the cloud is
            # already in the plane's registered set), so this is the path
            # that rotates the pair. Same session as at handshake (the
            # one its hello carried) -> silent.
            lwd_register_scramble_peer(
                connection,
                session_id=self._lwd_connection_sessions.get(
                    connection, self._lwd_session_id
                ),
                boot_id=msg.boot_id,
            )
            return True
        if isinstance(msg, LwdCloudParamsNotify):
            connection = self._lwd_connection_of(peer)
            if self._lwd_mixed is not None and not msg.structured_output_lock_update:
                self._lwd_mixed.clear_connection(connection)
            self._lwd_cloud_params[connection] = msg
            # Elastic partial start: a cloud that started after the edge
            # adopts here — the periodic HELLO kept its handshake alive
            # and these limits are the cloud's first runtime traffic.
            self._lwd_adopt_cloud(connection, peer, msg)
            self.scheduler.lwd_update_cloud_params(connection, msg)
            self._lwd_cloud_params_received.set()
            self._lwd_heartbeat.note_activity(connection)
            if self.lwd_config.topology.dynamic_membership:
                self.input_queue.put_nowait(
                    (
                        EngineCoreRequestType.WAKEUP,
                        LwdEdgeParamsReady.from_connection_id(connection),
                    )
                )
            elif self.lwd_config.topology.is_static_edge_share_plan:
                assert isinstance(connection.edge_id, int)
                assert isinstance(connection.cloud_id, int)
                self.input_queue.put_nowait(
                    (
                        EngineCoreRequestType.WAKEUP,
                        LwdEdgeParamsReady(
                            LwdConnectionKey(
                                lwd_static_edge_name(connection.edge_id),
                                lwd_static_cloud_name(connection.cloud_id),
                                connection.dp_idx,
                            )
                        ),
                    )
                )
            return True
        if isinstance(msg, LwdGrammarStatusNotify):
            connection = self._lwd_connection_of(peer)
            self._lwd_heartbeat.note_activity(connection)
            self.input_queue.put_nowait(
                (EngineCoreRequestType.WAKEUP, (connection, msg))
            )
            return True
        if isinstance(msg, (LwdPrefixReadyNotify, LwdRefillNotify)):
            self._lwd_heartbeat.note_activity(self._lwd_connection_of(peer))
            self.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, msg))
            return True
        if isinstance(msg, LwdPong):
            self._lwd_heartbeat.note_activity(self._lwd_connection_of(peer))
            return True
        if isinstance(msg, (LwdSeqnoDiscardRequest, LwdSeqnoDiscardResponse)):
            connection_id = self._lwd_connection_of(peer)
            self._lwd_heartbeat.note_activity(connection_id)
            self.input_queue.put_nowait(
                (EngineCoreRequestType.WAKEUP, (connection_id, msg))
            )
            return True
        if isinstance(msg, LwdC2eNotify):
            connection_id = self._lwd_connection_of(peer)
            # Any valid cloud frame is liveness evidence: a heartbeat queued
            # behind traffic (or a long cloud step) must not make a cloud
            # that is still answering requests look dead.
            self._lwd_heartbeat.note_activity(connection_id)
            lwd_observability.count(connection_id, "DOWN", "C2E_RECEIVED")
            # One per decode step per engine on the control-plane IO thread,
            # which shares the GIL with the only scheduling thread: debug,
            # not info.
            lwd_logger.debug(
                "[edge] c2e received from %s reqs=%d hidden_numel=%d",
                connection_id,
                len(msg.req_ids),
                msg.hidden_num_elements,
            )
            if msg.down_seqno >= 0:
                ready = self._lwd_down_recovery.accept(
                    connection_id, msg.down_seqno, msg
                )
            else:
                ready = [msg]
            for notify in ready:
                self._lwd_queue_down_notify(connection_id, notify)
            self.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))
            return True
        return False

    def _lwd_adopt_cloud(
        self, connection: LwdConnectionId, peer: LwdPeer, params: LwdCloudParamsNotify
    ) -> None:
        """Register one accepted cloud with the runtime engine state:
        validated scheduling limits, prefix hash sizes, the sendable peer,
        and a liveness account seed.

        Init adopts the accepted subset this way; a cloud that starts
        later is adopted on the control-plane IO thread when its
        scheduling limits arrive — its handshake keeps being retried by
        the periodic HELLO (elastic partial start). Idempotent: a
        re-arrival just refreshes the state."""
        self._lwd_forget_skipped_aborts(connection)
        self._lwd_check_cloud_params(connection, params)
        self._lwd_clouds[connection] = peer
        self._lwd_heartbeat.note_adopted(connection)
        if params.prefix_hash_block_size > 0:
            self._lwd_probe_manager._hash_sizes[
                (connection.cloud_id, connection.dp_idx)
            ] = params.prefix_hash_block_size

    def _lwd_check_cloud_params(
        self, dp_idx: LwdConnectionId, params: LwdCloudParamsNotify
    ) -> None:
        """(max_num_batched_tokens, max_num_seqs) must match every cloud DP
        rank: a mismatch makes the cloud hold prefills behind decodes forever
        without any error."""
        sched = self.vllm_config.scheduler_config
        local = (sched.max_num_batched_tokens, sched.max_num_seqs)
        remote = (params.max_num_batched_tokens, params.max_num_seqs)
        if local != remote:
            raise RuntimeError(
                f"[LWD] edge/cloud scheduling config mismatch on {dp_idx}: "
                f"(max_num_batched_tokens, max_num_seqs) edge={local} != "
                f"cloud={remote}; a mismatch makes the cloud hold prefills "
                "behind decodes forever, so start both sides with the same values"
            )
        lwd_logger.info("[cloud-params] %s limits verified: %s", dp_idx, local)

    def _lwd_send_to_cloud(
        self,
        dp_idx: LwdConnectionId,
        message: LwdEdgeToCloudMessage,
        *,
        extra: LwdExtra | None = None,
    ) -> bool:
        """Queue one control message without waiting on a stalled cloud.

        A failed RequestNotify is returned to the admission path, which
        revokes that request before any AbortNotify could be routed. A failed
        RangeNotify raises the existing per-batch containment exception so no
        EMBED is registered or sent for an unannounced range. Abort and other
        control failures are isolated to their message and never reset a link
        or terminate the shared engine.
        """
        cloud = self._lwd_clouds.get(dp_idx)
        if cloud is None:
            lwd_logger.error(
                "[edge] %s to cloud %s failed: connection not adopted yet",
                type(message).__name__,
                dp_idx,
            )
            return self._lwd_control_send_failed(dp_idx, message)
        try:
            sent = self._lwd_send(cloud, message, extra=extra)
        except LwdPeerNotRegisteredError:
            lwd_logger.error(
                "[edge] %s to cloud %s %s failed: peer unreachable",
                type(message).__name__,
                dp_idx,
                cloud,
            )
            return self._lwd_control_send_failed(dp_idx, message)
        except Exception:
            # A control transport error is not a verdict on every request or
            # peer served by this engine. Liveness/reset decisions remain with
            # the heartbeat and data-plane recovery paths.
            lwd_logger.exception(
                "[edge] %s to cloud %s %s failed",
                type(message).__name__,
                dp_idx,
                cloud,
            )
            return self._lwd_control_send_failed(dp_idx, message)
        if not sent:
            lwd_logger.error(
                "[edge] %s to cloud %s %s failed: outbound queue full",
                type(message).__name__,
                dp_idx,
                cloud,
            )
            return self._lwd_control_send_failed(dp_idx, message)
        if isinstance(message, LwdRangeNotify):
            now = time.monotonic()
            ledger = self._lwd_range_metadata.setdefault(dp_idx, {})
            ledger[message.seqno] = (now, message)
            for item in message.items:
                previous = self._lwd_request_progress.get(item.request_id)
                self._lwd_request_progress[item.request_id] = _LwdEdgeRequestProgress(
                    now,
                    first_down_deadline=(
                        previous.first_down_deadline
                        if previous is not None
                        else self._lwd_first_down_deadline(item.request_id, now)
                    ),
                    down_started=previous is not None and previous.down_started,
                )
            for seqno, (recorded, _) in tuple(ledger.items()):
                if now - recorded > 300.0:
                    ledger.pop(seqno, None)
            if len(ledger) > 4096:
                oldest = next(iter(ledger))
                ledger.pop(oldest, None)
                lwd_logger.error(
                    "[LWD] Range metadata capacity exceeded conn=%s; "
                    "evicted seqno=%d for interval recovery fallback",
                    dp_idx,
                    oldest,
                )
            lwd_observability.count(dp_idx, "UP", "RANGE_SENT")
        return True

    def _lwd_control_send_failed(
        self, dp_idx: LwdConnectionId, message: LwdEdgeToCloudMessage
    ) -> bool:
        if isinstance(message, LwdRangeNotify):
            # The scheduler has already advanced the requests' token offsets.
            # Unwind through step_with_batch_queue before it registers an
            # EMBED batch for a range the cloud never received.
            raise LwdTransferFailedError(
                dp_idx,
                [message.seqno],
                [item.request_id for item in message.items],
            )
        return False

    def _lwd_try_send(
        self,
        connection: LwdConnectionId,
        message: LwdEdgeToCloudMessage,
        extra: LwdExtra | None = None,
    ) -> bool:
        cloud = self._lwd_clouds.get(connection)
        if cloud is None:
            return False
        try:
            return self._lwd_send(cloud, message, extra=extra)
        except LwdPeerNotRegisteredError:
            return False

    # ------------------------------------------------------------------ #
    # Engine interface overrides                                         #
    # ------------------------------------------------------------------ #
    def preprocess_add_request(self, request: EngineCoreRequest) -> tuple[Request, int]:
        # Reject unsupported parameters on the request-scoped input path,
        # before the engine loop can probe a cloud or enqueue the request.
        params = request.sampling_params
        if params is not None:
            unsupported = [
                name
                for name in ("logit_bias", "allowed_token_ids", "logprobs")
                if getattr(params, name) is not None
            ]
            if unsupported:
                raise LwdUnsupportedRequestError(
                    "[LWD] prefill-only mode does not support sampling "
                    f"param(s) {', '.join(unsupported)}"
                )
        if (
            params is not None
            and params.structured_outputs is not None
            and self.lwd_config.topology.feature_ctrl.mixed_structured_output
        ):
            if self.mm_receiver_cache is not None and request.mm_features:
                request.mm_features = self.mm_receiver_cache.get_and_update_features(
                    request.mm_features
                )
            req = Request.from_engine_core_request(request, self.request_block_hasher)
            structured = req.structured_output_request
            assert structured is not None
            structured.wait_for_remote_grammar(
                self.lwd_config.topology.feature_ctrl.mixed_grammar_wait_timeout_s
            )
            return req, request.current_wave
        return super().preprocess_add_request(request)

    def _handle_request_validation_error(
        self, request: EngineCoreRequest, error: VLLMValidationError
    ) -> None:
        if not isinstance(error, LwdUnsupportedRequestError):
            return super()._handle_request_validation_error(request, error)
        lwd_logger.error(
            "[Lwd][edge] request rejected req=%s: %s", request.request_id, error
        )
        self._send_request_validation_error(request, error)

    def add_request(self, request: Request, _request_wave: int = 0) -> None:
        lwd_logger.info(
            "[edge] request received req=%s tokens=%d (admit + announce)",
            request.request_id,
            request.num_prompt_tokens,
        )
        if self.scheduler.lwd_edge_request_active(request.request_id):
            raise AssertionError(f"duplicate active request id: {request.request_id}")
        # Availability gate, at the ADMISSION ENTRY (old-branch invariant):
        # the gate is the first thing a request meets, before the
        # probe/prefix machinery — a probe sent to a dead cloud would hang
        # for its full timeout instead of rejecting. The
        # shutdown-rejection paradigm finishes the request DIRECTLY:
        # nothing enqueues after this returns, so the abort-channel path
        # used post-probe would never find it.
        gate_reason = self._lwd_gate_reason(request)
        if gate_reason is not None:
            lwd_logger.error(
                "[edge-route] rejected req=%s reason=%s",
                request.request_id,
                gate_reason,
            )
            self._lwd_send_rejection(
                request.request_id, request.client_index, gate_reason
            )
            return
        budget_reason = self._lwd_mm_budget_reason(request)
        if budget_reason is not None:
            lwd_logger.error(
                "[edge-route] rejected req=%s reason=%s",
                request.request_id,
                budget_reason,
            )
            self._lwd_send_rejection(
                request.request_id,
                request.client_index,
                budget_reason,
                code="mm_budget_exceeded",
            )
            return
        if request.abort_immediately:
            self._lwd_add_request_after_probe(request)
            return
        control = getattr(self, "_lwd_prefix_control", None)
        if control is not None:
            control.add_request(request)
            return
        submission = self._lwd_probe_manager.submit(request)
        if submission is LwdProbeSubmission.SUBMITTED:
            return
        if submission is LwdProbeSubmission.FAILED:
            self._lwd_abort_internally(request)
            return
        self._lwd_add_request_after_probe(request)

    def _lwd_send_rejection(
        self,
        request_id: str,
        client_index: int,
        reason: str,
        code: str = "cloud_unavailable",
    ) -> None:
        self._send_finish_outputs_to_client(
            [request_id],
            client_index,
            FinishReason.ERROR,
            RequestError(code=code, message=reason, retryable=True),
        )

    def _lwd_reject_after_enqueue(
        self,
        request: Request,
        reason: str,
        code: str = "cloud_unavailable",
    ) -> None:
        """Reject on the next step, after the caller's single native enqueue.

        The saved reason lets abort_requests finish it with an error instead
        of a cancellation after the native cleanup has run.
        """
        request.abort_immediately = True
        self._lwd_rejection_reasons[request.request_id] = (
            request.client_index,
            reason,
            code,
        )
        lwd_logger.error(
            "[edge-route] rejected req=%s reason=%s", request.request_id, reason
        )
        self.aborts_queue.put_nowait([request.request_id])

    def _lwd_fail_prefix_waiter(self, status: LwdGrammarStatusNotify) -> None:
        """A grammar failure for a request the scheduler has never seen.

        A cloud-rejected request never reaches the cloud's native ADD, so its
        prefix READY never fires and the request stays parked in prefix
        negotiation: handle_status drops the failure (the request is not in
        the scheduler) and the 60s READY timeout would turn the real error
        into a bare abort. Route it through the abort channel's rejection
        path instead: prepare_abort enqueues the waiter, abort_requests
        finishes it with the saved reason as a request error.
        """
        if status.request_id in self.scheduler.requests:
            # Known: handle_status already applied the failure (or the
            # request is cancelling); a stale echo must not re-reject it.
            return
        control = getattr(self, "_lwd_prefix_control", None)
        if control is None:
            return
        pending = control.pending.get(status.request_id)
        if pending is None:
            lwd_logger.warning(
                "[LWD][edge] grammar failure for unknown request req=%s code=%s: %s",
                status.request_id,
                status.error_code,
                status.error,
            )
            return
        request = pending[0]
        if status.prefix_nonce != getattr(request, "lwd_prefix_nonce", 0):
            return
        reason = status.error or status.error_code or "cloud grammar failure"
        self._lwd_reject_after_enqueue(request, reason)

    def _lwd_admit_and_notify(
        self,
        request: Request,
        preferred: LwdConnectionId | None = None,
    ) -> bool:
        gate_reason = self._lwd_gate_reason(request)
        if gate_reason is not None:
            # The probe can complete after its cloud went silent. Recheck the
            # gate here; the primary check remains at the add_request entry.
            self._lwd_reject_after_enqueue(request, gate_reason)
            return
        budget_reason = self._lwd_mm_budget_reason(request)
        if budget_reason is not None:
            # The live set can grow while the probe is in flight.
            self._lwd_reject_after_enqueue(
                request, budget_reason, code="mm_budget_exceeded"
            )
            return
        mixed = self._lwd_mixed
        structured = getattr(request, "structured_output_request", None)
        use_mixed = bool(
            mixed is not None
            and structured is not None
            and structured.uses_remote_grammar
        )

        mixed_rejections: list[str] = []

        def compatible(connection: LwdConnectionId) -> bool:
            assert mixed is not None
            try:
                mixed.validate_cloud(connection)
            except LwdMixedGrammarError as exc:
                mixed_rejections.append(f"{connection}: {exc}")
                return False
            return True

        try:
            if (
                use_mixed
                and mixed is not None
                and preferred is not None
                and isinstance(self._lwd_probe_manager, LwdGatewayActivationManager)
            ):
                mixed.validate_cloud(preferred)
            dp_idx = self.scheduler.lwd_admit_request(
                request, preferred, candidate_filter=compatible if use_mixed else None
            )
            mixed_rejections.clear()
            # The one line that answers "which cloud did this request go to":
            # routed-connection vs preferred-connection contrast exposes a
            # dropped probe preference (None = round-robin/scoring decided).
            lwd_logger.info(
                "[edge] request routed req=%s -> %s (probe preferred=%s)",
                request.request_id,
                dp_idx,
                preferred,
            )
            if dp_idx not in self._lwd_clouds:
                # Cancel admission instead of notifying an unaddressable cloud.
                self.scheduler.lwd_edge_cancel_admission(request.request_id)
                self._lwd_reject_after_enqueue(
                    request, f"cloud unavailable ({dp_idx} not adopted yet)"
                )
                return
            planned = None
            if use_mixed:
                assert mixed is not None
                planned = mixed.prepare(request, dp_idx)
            if planned is None:
                notified = self._lwd_notify_request(dp_idx, request)
            else:
                notified = self._lwd_notify_request(
                    dp_idx, request, mixed_payload=planned.payload
                )
            if not notified:
                # The cloud never admitted this request. Remove its route
                # before local abort handling so no erroneous AbortNotify is
                # sent; the caller then performs the native terminal cleanup.
                self._lwd_probe_manager.abort(request.request_id)
                self.scheduler.lwd_edge_cancel_admission(request.request_id)
                return False
            self._lwd_probe_manager.mark_admitted(
                request.request_id, getattr(request, "lwd_prefix_nonce", 0)
            )
            return True
        except Exception as exc:
            self._lwd_probe_manager.abort(request.request_id)
            self.scheduler.lwd_edge_cancel_admission(request.request_id)
            if use_mixed and isinstance(exc, (LwdMixedGrammarError, RuntimeError)):
                assert mixed is not None
                mixed.cancel(request.request_id)
                reason = str(exc)
                if mixed_rejections:
                    reason = f"{reason}; {'; '.join(mixed_rejections)}"
                self._lwd_reject_after_enqueue(request, reason)
                return
            raise

    def _lwd_enqueue_request(self, request: Request) -> None:
        super().add_request(request)

    def _lwd_on_control_io_tick(self) -> None:
        """Control-plane IO thread, ~100ms: queue ONE sweep tick when the
        monitor says a silence verdict is due and none is queued. The
        step head only sweeps while the engine works, so without this
        driver an idle edge would never judge a killed cloud — the
        live-staleness gate still protects the first request, but the
        verdict, its logs and the teardown would wait for traffic.
        The tick itself is silent: the monitor logs only on a silence or
        recovery transition, and stops requesting ticks once the transition
        is recorded."""
        if self._lwd_sweep_tick_queued or not self._lwd_heartbeat.pending_silence():
            return
        self._lwd_sweep_tick_queued = True
        self.input_queue.put_nowait(
            (EngineCoreRequestType.WAKEUP, _LWD_HEARTBEAT_SWEEP_TICK)
        )

    def _handle_client_request(
        self, request_type: EngineCoreRequestType, request: Any
    ) -> None:
        if request_type == EngineCoreRequestType.WAKEUP and isinstance(
            request, LwdStaticEdgeSharePlanReloadTick
        ):
            service = self._lwd_dynamic_service
            handle_reload = getattr(service, "handle_plan_reload", None)
            if handle_reload is not None:
                handle_reload()
            return
        if request_type == EngineCoreRequestType.WAKEUP and isinstance(
            request, (LwdEdgeCommand, LwdEdgeParamsReady)
        ):
            self._lwd_handle_dynamic_event(request)
            return
        if (
            request_type == EngineCoreRequestType.WAKEUP
            and isinstance(request, tuple)
            and len(request) == 2
            and isinstance(request[0], LwdConnectionId)
            and isinstance(request[1], LwdGrammarStatusNotify)
        ):
            mixed = getattr(self, "_lwd_mixed", None)
            if mixed is not None:
                connection, status = request
                handled = mixed.handle_status(
                    connection, status, self.scheduler.requests
                )
                if handled and (status.error_code or status.error):
                    self._lwd_rejection_reasons[status.request_id] = (
                        self.scheduler.requests[status.request_id].client_index,
                        status.error or status.error_code,
                    )
                    self.abort_requests([status.request_id])
                elif not handled and (status.error_code or status.error):
                    self._lwd_fail_prefix_waiter(status)
            return
        control = getattr(self, "_lwd_prefix_control", None)
        if control is not None and control.handle_client_request(request_type, request):
            return
        if (
            request_type == EngineCoreRequestType.WAKEUP
            and request == "heartbeat_verdict"
        ):
            self._lwd_apply_heartbeat_verdict()
            return
        if request_type == EngineCoreRequestType.WAKEUP and isinstance(request, tuple):
            if len(request) == 6 and request[1] == "discard_seqnos":
                self._lwd_discard_seqnos(
                    request[0], request[2], request[3], request[4], request[5]
                )
                return
            if len(request) == 3 and request[1] == "retire_connection":
                self._lwd_retire_connection(request[0], request[2])
                return
            if len(request) == 2 and isinstance(request[1], LwdSeqnoDiscardResponse):
                self._lwd_handle_seqno_response(request[0], request[1])
                return
            if len(request) == 2 and isinstance(request[1], LwdSeqnoDiscardRequest):
                self._lwd_handle_seqno_query(request[0], request[1])
                return
        if request_type == EngineCoreRequestType.WAKEUP and isinstance(
            request, _LwdHeartbeatSweepTick
        ):
            # Engine thread: run the sweep the idle engine would otherwise
            # wait a step for. The flag clears BEFORE the sweep — a
            # rate-limited sweep leaves the verdict pending and the IO
            # thread re-queues on its next tick.
            self._lwd_sweep_tick_queued = False
            self._lwd_heartbeat.sweep()
            return
        if request_type == EngineCoreRequestType.WAKEUP and isinstance(
            request, LwdRefillNotify
        ):
            self._lwd_handle_refill(request)
            return
        super()._handle_client_request(request_type, request)

    def _lwd_handle_dynamic_event(
        self, event: LwdEdgeCommand | LwdEdgeParamsReady
    ) -> None:
        connector = self._lwd_dynamic_connector
        if connector is None:
            raise RuntimeError("[LWD] dynamic discovery is not initialized")
        try:
            if isinstance(event, LwdEdgeCommand):
                connector.handle(event)
            else:
                connector.note_cloud_params(event.connection_id)
        except Exception:
            lwd_logger.exception(
                "[LWD] dynamic connection command failed; route stays closed"
            )

    def _lwd_handle_refill(self, notify: LwdRefillNotify) -> None:
        request = self.scheduler.requests.get(notify.request_id)
        if (
            request is not None
            and getattr(request, "lwd_speculative_prefix", False)
            and not getattr(request, "lwd_first_range_announced", False)
        ):
            # The cloud stager seeds its stage floor from the request's first
            # chunk; a refill chunk first would pose as the embed start and
            # its completion would never be reported. Wait for the first range.
            self.scheduler.lwd_edge_defer_refill(notify)
            return
        outputs = self.scheduler.lwd_edge_build_refill(notify)
        if outputs is None:
            lwd_logger.error("[edge-refill] req=%s cannot be served", notify.request_id)
            self._lwd_abort_refill(notify.request_id)
            return
        self.scheduler.lwd_edge_queue_refill(outputs)

    def _lwd_abort_refill(self, request_id: str) -> None:
        request = self.scheduler.requests.get(request_id)
        if request is None:
            lwd_logger.warning("[edge-refill] stale abort req=%s ignored", request_id)
            return
        self._lwd_abort_internally(request)

    def _lwd_abort_internally(self, request: Request, reason: str = "") -> None:
        # error level: this abort carries NO message to the client (the
        # frontend renders it as a bare "internal error"); without this
        # line the killing subsystem is unidentifiable from the logs.
        lwd_logger.error(
            "[edge] request aborted internally req=%s client=%d reason=%s",
            request.request_id,
            request.client_index,
            reason or "<no reason supplied>",
        )
        self.abort_requests([request.request_id])
        self._send_abort_outputs_to_client([request.request_id], request.client_index)

    def _lwd_add_request_after_probe(
        self,
        request: Request,
        completion: LwdProbeCompletion | None = None,
    ) -> None:
        preferred = self._lwd_preferred_connection(completion)
        control = getattr(self, "_lwd_prefix_control", None)
        speculative = control is not None and control.speculative(completion, request)
        if completion is not None:
            request.lwd_prefix_nonce = completion.probe_nonce
        if completion is not None and completion.chain is not None:
            self._lwd_probe_chains[request.request_id] = completion.chain
        if completion is not None and completion.result is not None:
            coordination = self.lwd_config.coordination
            placement_only = (
                (coordination is not None and coordination.placement_only)
                or not self._lwd_prefix_enabled
                or request.skip_reading_prefix_cache
            )
            hit = 0 if placement_only else completion.result.hit_tokens
            hit = min(max(hit, 0), max(request.num_prompt_tokens - 1, 0))
            alignment = completion.result.alignment_tokens
            if alignment > 0:
                hit -= hit % alignment
            if speculative and hit <= 0:
                # A probe miss carries no start row: embedding the whole prompt
                # from row 0 while the cloud schedules from its authoritative
                # hit breaks the host stage. Wait for READY, which starts both
                # sides at that hit.
                lwd_logger.info(
                    "[prefix] probe miss req=%s: waiting for READY at the cloud's hit",
                    request.request_id,
                )
                speculative = False
            if speculative:
                # The cloud re-feeds bounded-replay rows before a hit; embed
                # from there so both sides land on the same first row. The
                # notify still carries the hit itself: the cloud's native
                # scheduler rewinds its reservation by the same window. (A
                # cloud KV load that already carries the window skips its own
                # rewind; the edge cannot see that here and those R rows go
                # unconsumed.)
                request.lwd_speculative_hit = hit
                # The request runs before READY, so the probe hit is the only
                # figure available for its first output; READY overwrites it
                # when it lands first.
                self.scheduler.lwd_edge_record_prefix_hit(request, hit)
                hit -= min(hit, control.replay_tokens)
                request.lwd_speculative_prefix = True
                request.lwd_speculative_start = hit
            request.num_computed_tokens = hit
        announced = self._lwd_admit_and_notify(request, preferred)
        if not announced:
            # RequestNotify failed before cloud admission. Make the request
            # visible to the native scheduler exactly once (prefix waiters are
            # enqueued by prepare_abort), then finish it locally. The route was
            # already revoked, so abort_requests cannot send AbortNotify.
            if (
                speculative
                or control is None
                or request.request_id not in control.pending
            ):
                self._lwd_enqueue_request(request)
            self._lwd_abort_internally(request)
            return
        if speculative or control is None or request.request_id not in control.pending:
            self._lwd_enqueue_request(request)

    def _lwd_preferred_connection(
        self, completion: LwdProbeCompletion | None
    ) -> LwdConnectionId | None:
        if completion is None or not completion.activated:
            return None
        preferred = completion.connection_id
        if preferred is None or preferred in self._lwd_clouds:
            return preferred
        if self.lwd_config.topology.on_demand_membership:
            raise RuntimeError(
                f"[LWD] selected {preferred} not adopted; "
                "on-demand routing cannot fall back"
            )
        sibling = next(
            (
                connection_id
                for connection_id in sorted(self._lwd_clouds)
                if connection_id.cloud_id == preferred.cloud_id
            ),
            None,
        )
        if sibling is not None:
            return sibling
        # The probe SUCCEEDED against this connection but the engine has
        # no adopted connection for it: the routing preference the probe
        # produced is dropped and the request falls back to
        # score/round-robin. On a scaled-out deployment this means the
        # control-plane join (handshake -> params -> adopt) of the new
        # cloud never completed on this edge.
        lwd_logger.error(
            "[edge] probe preferred %s but it is not adopted "
            "(adopted=%s); routing falls back to round-robin",
            preferred,
            sorted(self._lwd_clouds),
        )
        return None

    def _lwd_drain_probe_completions(self) -> None:
        for completion in self._lwd_probe_manager.drain():
            if not completion.activated:
                if not completion.candidates:
                    lwd_logger.warning(
                        "[edge-probe] all candidates failed req=%s targets=%s; "
                        "using full prefill",
                        completion.request.request_id,
                        completion.failed_targets,
                    )
                hits = {
                    candidate.connection_id: candidate.normalized_hit_tokens(
                        completion.request.num_prompt_tokens
                    )
                    for candidate in completion.candidates
                }
                target, tied = self.scheduler.lwd_plan_probe_activation(
                    completion.request, hits
                )
                candidate = next(
                    (
                        item
                        for item in completion.candidates
                        if item.connection_id == target
                    ),
                    None,
                )
                manager = self._lwd_probe_manager
                if not isinstance(manager, LwdEdgeProbeManager):
                    continue
                if not manager.activate(completion, target, candidate):
                    lwd_logger.warning(
                        "[edge-probe] stale activation req=%s ignored",
                        completion.request.request_id,
                    )
                elif tied:
                    # The next completion in this batch may precede either
                    # activation reply. Advance on submission, never on reply.
                    self.scheduler.lwd_record_probe_tie(target)
                continue
            if completion.activation_error is not None:
                lwd_logger.error(
                    "[edge-probe] activate failed req=%s target=%s: %s",
                    completion.request.request_id,
                    completion.connection_id,
                    completion.activation_error,
                )
                self._lwd_reject_after_enqueue(
                    completion.request, str(completion.activation_error)
                )
                continue
            self._lwd_add_request_after_probe(completion.request, completion)

    def _lwd_poll_dynamic_connections(self) -> None:
        connector = self._lwd_dynamic_connector
        if connector is None:
            return
        try:
            connector.poll()
        except Exception:
            lwd_logger.exception("[LWD] dynamic connection polling failed; will retry")

    def has_work(self) -> bool:
        connector = self._lwd_dynamic_connector
        if connector is not None and connector.has_work:
            return True
        return super().has_work()

    def _lwd_check_request_progress(self) -> None:
        now = time.monotonic()
        if now - self._lwd_last_progress_sweep < 1.0:
            return
        self._lwd_last_progress_sweep = now
        for request_id, progress in tuple(self._lwd_request_progress.items()):
            request = self.scheduler.requests.get(request_id)
            if request is None:
                self._lwd_request_progress.pop(request_id, None)
                continue
            idle_s = now - progress.updated_at
            if progress.down_started:
                expired = idle_s > self._lwd_down_stream_idle_timeout_s
            else:
                # Match the cloud's absolute execution deadline. The edge arms
                # it at the later Range send, so the cloud gets the first chance
                # to retire the request and return its terminal C2E.
                expired = now > progress.first_down_deadline
            if not expired:
                continue
            connection = self.scheduler._lwd_dp_of_settling(request_id)
            phase = "down_stream" if progress.down_started else "first_down"
            lwd_logger.error(
                "[LWD] request progress timeout req=%s conn=%s phase=%s "
                "idle=%.1fs; aborting only this request",
                request_id,
                connection,
                phase,
                idle_s,
            )
            self._lwd_request_progress.pop(request_id, None)
            self._lwd_abort_with_outputs([request])

    def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
        self._lwd_poll_dynamic_connections()
        self._lwd_apply_heartbeat_verdict()
        self._lwd_check_request_progress()
        self._lwd_drain_probe_completions()
        if self._lwd_mixed is not None:
            self._lwd_mixed.pump()
        return super().step()

    def step_with_batch_queue(
        self,
    ) -> tuple[dict[int, EngineCoreOutputs] | None, bool]:
        self._lwd_poll_dynamic_connections()
        self._lwd_apply_heartbeat_verdict()
        self._lwd_check_request_progress()
        self._lwd_drain_probe_completions()
        self._lwd_heartbeat.sweep()
        if self._lwd_mixed is not None:
            self._lwd_mixed.pump()
        try:
            return super().step_with_batch_queue()
        except LwdTransferFailedError as failure:
            return self._lwd_contain_transfer_failure(failure)

    def _lwd_contain_transfer_failure(
        self, failure: LwdTransferFailedError
    ) -> tuple[dict[int, EngineCoreOutputs] | None, bool]:
        """Containment: a mid-batch data-plane failure aborts its requests
        (each cloud notified through the normal abort path, bookkeeping
        settled) and the engine keeps stepping instead of dying with the
        frontend. See docs/design/lwd_peer_restart_recovery.md."""
        request_ids = failure.req_ids
        if request_ids is None:
            request_ids = self.scheduler.lwd_edge_up_batch_request_ids(
                failure.connection, failure.seqnos
            )
        # The host path chains THREE levels: LwdTransferFailedError -> the
        # future wrapper ("lwd-comm op failed on ...") -> the transport-level
        # reason ("IO is stopped", "not available (reconnecting)",
        # "link replaced: old sends dropped", ...). A single repr stops at
        # the wrapper and hides where the submit actually died.
        chain: list[str] = []
        node: BaseException | None = failure.__cause__
        for _ in range(3):
            if node is None:
                break
            chain.append(repr(node))
            node = node.__cause__
        lwd_logger.error(
            "[edge] transfer failed on %s seqnos=%s: "
            "aborting %d request(s), engine continues; cause=%s",
            failure.connection,
            sorted(failure.seqnos),
            len(request_ids),
            " <- ".join(chain) if chain else repr(failure),
        )
        if request_ids:
            # finish_requests only removes the requests -- without an
            # explicit error output the frontend never learns and the
            # client hangs until it disconnects. Send each victim a
            # client-visible ERROR through the same channel the admission
            # gate uses for rejections, capturing the client index before
            # the abort scrubs the scheduler state.
            clients = {
                request.request_id: request.client_index
                for request_id in request_ids
                if (request := self.scheduler.requests.get(request_id)) is not None
            }
            self.abort_requests(request_ids)
            for request_id, client_index in clients.items():
                self._send_finish_outputs_to_client(
                    [request_id],
                    client_index,
                    FinishReason.ERROR,
                    RequestError(
                        code="transfer_failed",
                        message=(
                            "LWD data-plane transfer failed on "
                            f"{failure.connection}: request aborted"
                        ),
                        retryable=True,
                    ),
                )
                # error level: the delivery itself must be observable -- a
                # missing curl response with this line present means the
                # frontend dropped it; without this line, containment
                # never reached the delivery.
                lwd_logger.error(
                    "[edge] transfer failure delivered req=%s client=%d",
                    request_id,
                    client_index,
                )
        # Empty outputs: the batch produced nothing, but the engine keeps
        # stepping. Matches the step_with_batch_queue return contract.
        return {}, False

    def _lwd_mm_budget_reason(self, request: Request) -> str | None:
        """Encoder-cache byte budget: None admits, a reason rejects.

        The worker never evicts entries a live request still references, so
        the cache only stays inside its budget if admission keeps the
        committed set inside it: the requests still in PREFILL, the prefix
        waiters that already passed admission and enqueue on READY (they are
        not in ``scheduler.requests`` yet), and the requests whose dispatched
        chunks are still queued -- the scheduler already counts those as past
        PREFILL, but the worker has not run the chunk that releases their
        entries. A request that adds no encoder-cache bytes of its own (text
        only, or prompt embeds) is never refused for someone else's media.
        """
        token_bytes = self._lwd_mm_token_bytes
        if token_bytes is None:
            return None
        needed = request_vision_tokens(request) * token_bytes
        if needed == 0:
            return None
        committed = {
            req_id: other
            for req_id, other in self.scheduler.requests.items()
            if req_id != request.request_id
            and not other.is_finished()
            and self.scheduler._lwd_req_phase(other) is LwdReqPhase.PREFILL
        }
        control = getattr(self, "_lwd_prefix_control", None)
        if control is not None:
            for req_id, (waiter, _timer) in control.pending.items():
                # A speculative waiter is enqueued already: the phase filter
                # above decided whether it counts.
                if req_id == request.request_id:
                    continue
                if req_id in self.scheduler.requests:
                    continue
                committed[req_id] = waiter
        # Snapshot: admission and step_with_batch_queue share the engine
        # thread, the tuple only guards against a future caller. Assembly
        # always installs a deque; tolerate the attribute being absent or
        # None so the check never becomes the thing that kills the engine.
        for _future, scheduler_output, _exec_future in tuple(
            getattr(self, "batch_queue", None) or ()
        ):
            lwd_batch = getattr(scheduler_output, "lwd_batch", None)
            if lwd_batch is None:
                continue
            if lwd_batch.batch_type is not LwdBatchType.LWD_EMBED:
                continue
            meta = lwd_batch.batch_meta
            if meta is None:
                continue
            for req_id in meta.req_ids:
                if req_id in committed or req_id == request.request_id:
                    continue
                if req_id in meta.aborted_req_ids:
                    continue
                queued = self.scheduler.requests.get(req_id)
                if queued is None or queued.is_finished():
                    continue
                committed[req_id] = queued
        live = sum(
            request_vision_tokens(other) * token_bytes for other in committed.values()
        )
        if needed + live <= LWD_MM_HASH_CACHE_MAX_BYTES:
            return None
        return (
            f"edge encoder cache budget exceeded: this request needs "
            f"{needed} bytes, the committed requests hold {live}, the budget "
            f"is {LWD_MM_HASH_CACHE_MAX_BYTES}"
        )

    def _lwd_gate_reason(self, request: Request) -> str | None:
        """Admission gate: None admits, a reason rejects.

        On-demand activation owns Cloud/DP selection and stale-incarnation
        recovery, so cached route health must not block its ``ensure_link``.
        Other modes reject before probing an unaddressable connection.

        The request's source edge comes from the SCHEDULER's routing identity
        (``_lwd_edge_id_of``: static edge_share -> the attach client_index,
        standalone or dynamic edge -> the engine's instance identity) — the
        same source the
        router uses, never the request id string (the ``e<id>-`` prefix
        exists only on the CLOUD side, after ``wrap_req_id``; edge-side
        ids are bare and an unparsable one defaulted to edge 0, which
        rejected every request on any edge whose instance id is not 0).
        The heartbeat monitor's ``silent_routes()`` already unions the
        frozen sweep snapshot with a LIVE staleness view: the sweep runs at
        step head, so a cloud that went silent while the engine idled must
        not admit the very request that wakes it.
        All routes silent rejects everything; a request whose source
        edge is fully silent is rejected. Elastic partial start adds
        the not-yet-adopted case: a request whose source edge has NO
        adopted cloud (the planned cloud starts later, or is still
        loading) is rejected the same way — fail fast and retryably.
        Letting it through would route it to an unaddressable
        connection and kill the shared engine."""
        if self.lwd_config.topology.on_demand_membership:
            return None
        edge_id = self.scheduler._lwd_edge_id_of(request)
        # Snapshot before iterating: _lwd_clouds is written by the
        # control-plane IO thread (runtime adoption) while this runs on
        # the engine thread per request; a Python-level iteration raises
        # on the concurrent insert, tuple(dict) completes in C.
        scoped = {c for c in tuple(self._lwd_clouds) if c.edge_id == edge_id}
        unavailable_clouds = {
            c.cloud_id
            for c in scoped
            if (c.cloud_id, c.dp_idx) in self._lwd_runtime_connections
            and (c.cloud_id, c.dp_idx) not in self._lwd_serviceable_connections
        }
        scoped = {c for c in scoped if c.cloud_id not in unavailable_clouds}
        if not scoped:
            if unavailable_clouds:
                return (
                    "cloud unavailable (a cloud DP is draining or its "
                    "data-plane build was refused or has not run)"
                )
            return (
                f"cloud unavailable (no adopted connection for edge "
                f"{edge_id}; the planned cloud has not started/registered "
                f"yet)"
            )
        # Dynamic runtime connections are admitted only when every DP of
        # their cloud is serviceable. One draining DP must not leave a
        # sibling DP eligible to route a request into a partial replacement.
        silent = self._lwd_heartbeat.silent_routes()
        if not silent:
            return None
        if set(self._lwd_clouds) <= silent or (scoped and scoped <= silent):
            return f"cloud unavailable (silent routes {sorted(silent)})"
        return None

    def _lwd_abort_dynamic_requests(
        self, connection_id: LwdConnectionId, request_ids: tuple[str, ...]
    ) -> None:
        if not request_ids:
            return
        self.abort_requests(list(request_ids))
        outputs: dict[int, list[str]] = {}
        for request_id in request_ids:
            request = self.scheduler.requests.get(request_id)
            if request is not None:
                outputs.setdefault(request.client_index, []).append(request_id)
        for client_index, owned_ids in outputs.items():
            self._send_abort_outputs_to_client(owned_ids, client_index)

    def _lwd_connection_batches_empty(self, connection_id: LwdConnectionId) -> bool:
        return not any(
            (lwd_batch := item[1].lwd_batch) is not None
            and (batch_meta := lwd_batch.batch_meta) is not None
            and batch_meta.connection_id == connection_id
            for item in (self.batch_queue or ())
        )

    def _lwd_discard_aborted_down_notifications(self, request_ids: list[str]) -> None:
        if not request_ids:
            return
        aborted = set(request_ids)
        retained = deque()
        skipped: list[tuple[LwdConnectionId, LwdC2eNotify]] = []
        for connection, notify in self.scheduler.unembed_notify_queue:
            has_live_request = False
            for index, request_id in enumerate(notify.req_ids):
                if request_id in aborted:
                    continue
                request = self.scheduler.requests.get(request_id)
                if request is None or request.is_finished():
                    continue
                if (
                    index < len(notify.prefix_nonces)
                    and getattr(request, "lwd_prefix_nonce", 0)
                    != notify.prefix_nonces[index]
                ):
                    continue
                has_live_request = True
                break
            if has_live_request or notify.down_seqno < 0:
                retained.append((connection, notify))
            else:
                skipped.append((connection, notify))
        self.scheduler.unembed_notify_queue = retained
        for connection, notify in skipped:
            try:
                lwd_get_data_plane().skip_seqno(
                    LwdChannelType.DOWN,
                    notify.down_seqno,
                    connection,
                    op="recv",
                )
                self.model_executor.collective_rpc(
                    "lwd_skip_down_recv_seqno",
                    args=(connection, notify.down_seqno),
                )
                lwd_logger.info(
                    "[LWD] discarded fully aborted DOWN notify conn=%s seqno=%d",
                    connection,
                    notify.down_seqno,
                )
            except Exception:
                # Keep the existing transport timeout as the final fallback if
                # the worker cleanup itself is unavailable.
                self.scheduler.unembed_notify_queue.append((connection, notify))
                lwd_logger.exception(
                    "[LWD] failed to discard aborted DOWN notify conn=%s seqno=%d",
                    connection,
                    notify.down_seqno,
                )

    def abort_requests(self, request_ids: list[str]) -> None:
        """Notify each request's original cloud DP, then finish natively."""
        # Death certificate (error level): name the caller chain that ordered
        # the abort AND each victim's progress state at the moment of death
        # (idle seconds, whether its first DOWN wait had started, the time
        # left on its deadline). With the 3-frame scheduler attribution this
        # makes every abort's killer and victim state identifiable.
        import sys

        caller = " <- ".join(
            sys._getframe(depth).f_code.co_name for depth in (1, 2, 3)
        )
        certificates = []
        for request_id in request_ids:
            progress = self._lwd_request_progress.get(request_id)
            if progress is None:
                certificates.append(f"{request_id}:no-progress-record")
                continue
            now = time.monotonic()
            certificates.append(
                f"{request_id}:idle={now - progress.updated_at:.1f}s "
                f"down_started={progress.down_started} "
                f"deadline_left={progress.first_down_deadline - now:.1f}s"
            )
        lwd_logger.error(
            "[edge] abort_requests caller=%s victims=[%s]",
            caller,
            "; ".join(certificates),
        )
        control = getattr(self, "_lwd_prefix_control", None)
        if control is not None:
            control.prepare_abort(request_ids)
        for request_id in request_ids:
            self._lwd_probe_manager.abort(request_id)
            self._lwd_probe_chains.pop(request_id, None)
            if self._lwd_mixed is not None:
                self._lwd_mixed.cancel(request_id)
        routed_aborts = self.scheduler.lwd_edge_abort(request_ids)
        self._lwd_discard_aborted_down_notifications(request_ids)
        for dp_idx, request_id in routed_aborts:
            if dp_idx in self._lwd_heartbeat.frozen_silent_routes():
                # A silent cloud cannot receive the notify anyway, and its
                # own bookkeeping dies with the restart/reset; skipping
                # keeps the abort (and the containment driving it) from
                # stalling behind the send retries of a dead peer.
                self._lwd_note_skipped_abort(dp_idx, request_id)
                continue
            request = self.scheduler.requests.get(request_id)
            self._lwd_send_to_cloud(
                dp_idx,
                LwdAbortNotify(request_id, getattr(request, "lwd_prefix_nonce", 0)),
            )
        super().abort_requests(request_ids)
        for request_id in request_ids:
            rejection = self._lwd_rejection_reasons.pop(request_id, None)
            if rejection is not None:
                self._lwd_send_rejection(request_id, *rejection)

    def _lwd_forget_skipped_aborts(self, connection: LwdConnectionId) -> None:
        """Drop the per-connection skip counter when a session ends."""
        counts = getattr(self, "_lwd_skipped_abort_notifies", None)
        if counts is not None:
            counts.pop(connection, None)

    def _lwd_note_skipped_abort(self, dp_idx: LwdConnectionId, request_id: str) -> None:
        """Count an abort notify a silent cloud cannot receive; its own
        negotiation and execution watchdogs reclaim the request instead."""
        counts = getattr(self, "_lwd_skipped_abort_notifies", None)
        if counts is None:
            counts = self._lwd_skipped_abort_notifies = {}
        skipped = counts.get(dp_idx, 0) + 1
        counts[dp_idx] = skipped
        request = self.scheduler.requests.get(request_id)
        nonce = getattr(request, "lwd_prefix_nonce", None) if request else None
        lwd_logger.error(
            "[edge] abort notify skipped req=%s nonce=%s: %s is silent (skipped=%d)",
            request_id,
            "unknown" if nonce is None else nonce,
            dp_idx,
            skipped,
        )

    def _lwd_notify_request(
        self,
        dp_idx: LwdConnectionId,
        request: Request,
        *,
        mixed_payload: bytes | None = None,
    ) -> bool:
        """Announce the request to one cloud DP rank, packing the sampling
        fields from the shared table."""
        sampling_params = request.sampling_params
        assert sampling_params is not None, "LWD generation requires sampling_params"
        values: dict[str, Any] = {
            f: getattr(sampling_params, f) for f in LWD_SAMPLING_DEFAULTS
        }
        if values["max_tokens"] is None:
            values["max_tokens"] = LWD_SAMPLING_DEFAULTS["max_tokens"]
        values["stop_token_ids"] = list(values["stop_token_ids"] or [])
        structured_req = request.structured_output_request
        reasoning_ended = (
            None if structured_req is None else structured_req.reasoning_ended
        )
        reasoning_parser_kwargs = (
            ""
            if structured_req is None
            else lwd_encode_reasoning_parser_kwargs(
                structured_req.reasoning_parser_kwargs
            )
        )
        metadata = self.scheduler.lwd_model_family.request_metadata(request)
        mrope_positions = self.scheduler.lwd_mrope_positions(request.request_id)
        extra = (
            LwdExtra(
                image_placeholder_spans=metadata.image_placeholder_spans,
                mrope_positions=mrope_positions,
            )
            if metadata.image_placeholder_spans or mrope_positions
            else None
        )
        request.lwd_link_epoch = self._lwd_connection_epochs.get(dp_idx, 0)
        notify = LwdRequestNotify(
            request_id=request.request_id,
            num_prompt_tokens=request.num_prompt_tokens,
            block_hashes=list(
                self._lwd_probe_chains.get(request.request_id, request.block_hashes)
            ),
            eos_token_id=sampling_params.eos_token_id,
            prefix_nonce=getattr(request, "lwd_prefix_nonce", 0),
            skip_reading_prefix_cache=(
                request.skip_reading_prefix_cache
                or (
                    self.lwd_config.coordination is not None
                    and self.lwd_config.coordination.placement_only
                )
            ),
            prefix_hit_tokens=getattr(
                request, "lwd_speculative_hit", request.num_computed_tokens
            ),
            prefix_speculative=getattr(request, "lwd_prefix_speculative", False),
            structured_outputs=(
                ""
                if sampling_params.structured_outputs is None
                else lwd_encode_structured_outputs(sampling_params.structured_outputs)
            ),
            reasoning_ended=reasoning_ended,
            reasoning_parser_kwargs=reasoning_parser_kwargs,
            **values,
        )
        if (
            self._lwd_mixed is not None
            and structured_req is not None
            and structured_req.uses_remote_grammar
        ):
            if mixed_payload is None:
                raise LwdMixedGrammarError(
                    "invalid_artifact", "mixed request has no compiled artifact"
                )
            self._lwd_mixed.submit(request, dp_idx, mixed_payload, notify, extra)
            return True
        return self._lwd_send_to_cloud(dp_idx, notify, extra=extra)

    def _lwd_finish_request(self, request: Request) -> None:
        self._lwd_request_progress.pop(request.request_id, None)
        self._lwd_probe_chains.pop(request.request_id, None)
        if self._lwd_mixed is not None:
            self._lwd_mixed.cancel(request.request_id)
