# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Cloud engine cores serving multiple edge connections per DP rank.

Range notifies post extended early-receive hints, request notifies become
native ADDs with prompt-length and M-RoPE metadata, and abort notifies use the
native ABORT path. Step metadata is flushed to the edge in post_step.

The LWD seams live in LwdCloudEngineCoreMixin and are orthogonal to the
engine base: LwdCloudEngineCore (EngineCoreProc) serves one DP rank of a
cloud instance and non-MoE multi-DP deployments; LwdCloudDPEngineCore
(DPEngineCoreProc) serves MoE multi-DP deployments, inheriting the native
DP semantics (wave state machine, dummy batches, START_DP_WAVE, stats
publishing) unchanged.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import msgspec
import torch

from vllm.config.lwd import LwdConnectionId, LwdTopologyIncrement
from vllm.config.lwd.topology import (
    LwdDP,
    LwdDPConnection,
)
from vllm.distributed.lwd.lwd_data_plane import lwd_get_data_plane
from vllm.distributed.lwd.lwd_payload_scrambler import lwd_register_scramble_peer
from vllm.distributed.lwd.lwd_types import LwdChannelType
from vllm.lwd_logger import lwd_logger
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import DPEngineCoreProc, EngineCoreProc
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_ledger import (
    LwdCloudLedger,
)
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_scheduler import (
    LwdCloudScheduler,
)
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_prefix_cache import (
    LwdProbeQueryAdapter,
    init_lwd_prefix_cache,
)
from vllm.v1.lwd_control.control_cloud_scheduler.prefix.lwd_prefix_admission import (
    lwd_build_probe_responder,
    lwd_prefix_replay_start,
    lwd_refill_edge_shortfall,
    lwd_truncate_to_edge_start,
)
from vllm.v1.lwd_control.control_cloud_scheduler.prefix.lwd_probe_responder import (
    LwdPrefixIndexReplica,
    LwdProbeResponder,
)
from vllm.v1.lwd_control.control_scheduler.lwd_base_engine import (
    LwdBaseEngineCore,
)
from vllm.v1.lwd_control.control_scheduler.lwd_base_scheduler import (
    lwd_spec_factor,
)
from vllm.v1.lwd_control.lwd_comm.lwd_control_plane import (
    LwdCloudControlPlane,
    LwdPeerNotRegisteredError,
)
from vllm.v1.lwd_control.lwd_comm.lwd_id_adapter import unwrap_req_id, wrap_req_id
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LWD_MIXED_STRUCTURED_OUTPUT_PROTOCOL,
    LWD_SAMPLING_DEFAULTS,
    LwdAbortNotify,
    LwdC2eNotify,
    LwdCloudHeartbeat,
    LwdCloudParamsNotify,
    LwdCloudToEdgeMessage,
    LwdEdgeToCloudMessage,
    LwdExtra,
    LwdGrammarChunkNotify,
    LwdMessage,
    LwdPing,
    LwdPong,
    LwdPrefixReadyNotify,
    LwdRangeItem,
    LwdRangeNotify,
    LwdRefillNotify,
    LwdRequestNotify,
    LwdSeqnoDiscardItem,
    LwdSeqnoDiscardRequest,
    LwdSeqnoDiscardResponse,
    lwd_decode_edge_to_cloud,
    lwd_decode_reasoning_parser_kwargs,
    lwd_decode_structured_outputs,
    lwd_encode_message,
)
from vllm.v1.lwd_control.lwd_comm.lwd_prefix import (
    LWD_REQUEST_EXECUTION_PER_TOKEN_S,
    LWD_REQUEST_EXECUTION_TIMEOUT_S,
)
from vllm.v1.lwd_control.lwd_comm.lwd_seqno_recovery import (
    LWD_MAX_CONTROL_GAP,
    LwdSeqnoRecovery,
)
from vllm.v1.lwd_control.lwd_control_diag import LwdControlDiag
from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_protocol import LwdConnectionKey
from vllm.v1.lwd_control.lwd_mixed.lwd_cloud_mixed import LwdCloudMixedGrammar
from vllm.v1.lwd_control.lwd_mixed.lwd_grammar_artifacts import (
    LwdGrammarArtifactError,
)
from vllm.v1.lwd_observability import lwd_observability
from vllm.v1.request import Request

# Debug-level cloud concurrency snapshot interval.
_LWD_CLOUD_CONC_LOG_INTERVAL_S = 10.0
_LWD_RECLAIM_ALERT_INTERVAL_S = 30.0
_LWD_FORCED_REFILL_DEFER_S = 30.0
_LWD_RECLAIM_ALERT_THRESHOLD = 8
_LWD_RESERVATION_ORPHAN_GRACE_S = 30.0
_LWD_UP_TRANSFER_IDLE_TIMEOUT_S = 60.0
_LWD_DOWN_DISCARD_HISTORY_CAP = 256
# Seconds between one cloud DP's liveness heartbeats to its edges. This
# cadence and the edge's silent threshold (LWD_PEER_PROGRESS_TIMEOUT_S in
# lwd/topology) are the two halves of ONE liveness contract — the
# sender's pace and the judge's threshold — so any change must consider
# both files together.
LWD_HELLO_INTERVAL_S = 1.0


@dataclass(frozen=True)
class _LwdNegotiationWaiter:
    prefix_nonce: int
    connection: LwdConnectionId
    owner_epoch: int
    timer: threading.Timer


def _lwd_log_sent_to_edge(peer: LwdPeer, message: LwdCloudToEdgeMessage) -> None:
    """Full-payload log of one cloud->edge control-plane message once queued
    for the peer; pairs with the edge-side `[edge] c2e received` log. The
    per-step c2e notify gets per-row detail (top trees are reduced to
    lengths to bound log volume)."""
    if isinstance(message, LwdC2eNotify):
        lwd_logger.debug(
            "[LWD][cloud] c2e sent to edge %s seqno=%d reqs=%d hidden_numel=%d "
            "req_ids=%s accepted=%s finish=%s nonces=%s top_tree_lens=%s",
            peer,
            message.down_seqno,
            len(message.req_ids),
            message.hidden_num_elements,
            message.req_ids,
            message.num_accepted_tokens,
            message.finish_reasons,
            message.prefix_nonces,
            [len(top) for top in message.top_id_ths],
        )
    else:
        lwd_logger.debug(
            "[LWD][cloud] %s sent to edge %s: %s",
            type(message).__name__,
            peer,
            message,
        )


class LwdCloudEngineCoreMixin(LwdBaseEngineCore):
    """The LWD seams of a cloud engine, shared by both engine bases."""

    lwd_scheduler_cls = LwdCloudScheduler
    lwd_role = "cloud"
    scheduler: LwdCloudScheduler

    def __init__(self, *args: Any, lwd_dp_size: int, **kwargs: Any) -> None:
        vllm_config = kwargs["vllm_config"]
        if (
            vllm_config.cache_config.enable_prefix_caching
            and getattr(vllm_config, "kv_transfer_config", None) is not None
        ):
            raise ValueError(
                "[LWD] prefix caching with KV connector is unsupported: "
                "external hits bypass the negotiated READY boundary"
            )
        # Pre-recv hint MQ must exist before super().__init__ spawns the
        # executor workers (same process): create_hint_mq() publishes the
        # handle through the environment, and only processes spawned after
        # that see it. The sideband MQ exists because rpc_broadcast_mq is
        # drained by the worker's single-threaded busy loop, which sits
        # inside a several-hundred-ms prefill forward - hints queued behind
        # it would lose the whole point of pre-posting the receive.
        from vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv import create_hint_mq

        dp_idx = vllm_config.parallel_config.data_parallel_index
        connections = tuple(
            connection.connection_id
            for connection in vllm_config.lwd_config.connections
            if connection.connection_id.dp_idx == dp_idx
        )
        if not connections and not vllm_config.lwd_config.topology.dynamic_membership:
            # A static topology is the single source of edge routing.
            raise ValueError(
                f"[LWD] cloud DP rank {dp_idx} of instance "
                f"{vllm_config.lwd_config.instance_id} has no edge connection"
            )
        self._lwd_hint_mqs = {
            connection: create_hint_mq(connection) for connection in connections
        }
        # This cloud engine process's generation: an engine instance
        # attribute, the single source every consumer is wired to
        # explicitly -- _lwd_assemble passes it into the control-plane
        # spec (hence into every accept), and the heartbeat thread sends
        # it on every beat. A fresh value per process start is what
        # rotates the payload-scramble factors on a cloud restart without
        # any operator action; the edge also treats a change of it as
        # "this cloud DP restarted" (liveness epoch). 16 hex chars
        # (64-bit), half the edge session's 32: both widths are arbitrary
        # heritage, the ids are only ever compared for equality.
        self._lwd_boot_id = uuid.uuid4().hex[:16]
        super().__init__(*args, lwd_dp_size=lwd_dp_size, **kwargs)
        # The cloud endpoint worker created its done-report MQ during
        # init_device; now that the executor is up, fetch its handle over
        # the executor's collective RPC (the executor itself stays free of
        # LWD plumbing). Exactly one worker - the endpoint rank - must
        # report a handle; anything else is a wiring error.
        from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

        self._lwd_done_mqs = {}
        for connection in self._lwd_hint_mqs:
            handles = [
                handle
                for handle in self.model_executor.collective_rpc(
                    "lwd_early_recv_done_handle", args=(connection,)
                )
                if handle is not None
            ]
            if len(handles) != 1:
                raise RuntimeError(
                    "[LWD] early receive expects one endpoint worker reporting "
                    f"completions for {connection}, got {len(handles)}"
                )
            self._lwd_done_mqs[connection] = MessageQueue.create_from_handle(
                handles[0], 0
            )
        lwd_logger.info(
            "[LWD][pre-recv] %d hint MQ(s) created, done MQs attached via RPC",
            len(self._lwd_hint_mqs),
        )

    def _lwd_init_prefix_cache(self) -> None:
        state = init_lwd_prefix_cache(
            self.vllm_config,
            self.scheduler.kv_cache_config,
            self.scheduler.kv_cache_manager,
            use_eagle=bool(getattr(self.scheduler, "use_eagle", False)),
        )
        self._lwd_prefix_state = state
        self._lwd_prefix_enabled = state.enabled
        self._lwd_hash_block_size = state.hash_block_size
        if state.enabled:
            self.scheduler.lwd_prefix_reservations = state.reservations
            self.scheduler.lwd_refill_sender = self._lwd_send_refill

    def _lwd_assemble(self) -> None:
        if self.vllm_config.model_config.skip_tokenizer_init:
            # StructuredOutputManager builds its tokenizer and compile
            # executor only with a tokenizer; without one the first
            # constrained request would crash at grammar_init. Fail fast at
            # startup instead (the cloud slice ships the tokenizer per F2
            # metadata rules).
            raise ValueError(
                "[LWD] the cloud engine requires its tokenizer "
                "(skip_tokenizer_init=True is not supported): grammar "
                "compilation and the sampling bitmask happen on the cloud"
            )
        self._lwd_init_prefix_cache()
        self._lwd_edges: set[LwdPeer] = set()
        self._lwd_seen_connections: set[LwdConnectionId] = set()
        # (session, boot) per connection. The engine thread stamps every
        # early-recv hint with the pair so the TP worker processes -- which
        # own the data-plane queues in their own processes -- can register
        # their process-local scrambler with the same generations.
        self._lwd_peer_generations: dict[LwdConnectionId, tuple[str, str]] = {}
        self._lwd_ledger = LwdCloudLedger(self.scheduler)
        self._lwd_engine_index = int(
            self.vllm_config.parallel_config.data_parallel_index
        )
        self._lwd_membership_runtime = None
        if self.lwd_config.topology.dynamic_membership:
            from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_cloud_adapter import (
                LwdCloudEngineAdapter,
            )
            from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_cloud_runtime import (
                LwdCloudMembershipRuntime,
            )

            self._lwd_membership_runtime = LwdCloudMembershipRuntime(
                LwdCloudEngineAdapter(self),
                self._lwd_engine_index,
                peer_liveness_timeout_s=(
                    self.lwd_config.topology.control_plane.peer_liveness_timeout_s
                ),
            )
        self.scheduler.lwd_hash_block_size = self._lwd_hash_block_size
        if self.lwd_config.topology.dynamic_membership:
            lwd_logger.info(
                "[LWD] dynamic cloud timeouts handshake=%.1fs "
                "peer_liveness=%.1fs release=10.0s",
                self.lwd_config.topology.control_plane.handshake_timeout_s,
                self.lwd_config.topology.control_plane.peer_liveness_timeout_s,
            )
        prefix_hash_block_size = self._lwd_hash_block_size
        coordination = self.lwd_config.coordination
        self._lwd_probe_query = None
        # The probe query serves probes whenever coordination is enabled,
        # NOT only with prefix caching: probe replies also carry placement
        # and routing data (engine_index / cloud_id) plus health
        # bookkeeping, which must keep flowing with prefix caching off.
        # With caching disabled the NoPrefixCache KV coordinator returns an
        # empty hit, so probes answer with zero hits instead of hanging in
        # a consumer-less HTTP command queue until the 20s timeout.
        if coordination is not None and coordination.enabled:
            self._lwd_probe_query = LwdProbeQueryAdapter(
                manager=self.scheduler.kv_cache_manager,
                hash_block_size=self._lwd_hash_block_size,
                alignment_tokens=self._lwd_prefix_state.alignment_tokens,
                instance_id=(
                    self.lwd_config.instance.name
                    if self.lwd_config.topology.dynamic_membership
                    else f"cloud-{self.lwd_config.instance_id}"
                ),
                cloud_id=(
                    self.lwd_config.instance.name
                    if self.lwd_config.topology.dynamic_membership
                    else self.lwd_config.instance_id
                ),
                # With caching off the query only carries placement/health;
                # the manifest chain is built at the edge's own granularity,
                # so the cloud hash-block-size contract does not apply.
                prefix_caching=self._lwd_prefix_enabled,
            )
        self.scheduler.lwd_prefix_hits = self._lwd_ledger.prefix_hits
        self._lwd_coord_pending: queue.Queue[dict[str, Any]] = queue.Queue()
        self._lwd_control_processor = None
        self._lwd_probe_replica: LwdPrefixIndexReplica | None = None
        self._lwd_probe_responder: LwdProbeResponder | None = None
        self.cloud_control_event_queue = getattr(
            self, "cloud_control_event_queue", None
        )
        command_queue = getattr(self, "cloud_control_command_queue", None)
        if self._lwd_probe_query is not None:
            if command_queue is None or self.cloud_control_event_queue is None:
                raise RuntimeError(
                    "[LWD] prefix caching requires HTTP coordination queues"
                )
            from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_control import (
                LwdCloudControlProcessor,
            )

            self._lwd_control_processor = LwdCloudControlProcessor(
                self._lwd_coord_pending,
                self.cloud_control_event_queue,
                poll_budget=coordination.probe_poll_budget,
                membership_handler=self._lwd_handle_membership_command,
            )
            assert self._lwd_probe_query is not None
            (
                self._lwd_probe_responder,
                self._lwd_probe_replica,
            ) = lwd_build_probe_responder(
                self._lwd_probe_query,
                self._lwd_prefix_enabled,
                self.scheduler.kv_cache_manager,
                self.cloud_control_event_queue,
            )
            threading.Thread(
                target=self._lwd_coord_wake_loop,
                name="lwd-ctrl-wake",
                daemon=True,
            ).start()
        self._lwd_cloud_conc_last_log = 0.0
        sched_config = self.vllm_config.scheduler_config
        self._lwd_mixed = None
        self._lwd_mixed_notified_backends: dict[LwdPeer, str] = {}
        if self.lwd_config.topology.feature_ctrl.mixed_structured_output:
            self._lwd_mixed = LwdCloudMixedGrammar.from_config(
                self.vllm_config, self.structured_output_manager
            )
        # Scheduling limits are checked by the edge.
        self._lwd_cloud_params = LwdCloudParamsNotify(
            max_num_batched_tokens=sched_config.max_num_batched_tokens,
            max_num_seqs=sched_config.max_num_seqs,
            num_speculative_tokens=lwd_spec_factor(self.vllm_config) - 1,
            prefix_caching=self._lwd_prefix_enabled,
            hash_block_size=self._lwd_hash_block_size,
            prefix_alignment_tokens=self._lwd_prefix_state.alignment_tokens,
            prefix_alignment_required=self._lwd_prefix_state.alignment_required,
            prefix_use_eagle=self._lwd_prefix_state.use_eagle,
            prefix_hash_block_size=prefix_hash_block_size,
            prefix_replay_tokens=getattr(self.scheduler, "prefix_replay_tokens", 0),
            structured_output_protocol=(
                LWD_MIXED_STRUCTURED_OUTPUT_PROTOCOL
                if self._lwd_mixed is not None
                else ""
            ),
            mixed_profile_id=(
                "" if self._lwd_mixed is None else self._lwd_mixed.profile_id
            ),
            grammar_profile_sha256=(
                "" if self._lwd_mixed is None else self._lwd_mixed.profile_sha256
            ),
        )
        self._lwd_register_recv_hint()
        # Business messages are handed to the engine input queue. Request,
        # reservation, routing and coordinator state therefore have one owner:
        # the engine thread, same as the native scheduler and KV manager.
        self._lwd_connection_epochs: dict[LwdConnectionId, int] = {}
        self._lwd_awaiting_edge_epoch: set[LwdConnectionId] = set()
        self._lwd_negotiation_timeout_s = (
            coordination.prefix_negotiation_timeout_s
            if coordination is not None
            else 60.0
        )
        self._lwd_last_reclaim_alert_s = 0.0
        # A refill is the same shape as the prefix negotiation: the cloud asks
        # and waits for the edge's next UP rows.
        self.scheduler.lwd_refill_timeout_s = self._lwd_negotiation_timeout_s
        self._lwd_negotiation_waiters: dict[str, _LwdNegotiationWaiter] = {}
        self._lwd_down_metadata: dict[LwdConnectionId, dict[int, LwdC2eNotify]] = {}
        self._lwd_down_metadata_times: dict[LwdConnectionId, dict[int, float]] = {}
        self._lwd_discarded_seqnos: dict[LwdConnectionId, dict[int, None]] = {}
        self._lwd_deferred_down_errors: dict[tuple[LwdConnectionId, int, int], str] = {}
        self._lwd_prompt_offsets: dict[str, int] = {}
        self._lwd_up_progress: dict[str, float] = {}
        self._lwd_request_deadlines: dict[str, tuple[float, int, int]] = {}
        self._lwd_last_up_progress_sweep = 0.0
        host_plane = self.lwd_config.topology.deployment.data_plane_host
        # A missing UP data frame blocks the worker's completion reports for
        # every later seqno on this connection until the recv watchdog fires.
        # Use the same effective budget as the edge's DOWN watchdog so a
        # symmetric data loss cannot abort collateral requests at different
        # times depending on the receiving side.
        self._lwd_up_transfer_idle_timeout_s = (
            host_plane.request_progress_idle_timeout_s
            if host_plane is not None
            else max(_LWD_UP_TRANSFER_IDLE_TIMEOUT_S, 60.0)
        )
        self._lwd_up_recovery = LwdSeqnoRecovery(
            "lwd_up",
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
        self._lwd_hello_interval_s = LWD_HELLO_INTERVAL_S
        self._lwd_last_heartbeat_at = 0.0
        plane = self._lwd_start_control_plane(generation=self._lwd_boot_id)
        plane.set_liveness_tick(self._lwd_control_io_tick)
        lwd_logger.info(
            "[LWD][cloud] engine assembled: control plane on %s", plane.endpoint
        )
        # The liveness epoch / scramble generation `self._lwd_boot_id` was
        # drawn in __init__ before this plane was built, so every accept and
        # heartbeat already carries it.

    def _lwd_decode(self, payload: bytes) -> tuple[LwdMessage, LwdExtra]:
        return lwd_decode_edge_to_cloud(payload)

    def _lwd_reset_host_peer(self, connection: LwdConnectionId) -> bool | None:
        """Reset a host connection after a fresh Edge registration."""
        topology = self.lwd_config.topology
        host_plane = topology.deployment.data_plane_host
        if (
            not topology.is_host_comm
            or host_plane is None
            or (
                host_plane.deployment != "sidecar"
                and not topology.is_static_edge_share_plan
            )
        ):
            return None
        try:
            results = self.model_executor.collective_rpc(
                "lwd_reset_peer_connection", args=(connection,)
            )
        except Exception:
            lwd_logger.exception(
                "[LWD][cloud] host peer reset failed for %s", connection
            )
            return False
        reset_count = sum(result is True for result in results)
        if reset_count != 1:
            lwd_logger.error(
                "[LWD][cloud] host peer reset for %s expected one endpoint "
                "worker, got %d",
                connection,
                reset_count,
            )
            return False
        return True

    def _lwd_sync_connection_owner_epoch(self, connection: LwdConnectionId) -> bool:
        """Publish a new owner epoch before any request can be admitted."""
        epoch = self._lwd_connection_epochs.get(connection, 0)
        try:
            self.model_executor.collective_rpc(
                "lwd_set_connection_owner_epoch", args=(connection, epoch)
            )
        except Exception:
            lwd_logger.exception(
                "[LWD][cloud] owner epoch sync failed conn=%s epoch=%d",
                connection,
                epoch,
            )
            return False
        return True

    def _lwd_current_cloud_params(self) -> LwdCloudParamsNotify:
        mixed = getattr(self, "_lwd_mixed", None)
        if mixed is None:
            return self._lwd_cloud_params
        locked_backend = self.structured_output_manager.locked_backend
        if locked_backend is None and mixed.configured_backend != "auto":
            locked_backend = mixed.configured_backend
        return msgspec.structs.replace(
            self._lwd_cloud_params,
            structured_output_locked_backend=locked_backend or "",
        )

    def _lwd_handle_peer_registered(
        self, peer: LwdPeer, *, session_id: str, boot_id: str
    ) -> None:
        """Engine thread: remember the edge and send it the scheduling
        limits before anything else.

        The wakeup ordering puts the scrambler registration (the pair as
        exchanged on the wire: the edge's `session_id` from its hello, this
        cloud's `boot_id`) before any flight on the connection."""
        connection = self._lwd_connection_of(peer)
        lwd_register_scramble_peer(connection, session_id=session_id, boot_id=boot_id)
        self._lwd_peer_generations[connection] = (session_id, boot_id)
        is_restart = connection in self._lwd_seen_connections
        if is_restart:
            old_epoch = self._lwd_connection_epochs.get(connection, 0)
            self._lwd_retire_connection_requests(connection, old_epoch)
            self._lwd_connection_epochs[connection] = old_epoch + 1
            self._lwd_up_recovery.reset(connection)
            self._lwd_down_metadata.pop(connection, None)
            self._lwd_down_metadata_times.pop(connection, None)
            self._lwd_discarded_seqnos.pop(connection, None)
            for key in tuple(self._lwd_deferred_down_errors):
                if key[0] == connection:
                    self._lwd_deferred_down_errors.pop(key, None)
        reset_result = self._lwd_reset_host_peer(connection) if is_restart else None
        epoch_synced = self._lwd_sync_connection_owner_epoch(connection)
        if reset_result is False or not epoch_synced:
            # Do not hang the next request behind a failed reset: admission
            # will fail it explicitly. A later fresh session may retry.
            self._lwd_ledger.failed_connections.add(connection)
        else:
            self._lwd_ledger.failed_connections.discard(connection)
        self._lwd_seen_connections.add(connection)
        awaiting = getattr(self, "_lwd_awaiting_edge_epoch", None)
        if awaiting is None:
            awaiting = self._lwd_awaiting_edge_epoch = set()
        awaiting.add(connection)
        self._lwd_edges.add(peer)
        # A (re)registered edge is a NEW process incarnation: its seqno
        # streams restart from zero, so the connection's old-incarnation
        # bookkeeping must not gate the new one. The ledger's latest_seqnos
        # kept the old stream's high-water mark, dropping the new stream's
        # first RangeNotify as a "duplicate" — the request hung with its
        # UP frame already sent and nothing posted to receive it. (This
        # callback fires only for a fresh registration or a session
        # replacement, never for the same process's retried hellos, so
        # the reset cannot fire on a mere link blip.)
        self._lwd_ledger.reset_connection(connection)
        cloud_params = self._lwd_current_cloud_params()
        if self._lwd_mixed is not None:
            self._lwd_mixed_notified_backends[peer] = (
                cloud_params.structured_output_locked_backend
            )
        self._lwd_send_until_queued(peer, cloud_params)
        if self._lwd_membership_runtime is not None:
            self._lwd_membership_runtime.note_registered(
                LwdConnectionKey(
                    str(peer.instance_id),
                    str(self.lwd_config.instance.name),
                    self._lwd_engine_index,
                )
            )
        # error level: once per (re)registration, the cloud-side completion
        # marker of the control-plane recovery.
        lwd_logger.error(
            "[LWD][cloud] edge %s registered; scheduling limits sent: %s",
            peer,
            cloud_params,
        )

    def _lwd_adopt_edge_owner_epoch(
        self,
        connection: LwdConnectionId,
        owner_epoch: int,
        request_ids: Iterable[str],
    ) -> bool:
        """Calibrate the connection epoch from the edge's Ranges.

        Each edge registration can produce a different number of cloud-side
        restarts (for example, an old pending control link registers just before
        an in-progress release removes it, then the replacement link registers
        again).  The edge's Range is the first place its local owner epoch is
        observable.  Adopt that value only when its request generation belongs
        to the latest registration; stale Range traffic must still be rejected.

        Outside the post-registration window a strictly NEWER edge generation
        is still adoptable: the edge's own resets (heartbeat confirmed silent,
        control gap, discarded output) bump its epoch WITHOUT any
        re-registration, and without this door the cloud keeps its old epoch
        and drops every post-reset Range as "old-epoch" -- the prefill data of
        every request after a mid-life reset. A newer value is safe: the edge
        epoch is monotonic per process, so stale in-flight Ranges can never
        carry a HIGHER value than the live generation. Older values stay
        rejected (stale traffic from a superseded generation).
        """
        awaiting = getattr(self, "_lwd_awaiting_edge_epoch", None)
        current = self._lwd_connection_epochs.get(connection, 0)
        in_window = awaiting is not None and connection in awaiting
        if not in_window and owner_epoch <= current:
            return False
        if owner_epoch == current:
            # in_window is True here (a <= current outside the window
            # already returned above).
            awaiting.discard(connection)
            return True
        request_ids = tuple(request_ids)
        if not request_ids:
            return False
        ledger = self._lwd_ledger
        affected = {
            request_id
            for request_id, peer in ledger.request_routes.items()
            if self._lwd_connection_of(peer) == connection
            and ledger.request_epochs.get(request_id) == current
            and request_id not in ledger.retired_req_ids
        }
        if not affected.issuperset(request_ids):
            return False
        self._lwd_connection_epochs[connection] = owner_epoch
        if awaiting is not None:
            awaiting.discard(connection)
        # error level: this adoption is the recovery point itself (it ends
        # the epoch skew that dropped every post-reset Range); error-only
        # deployments must see which value was adopted and from where.
        lwd_logger.error(
            "[LWD][cloud] adopted edge owner epoch conn=%s cloud_epoch=%d "
            "edge_epoch=%d from %s",
            connection,
            current,
            owner_epoch,
            "latest edge registration" if in_window else "newer edge generation",
        )
        for request_id in affected:
            ledger.request_epochs[request_id] = owner_epoch
            deadline = self._lwd_request_deadlines.get(request_id)
            if deadline is not None and deadline[2] == current:
                self._lwd_request_deadlines[request_id] = (
                    deadline[0],
                    deadline[1],
                    owner_epoch,
                )
        for request_id, waiter in tuple(self._lwd_negotiation_waiters.items()):
            if (
                request_id in affected
                and waiter.connection == connection
                and waiter.owner_epoch == current
            ):
                self._lwd_start_negotiation_waiter(request_id, waiter.prefix_nonce)
        if not self._lwd_sync_connection_owner_epoch(connection):
            self._lwd_ledger.failed_connections.add(connection)
        return True

    def _lwd_send_until_queued(
        self,
        peer: LwdPeer,
        message: LwdCloudToEdgeMessage,
        *,
        extra: LwdExtra | None = None,
    ) -> bool:
        """Queue once without sleeping the shared engine; report queue failure."""
        try:
            sent = self._lwd_send(peer, message, extra=extra)
        except LwdPeerNotRegisteredError:
            sent = False
        if not sent:
            lwd_logger.error(
                "[LWD][cloud] %s to edge %s dropped: outbound queue unavailable",
                type(message).__name__,
                peer,
            )
            return False
        if isinstance(message, LwdC2eNotify):
            lwd_observability.count(self._lwd_connection_of(peer), "DOWN", "C2E_SENT")
        _lwd_log_sent_to_edge(peer, message)
        return True

    def _lwd_send_prefix_ready(
        self, request_id: str, hit_tokens: int, nonce: int, error: str = ""
    ) -> None:
        peer = self._lwd_ledger.request_routes.get(request_id)
        if peer is None:
            # The edge aborted this generation (or its connection failed)
            # after the route was retired: a cancelled request has no reply
            # destination. Reaching here means a route outlived its
            # generation, which add_request's entry guard should have caught;
            # log at error to surface that invariant break.
            lwd_logger.error(
                "[LWD][prefix] drop READY req=%s nonce=%d: generation already retired",
                request_id,
                nonce,
            )
            return
        request = self.scheduler.requests.get(request_id)
        replay_start = (
            lwd_prefix_replay_start(self.scheduler, request, hit_tokens)
            if request is not None
            else hit_tokens
        )
        self._lwd_send_until_queued(
            peer,
            LwdPrefixReadyNotify(
                unwrap_req_id(request_id), hit_tokens, nonce, error, replay_start
            ),
        )
        # error level: the READY reply is exactly the message the parked
        # edge engine waits on; its presence/absence decides the wedge.
        lwd_logger.error(
            "[LWD][prefix] READY req=%s hit=%d replay_start=%d nonce=%d error=%r",
            request_id,
            hit_tokens,
            replay_start,
            nonce,
            error,
        )

    def _lwd_send_refill(
        self, request_id: str, start_row: int, end_row: int, prefix_nonce: int
    ) -> None:
        peer = self._lwd_ledger.request_routes.get(request_id)
        if peer is None:
            # Same abort-before-send race as READY: the generation was already
            # retired, so there is no edge to refill. Log at error to surface
            # a route that outlived its generation.
            lwd_logger.error(
                "[LWD][prefix] drop REFILL req=%s nonce=%d: generation already retired",
                request_id,
                prefix_nonce,
            )
            return
        self._lwd_send_until_queued(
            peer,
            LwdRefillNotify(
                unwrap_req_id(request_id), start_row, end_row, prefix_nonce
            ),
        )
        lwd_logger.info(
            "[LWD][prefix] REFILL req=%s rows=[%d, %d) nonce=%d",
            request_id,
            start_row,
            end_row,
            prefix_nonce,
        )

    def _lwd_publish_usage_start(self, request: Request) -> None:
        event_queue = getattr(self, "cloud_control_event_queue", None)
        if event_queue is None:
            return
        event_queue.put(
            {
                "type": "usage_start",
                "request_id": request.request_id,
                "engine_index": self._lwd_engine_index,
                "prefix_nonce": getattr(request, "lwd_prefix_nonce", 0),
            }
        )

    def _lwd_start_negotiation_waiter(self, request_id: str, prefix_nonce: int) -> None:
        self._lwd_cancel_negotiation_waiter(request_id)
        peer = self._lwd_ledger.request_routes[request_id]
        connection = self._lwd_connection_of(peer)
        owner_epoch = self._lwd_connection_epochs.get(connection, 0)
        if self._lwd_ledger.negotiated_generations.get(request_id) == (
            prefix_nonce,
            owner_epoch,
        ):
            return

        def expire() -> None:
            self.input_queue.put_nowait(
                (
                    EngineCoreRequestType.WAKEUP,
                    (
                        request_id,
                        "prefix_negotiation_timeout",
                        prefix_nonce,
                        owner_epoch,
                    ),
                )
            )

        timer = threading.Timer(self._lwd_negotiation_timeout_s, expire)
        timer.daemon = True
        self._lwd_negotiation_waiters[request_id] = _LwdNegotiationWaiter(
            prefix_nonce, connection, owner_epoch, timer
        )
        timer.start()

    def _lwd_cancel_negotiation_waiter(
        self, request_id: str, prefix_nonce: int | None = None
    ) -> None:
        waiter = self._lwd_negotiation_waiters.get(request_id)
        if waiter is None or (
            prefix_nonce is not None and waiter.prefix_nonce != prefix_nonce
        ):
            return
        self._lwd_negotiation_waiters.pop(request_id, None)
        waiter.timer.cancel()

    def _lwd_cancel_connection_negotiations(
        self, connection: LwdConnectionId, owner_epoch: int | None = None
    ) -> None:
        for request_id, waiter in tuple(self._lwd_negotiation_waiters.items()):
            if waiter.connection == connection and (
                owner_epoch is None or waiter.owner_epoch == owner_epoch
            ):
                self._lwd_cancel_negotiation_waiter(request_id)

    def _lwd_handle_negotiation_timeout(
        self, request_id: str, prefix_nonce: int, owner_epoch: int
    ) -> None:
        waiter = self._lwd_negotiation_waiters.get(request_id)
        if (
            waiter is None
            or waiter.prefix_nonce != prefix_nonce
            or waiter.owner_epoch != owner_epoch
        ):
            return
        self._lwd_negotiation_waiters.pop(request_id, None)
        ledger = self._lwd_ledger
        if ledger.request_nonces.get(request_id) != prefix_nonce or (
            request_id in ledger.retired_req_ids
            and ledger.retired_nonces.get(request_id) == prefix_nonce
        ):
            return
        peer = ledger.request_routes.get(request_id)
        lwd_logger.error(
            "[LWD][prefix] negotiation timeout req=%s nonce=%d epoch=%d",
            request_id,
            prefix_nonce,
            owner_epoch,
        )
        self._lwd_handle_abort_notify(LwdAbortNotify(request_id, prefix_nonce))
        if peer is not None:
            self._lwd_send_error_c2e(peer, unwrap_req_id(request_id), prefix_nonce)

    def add_request(self, request: Request, request_wave: int = 0) -> None:
        nonce = getattr(request, "lwd_prefix_nonce", 0)
        request_id = request.request_id
        if self._lwd_ledger.consume_stale_add(request_id, nonce):
            # The edge aborted this generation after its RequestNotify but
            # before this queued ADD was consumed: never resurrect it.
            lwd_logger.info(
                "[LWD][cloud] drop stale ADD req=%s nonce=%d: generation "
                "already aborted",
                request_id,
                nonce,
            )
            return
        if request_id not in self._lwd_ledger.request_routes:
            # Every legitimate ADD follows a RequestNotify that registered the
            # route; a missing route with no abort tombstone is a wiring bug.
            # Native API requests have no route either. If one reaches this guard,
            # the uncaught exception shuts down EngineCore; AsyncLLM rejects such
            # requests before ADD.
            raise RuntimeError(f"[LWD] ADD without a request route: {request_id}")
        if not self._lwd_prefix_enabled:
            super().add_request(request, request_wave)
            self._lwd_publish_usage_start(request)
            return
        if not nonce:
            lwd_logger.error(
                "[LWD][prefix] reject req=%s: missing prefix nonce",
                request_id,
            )
            return

        if request_id in getattr(self.scheduler, "requests", {}):
            self._lwd_send_prefix_ready(
                request_id, 0, nonce, error="duplicate active request id"
            )
            return
        reservations = getattr(self.scheduler, "lwd_prefix_reservations", None)
        if reservations is None:
            self._lwd_send_prefix_ready(
                request_id, 0, nonce, error="cloud prefix caching is disabled"
            )
            return
        if not getattr(request, "lwd_wire_hashes_adopted", False):
            self._lwd_send_prefix_ready(
                request_id,
                0,
                nonce,
                error="prefix hash chain does not match cloud hash block size",
            )
            return
        try:
            hit_tokens = reservations.reserve(request)
        except Exception as exc:
            lwd_logger.exception("[LWD][prefix] reserve failed req=%s", request_id)
            self._lwd_send_prefix_ready(request_id, 0, nonce, error=str(exc))
            return
        hit_tokens = lwd_truncate_to_edge_start(self.scheduler, request, hit_tokens)
        try:
            super().add_request(request, request_wave)
        except Exception:
            reservations.release(request_id)
            self._lwd_send_prefix_ready(
                request_id, 0, nonce, error="cloud admission failed"
            )
            raise
        self._lwd_start_negotiation_waiter(request_id, nonce)
        self._lwd_publish_usage_start(request)
        self._lwd_ledger.prefix_hits[request_id] = hit_tokens
        lwd_refill_edge_shortfall(self.scheduler, request, hit_tokens)
        self._lwd_send_prefix_ready(request_id, hit_tokens, nonce)

    def _lwd_register_recv_hint(self) -> None:
        """[LWD][pre-recv] Early receive: the hint delivery channel =
        engine -> cloud endpoint worker comm thread. It goes through
        the sideband MQ this engine creates in __init__ (not
        rpc_broadcast_mq: that one is consumed single-threaded by the
        busy_loop and gets blocked by a several-hundred-ms prefill
        forward, so the hint would no longer be "early")."""
        if self._lwd_hint_mqs:
            from vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv import (
                register_hint_sender,
            )

            for connection, hint_mq in self._lwd_hint_mqs.items():
                if hint_mq is None:
                    continue
                # Blocking enqueue: once the gate is on, hints are a
                # correctness dependency; dropping one stalls its connection.
                register_hint_sender(
                    lambda hint, mq=hint_mq: mq.enqueue(hint), connection
                )
            lwd_logger.info(
                "[LWD][pre-recv] hint senders registered for %d connection(s)",
                len(self._lwd_hint_mqs),
            )
        else:
            # PD_mix is the only scheduling mode: a missing hint MQ =
            # hints never go out and the gate never opens; this must be
            # explicitly visible
            lwd_logger.warning(
                "[LWD][pre-recv] hint MQ missing: pre-recv gate will never open"
            )

    def _lwd_dispatch_message(
        self, peer: LwdPeer, msg: LwdMessage, extra: LwdExtra
    ) -> bool:
        """IO thread: preserve order and hand business messages to the engine."""
        if isinstance(msg, LwdPing):
            plane = self._lwd_control_plane
            if plane is not None:
                plane.send_async(
                    peer,
                    lwd_encode_message(LwdPong(probe_id=msg.probe_id)),
                    liveness=True,
                )
            return True
        if isinstance(msg, LwdGrammarChunkNotify) and self._lwd_mixed is not None:
            self.input_queue.put_nowait(
                (EngineCoreRequestType.WAKEUP, (peer, msg, extra))
            )
            return True
        if isinstance(msg, LwdPong):
            return True
        if not isinstance(
            msg,
            (
                LwdRangeNotify,
                LwdRequestNotify,
                LwdAbortNotify,
                LwdSeqnoDiscardRequest,
                LwdSeqnoDiscardResponse,
            ),
        ):
            return False
        self.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, (peer, msg, extra)))
        return True

    def _handle_client_request(
        self, request_type: EngineCoreRequestType, request: Any
    ) -> None:
        if (
            request_type == EngineCoreRequestType.WAKEUP
            and isinstance(request, tuple)
            and len(request) == 6
            and request[1] == "discard_seqnos"
        ):
            self._lwd_discard_seqnos(
                request[0], request[2], request[3], request[4], request[5]
            )
            return
        if (
            request_type == EngineCoreRequestType.WAKEUP
            and isinstance(request, tuple)
            and len(request) == 4
            and request[1] == "prefix_negotiation_timeout"
        ):
            self._lwd_handle_negotiation_timeout(request[0], request[2], request[3])
            return
        if (
            request_type == EngineCoreRequestType.WAKEUP
            and isinstance(request, tuple)
            and len(request) == 3
            and request[1] == "retire_connection"
        ):
            self._lwd_retire_connection(request[0], request[2])
            return
        if (
            request_type == EngineCoreRequestType.WAKEUP
            and isinstance(request, tuple)
            and len(request) == len((LwdPeer, LwdEdgeToCloudMessage, LwdExtra))
            and isinstance(request[0], LwdPeer)
        ):
            peer, msg, extra = request
            try:
                self._lwd_handle_edge_message(peer, msg, extra)
            except Exception:
                lwd_logger.exception(
                    "[LWD][cloud] containing ingest of %s at request scope",
                    type(msg).__name__,
                )
                self._lwd_contain_edge_message(peer, msg)
            return
        super()._handle_client_request(request_type, request)

    def _lwd_contain_edge_message(
        self, peer: LwdPeer, msg: Any, *, canonical: bool = False
    ) -> None:
        """Fail only requests named by a message that could not be processed."""
        if isinstance(msg, LwdRangeNotify):
            requests = [
                (
                    item.request_id
                    if canonical
                    else wrap_req_id(peer.instance_id, item.request_id),
                    item.prefix_nonce,
                )
                for item in msg.items
            ]
            try:
                lwd_get_data_plane().skip_seqno(
                    LwdChannelType.UP,
                    msg.seqno,
                    self._lwd_connection_of(peer),
                    op="recv",
                )
            except Exception:
                lwd_logger.exception(
                    "[LWD][cloud] failed to skip invalid Range seqno=%d", msg.seqno
                )
        elif isinstance(msg, (LwdRequestNotify, LwdAbortNotify)):
            requests = [
                (wrap_req_id(peer.instance_id, msg.request_id), msg.prefix_nonce)
            ]
        else:
            # A bad recovery response is dropped. Its outstanding interval
            # still has a query deadline and will be forced locally.
            return
        for request_id, nonce in requests:
            self._lwd_abort_request_safely(peer, request_id, nonce)

    def _lwd_abort_request_safely(
        self, peer: LwdPeer | None, request_id: str, nonce: int
    ) -> None:
        """Contain one canonical request without escaping into the engine loop."""
        try:
            self._lwd_handle_abort_notify(
                LwdAbortNotify(request_id, prefix_nonce=nonce)
            )
        except Exception:
            # Keep a retry point for local resource cleanup; never escalate a
            # single failed cleanup into an EngineCore failure.
            self._lwd_up_progress[request_id] = time.monotonic()
            lwd_logger.exception(
                "[LWD][cloud] local abort cleanup failed req=%s nonce=%d",
                request_id,
                nonce,
            )
        if peer is None:
            return
        try:
            self._lwd_send_error_c2e(peer, unwrap_req_id(request_id), nonce)
        except Exception:
            lwd_logger.exception(
                "[LWD][cloud] ERROR C2E failed req=%s nonce=%d; "
                "edge request watchdog remains authoritative",
                request_id,
                nonce,
            )

    def _lwd_abort_c2e_safely(self, peer: LwdPeer | None, notify: LwdC2eNotify) -> None:
        for index, request_id in enumerate(notify.req_ids):
            nonce = (
                notify.prefix_nonces[index] if index < len(notify.prefix_nonces) else 0
            )
            self._lwd_abort_request_safely(peer, request_id, nonce)

    def _lwd_send_seqno_query(
        self, connection: LwdConnectionId, epoch: int, start: int, end: int
    ) -> None:
        peer = next(
            (p for p in self._lwd_edges if self._lwd_connection_of(p) == connection),
            None,
        )
        plane = self._lwd_control_plane
        if peer is None or plane is None:
            raise RuntimeError(f"Range query peer missing for {connection}")
        query = LwdSeqnoDiscardRequest(
            channel=LwdChannelType.UP.value,
            start_seqno=start,
            end_seqno=end,
            epoch=epoch,
        )
        if not plane.send_async(peer, lwd_encode_message(query)):
            raise RuntimeError(f"Range query queue full for {connection}")

    def _lwd_schedule_seqno_discard(
        self,
        connection: LwdConnectionId,
        epoch: int,
        start: int,
        end: int,
        reason: str,
    ) -> None:
        self.input_queue.put_nowait(
            (
                EngineCoreRequestType.WAKEUP,
                (connection, "discard_seqnos", epoch, start, end, reason),
            )
        )

    def _lwd_reset_connection(self, connection: LwdConnectionId, reason: str) -> None:
        lwd_logger.error("[LWD][cloud] reset %s: %s", connection, reason)
        lwd_get_data_plane().abort_connection(connection, ConnectionError(reason))
        epoch = self._lwd_connection_epochs.get(connection, 0)
        self._lwd_connection_epochs[connection] = epoch + 1
        self.input_queue.put_nowait(
            (EngineCoreRequestType.WAKEUP, (connection, "retire_connection", epoch))
        )

    def _lwd_handle_seqno_query(
        self, peer: LwdPeer, query: LwdSeqnoDiscardRequest
    ) -> None:
        connection = self._lwd_connection_of(peer)
        if (
            query.epoch != self._lwd_connection_epochs.get(connection, 0)
            or query.channel != LwdChannelType.DOWN.value
            or query.start_seqno < 0
            or query.end_seqno <= query.start_seqno
            or query.end_seqno - query.start_seqno > LWD_MAX_CONTROL_GAP
        ):
            return
        discarded = self._lwd_discarded_seqnos.get(connection, {})
        items: list[LwdSeqnoDiscardItem] = []
        for seqno in range(query.start_seqno, query.end_seqno):
            state = "discarded" if seqno in discarded else "metadata"
            notify = self._lwd_down_metadata.get(connection, {}).get(seqno)
            if state == "metadata" and notify is None:
                state = "not_found"
            items.append(
                LwdSeqnoDiscardItem(
                    seqno=seqno,
                    state=state,
                    req_ids=list(notify.req_ids) if notify is not None else [],
                    prefix_nonces=(
                        list(notify.prefix_nonces) if notify is not None else []
                    ),
                    hidden_num_elements=(
                        notify.hidden_num_elements if notify is not None else 0
                    ),
                )
            )
        response = LwdSeqnoDiscardResponse(
            channel=query.channel,
            start_seqno=query.start_seqno,
            end_seqno=query.end_seqno,
            epoch=query.epoch,
            items=items,
        )
        plane = self._lwd_control_plane
        if plane is not None and not plane.send_async(
            peer, lwd_encode_message(response)
        ):
            lwd_logger.error(
                "[LWD][cloud] C2E metadata response queue full conn=%s range=[%d,%d)",
                connection,
                query.start_seqno,
                query.end_seqno,
            )

    def _lwd_handle_seqno_response(
        self, peer: LwdPeer, response: LwdSeqnoDiscardResponse
    ) -> None:
        connection = self._lwd_connection_of(peer)
        if response.channel != LwdChannelType.UP.value or not (
            self._lwd_up_recovery.valid_response(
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
            peer,
        )

    def _lwd_discard_seqnos(
        self,
        connection: LwdConnectionId,
        epoch: int,
        start: int,
        end: int,
        reason: str,
        items: list[LwdSeqnoDiscardItem] | None = None,
        peer: LwdPeer | None = None,
    ) -> None:
        result = self._lwd_up_recovery.discard_range(connection, start, end, epoch)
        if not result.discarded and not result.ready:
            return
        if peer is None:
            peer = next(
                (
                    p
                    for p in self._lwd_edges
                    if self._lwd_connection_of(p) == connection
                ),
                None,
            )
        metadata = {item.seqno: item for item in items or ()}
        try:
            for seqno in result.discarded:
                lwd_get_data_plane().skip_seqno(
                    LwdChannelType.UP, seqno, connection, op="recv"
                )
                self._lwd_skip_worker_up_recv(connection, seqno)
            # Later ranges hold the retirement tombstones until their hints drain.
            for notify in result.ready:
                self._lwd_handle_range_notify(connection, notify)
            aborted: set[tuple[str, int]] = set()
            for seqno in result.discarded:
                item = metadata.get(seqno)
                if item is None or item.state != "metadata":
                    continue
                for range_item in item.range_items:
                    key = (range_item.request_id, range_item.prefix_nonce)
                    if key in aborted:
                        continue
                    aborted.add(key)
                    canonical_id = (
                        wrap_req_id(peer.instance_id, range_item.request_id)
                        if peer is not None
                        else range_item.request_id
                    )
                    self._lwd_handle_abort_notify(
                        LwdAbortNotify(
                            canonical_id, prefix_nonce=range_item.prefix_nonce
                        )
                    )
                    if peer is not None:
                        self._lwd_send_error_c2e(
                            peer, range_item.request_id, range_item.prefix_nonce
                        )
            lwd_logger.error(
                "[LWD][cloud] UP interval discarded conn=%s epoch=%d range=[%d,%d) "
                "seqnos=%s reason=%s owner_unknown=%d aborted=%d",
                connection,
                epoch,
                start,
                end,
                result.discarded,
                reason,
                sum(
                    seqno not in metadata or metadata[seqno].state != "metadata"
                    for seqno in result.discarded
                ),
                len(aborted),
            )
        except Exception:
            lwd_logger.exception(
                "[LWD][cloud] recovered interval cleanup failed conn=%s epoch=%d; "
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
                        "[LWD][cloud] failed to schedule recovery reset conn=%s",
                        connection,
                    )

    def _lwd_skip_worker_up_recv(self, connection: LwdConnectionId, seqno: int) -> None:
        """Propagate a UP recv skip to the worker-owned host receive FIFO."""
        if not self.lwd_config.topology.is_host_comm:
            return
        self.model_executor.collective_rpc(
            "lwd_skip_up_recv_seqno", args=(connection, seqno)
        )

    def _lwd_retire_connection(self, connection: LwdConnectionId, epoch: int) -> None:
        self._lwd_retire_connection_requests(connection, epoch)
        self._lwd_ledger.reset_connection(connection)
        self._lwd_down_metadata.pop(connection, None)
        self._lwd_down_metadata_times.pop(connection, None)
        self._lwd_discarded_seqnos.pop(connection, None)
        for key in tuple(self._lwd_deferred_down_errors):
            if key[0] == connection:
                self._lwd_deferred_down_errors.pop(key, None)
        self._lwd_up_recovery.reset(connection)

    def _lwd_forget_dynamic_connection(
        self,
        connection: LwdConnectionId,
        owns_request: Callable[[str], bool],
    ) -> None:
        """Drop all engine state owned by a removed dynamic connection.

        Dynamic membership removes a connection and later admits a fresh
        session with the same ``(edge_name, cloud_name, dp_idx)`` key.  The new
        edge process starts its control seqnos from zero, so its recovery
        stream must be a fresh epoch-0 stream rather than the old stream or a
        reset stream with an incremented epoch.  Clearing these maps here also
        prevents old DOWN metadata/discard/deferred-error entries from being
        applied to the next generation.
        """
        self._lwd_cancel_connection_negotiations(connection)
        self._lwd_up_recovery.forget(connection)
        self._lwd_connection_epochs.pop(connection, None)
        awaiting = getattr(self, "_lwd_awaiting_edge_epoch", None)
        if awaiting is not None:
            awaiting.discard(connection)
        self._lwd_down_metadata.pop(connection, None)
        self._lwd_down_metadata_times.pop(connection, None)
        self._lwd_discarded_seqnos.pop(connection, None)
        for key in tuple(self._lwd_deferred_down_errors):
            if key[0] == connection:
                self._lwd_deferred_down_errors.pop(key, None)
        for request_id in tuple(self._lwd_request_deadlines):
            if owns_request(request_id):
                self._lwd_request_deadlines.pop(request_id, None)
        for request_id in tuple(self._lwd_prompt_offsets):
            if owns_request(request_id):
                self._lwd_prompt_offsets.pop(request_id, None)
        for request_id in tuple(self._lwd_up_progress):
            if owns_request(request_id):
                self._lwd_up_progress.pop(request_id, None)
        ledger = self._lwd_ledger
        for request_id in tuple(ledger.negotiated_generations):
            if owns_request(request_id):
                ledger.negotiated_generations.pop(request_id, None)
        for request_id in tuple(ledger.retired_prompt_lens):
            if owns_request(request_id):
                ledger.retired_prompt_lens.pop(request_id, None)
        for request_id in tuple(ledger.prefix_hits):
            if owns_request(request_id):
                ledger.prefix_hits.pop(request_id, None)
        for request_id in tuple(self.scheduler.lwd_recv_rows):
            if owns_request(request_id):
                self.scheduler.lwd_recv_rows.pop(request_id, None)
        reservations = getattr(self.scheduler, "lwd_prefix_reservations", None)
        owned: set[str] = set()
        refill_tables = (
            "_lwd_refill_gate",
            "_lwd_refill_pending",
            "_lwd_refill_deadlines",
        )
        for table in refill_tables:
            owned.update(getattr(self.scheduler, table, ()) or ())
        for request_id in owned:
            if owns_request(request_id):
                self._lwd_clear_refill_state(request_id)
                if reservations is not None:
                    reservations.release(request_id)

    def _lwd_handle_edge_message(
        self, peer: LwdPeer, msg: LwdEdgeToCloudMessage, extra: LwdExtra
    ) -> None:
        lwd_logger.info(
            "[LWD][cloud] ingest msg=%s seqno=%s",
            type(msg).__name__,
            getattr(msg, "seqno", "-"),
        )
        connection_id = self._lwd_connection_of(peer)
        # Sequence recovery and its retires are control protocol messages and
        # must still be serviced while a dynamic-membership route is draining.
        if isinstance(msg, LwdSeqnoDiscardRequest):
            self._lwd_handle_seqno_query(peer, msg)
            return
        if isinstance(msg, LwdSeqnoDiscardResponse):
            self._lwd_handle_seqno_response(peer, msg)
            return
        mixed: LwdCloudMixedGrammar | None = getattr(self, "_lwd_mixed", None)
        if isinstance(msg, LwdGrammarChunkNotify):
            assert mixed is not None
            try:
                mixed.accept_chunk(
                    str(connection_id),
                    msg.handle,
                    msg.index,
                    msg.total_bytes,
                    msg.data,
                    msg.request_id,
                    msg.prefix_nonce,
                )
            except (LwdGrammarArtifactError, ValueError) as exc:
                lwd_logger.exception(
                    "[LWD][cloud] discarded invalid mixed grammar chunk handle=%s",
                    msg.handle,
                )
                if msg.request_id:
                    self._lwd_send_until_queued(peer, mixed.status(msg, error=exc))
            return
        if (
            self._lwd_membership_runtime is not None
            and not isinstance(msg, LwdAbortNotify)
            and self._lwd_membership_runtime.is_draining(
                LwdConnectionKey(
                    str(peer.instance_id),
                    str(self.lwd_config.instance.name),
                    self._lwd_engine_index,
                )
            )
        ):
            if isinstance(msg, LwdRequestNotify):
                self._lwd_send_error_c2e(peer, msg.request_id, msg.prefix_nonce)
            return
        if isinstance(msg, LwdRangeNotify):
            current_epoch = self._lwd_connection_epochs.get(connection_id, 0)
            if msg.owner_epoch != current_epoch:
                request_ids = [
                    wrap_req_id(peer.instance_id, item.request_id) for item in msg.items
                ]
                if not self._lwd_adopt_edge_owner_epoch(
                    connection_id, msg.owner_epoch, request_ids
                ):
                    lwd_logger.error(
                        "[LWD][cloud] ignore old-epoch Range conn=%s seqno=%d epoch=%d",
                        connection_id,
                        msg.seqno,
                        msg.owner_epoch,
                    )
                    return
            else:
                awaiting = getattr(self, "_lwd_awaiting_edge_epoch", None)
                if awaiting is not None:
                    awaiting.discard(connection_id)
            lwd_observability.count(connection_id, "UP", "RANGE_RECEIVED")
        if connection_id in self._lwd_ledger.failed_connections:
            if isinstance(msg, LwdRequestNotify):
                self._lwd_send_error_c2e(peer, msg.request_id, msg.prefix_nonce)
            return
        if isinstance(msg, LwdRangeNotify):
            # Every request id in the batch enters the cloud namespace once.
            msg = msgspec.structs.replace(
                msg,
                items=[
                    msgspec.structs.replace(
                        item, request_id=wrap_req_id(peer.instance_id, item.request_id)
                    )
                    for item in msg.items
                ],
            )
            for ready in self._lwd_up_recovery.accept(connection_id, msg.seqno, msg):
                try:
                    self._lwd_handle_range_notify(connection_id, ready)
                except Exception:
                    lwd_logger.exception(
                        "[LWD][cloud] containing accepted Range seqno=%d at "
                        "message scope",
                        ready.seqno,
                    )
                    self._lwd_contain_edge_message(peer, ready, canonical=True)
            return
        if not isinstance(msg, (LwdRequestNotify, LwdAbortNotify)):
            return
        canonical_id = wrap_req_id(peer.instance_id, msg.request_id)
        msg = msgspec.structs.replace(msg, request_id=canonical_id)
        if isinstance(msg, LwdRequestNotify):
            self._lwd_ledger.retired_routes.pop(canonical_id, None)
            self._lwd_ledger.request_routes[canonical_id] = peer
            self._lwd_ledger.request_epochs[canonical_id] = (
                self._lwd_connection_epochs.get(connection_id, 0)
            )
            self._lwd_handle_request_notify(msg, extra, peer=peer)
        else:
            self._lwd_handle_abort_notify(msg)

    def _lwd_dynamic_connection(self, edge_name: str) -> LwdDPConnection:
        local = self.lwd_config.local_dp(self._lwd_engine_index)
        connection = LwdConnectionId(
            edge_name, self.lwd_config.instance.name, self._lwd_engine_index
        )
        return LwdDPConnection(
            connection,
            LwdDP(dp_idx=0, addr=local.addr),
            local,
        )

    def _lwd_handle_membership_command(self, command: dict[str, Any]) -> None:
        if self._lwd_membership_runtime is not None:
            self._lwd_membership_runtime.handle(command)

    def _lwd_connection_of(self, peer: LwdPeer) -> LwdConnectionId:
        if self.lwd_config.topology.dynamic_membership:
            return LwdConnectionId(
                peer.instance_id,
                self.lwd_config.instance.name,
                self._lwd_engine_index,
            )
        return LwdConnectionId(
            peer.instance_id, self.lwd_config.instance_id, peer.dp_rank
        )

    def _lwd_send_error_c2e(
        self, peer: LwdPeer, request_id: str, prefix_nonce: int = 0
    ) -> None:
        """Settle one Edge request explicitly when no DOWN carrier can exist."""
        from vllm.v1.engine import FinishReason

        self._lwd_send_until_queued(
            peer,
            LwdC2eNotify(
                hidden_num_elements=0,
                top_id_ths=[[]],
                num_accepted_tokens=[0],
                req_ids=[request_id],
                finish_reasons=[int(FinishReason.ERROR)],
                prefix_nonces=[prefix_nonce],
            ),
        )

    def _lwd_apply_topology_increment(self, increment: LwdTopologyIncrement) -> None:
        """C-2/C-3/C-4: admit each new edge to the handshake allowlist,
        build its data-plane pair on the shared listener, and wire its
        hint/done MQ pair. The rest of the join is the existing runtime
        machinery — registration resets the seqno ledgers and resends
        the scheduling limits, the heartbeat fan-out picks the peer up
        from `_lwd_edges`. A data-plane or MQ refusal keeps the edge
        control-plane only; the next detected increment retries.
        Idempotent per edge and per connection: replays do not disturb
        the live allowlist, the listener's route table or the MQs."""
        plane = self._lwd_control_plane
        assert isinstance(plane, LwdCloudControlPlane)
        # In lwd_cluster each cloud engine serves only its own instance's
        # connections (other cloud engines watch the same file and apply
        # their own). A single shared cloud with multiple DP ranks runs one
        # engine per DP: each engine must adopt only its own DP's
        # connections (the same per-DP filter as __init__), or every
        # engine extends worker state with the other DPs' connection ids
        # and the runner's per-edge connection resolution loses
        # uniqueness.
        my_connections = [
            connection
            for connection in increment.new_connections
            if connection.connection_id.cloud_id == self.lwd_config.instance_id
            and connection.connection_id.dp_idx
            == self.vllm_config.parallel_config.data_parallel_index
        ]
        for edge_id in increment.new_edge_ids:
            # Only admit edges that connect to THIS cloud.
            if not any(
                c.connection_id.edge_id == edge_id
                and c.connection_id.cloud_id == self.lwd_config.instance_id
                for c in my_connections
            ):
                continue
            plane.allow_edge(edge_id)
            lwd_logger.error(
                "[LWD][cloud] edge %d admitted to the handshake allowlist "
                "(topology increment)",
                edge_id,
            )
        for connection in my_connections:
            # The UCX listener, token route table and IO registry live in
            # the WORKER processes (MultiprocExecutor); the data-plane
            # hook registry is process-local and empty in the EngineCore.
            # Build via collective_rpc: the endpoint Worker (the one
            # that owns the shared listener) does the work, others return
            # None (not their job, distinct from False = refused).
            results = self.model_executor.collective_rpc(
                "lwd_build_runtime_connection", args=(connection,)
            )
            built = any(result is True for result in results)
            if not built:
                lwd_logger.error(
                    "[LWD] data-plane build refused for %s; the edge's UP "
                    "frames will keep retrying the listener (retried on "
                    "the next topology change)",
                    connection.connection_id,
                )
                continue
            lwd_logger.error(
                "[LWD] runtime connection %s built (serve pair on the shared listener)",
                connection.connection_id,
            )
            self._lwd_wire_runtime_hint_mq(connection.connection_id)

    def _lwd_wire_runtime_hint_mq(self, connection: LwdConnectionId) -> None:
        """C-4: wire one runtime connection's hint/done MQ pair — the
        engine creates the hint MQ, registers the hint sender, RPCs the
        worker to attach/create the per-connection MQs (passing the hint
        MQ's handle explicitly: env vars do NOT cross the process
        boundary in MultiprocExecutor at runtime — they only work at
        startup where workers inherit the engine's env), and stores the
        returned done MQ handle for the drain loop. Idempotent: an
        already-wired connection skips. A failed attempt rolls back its
        local resources so a later topology increment can retry."""
        if connection in self._lwd_hint_mqs:
            return
        from vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv import (
            _encode_handle,
            _hint_senders,
            create_hint_mq,
            register_hint_sender,
        )

        hint_mq = None
        done_mq = None
        sender = None
        previous_sender = _hint_senders.get(connection)
        try:
            hint_mq = create_hint_mq(connection)

            def send_hint(hint: dict[str, Any], mq: Any = hint_mq) -> None:
                mq.enqueue(hint)

            sender = send_hint
            register_hint_sender(sender, connection)
            hint_handle_str = _encode_handle(hint_mq.export_handle())
            handles = [
                handle
                for handle in self.model_executor.collective_rpc(
                    "lwd_attach_runtime_connection_mqs",
                    args=(connection, hint_handle_str),
                )
                if handle is not None
            ]
            if len(handles) != 1:
                lwd_logger.error(
                    "[LWD] runtime MQ wiring failed for %s: expected one "
                    "endpoint worker to report a done MQ handle, got %d; "
                    "rolling back for a later topology increment to retry",
                    connection,
                    len(handles),
                )
            else:
                from vllm.distributed.device_communicators.shm_broadcast import (
                    MessageQueue,
                )

                done_mq = MessageQueue.create_from_handle(handles[0], 0)
        except Exception:
            lwd_logger.exception(
                "[LWD] runtime MQ wiring failed for %s; rolling back for "
                "a later topology increment to retry",
                connection,
            )
        else:
            if hint_mq is not None and done_mq is not None:
                self._lwd_hint_mqs[connection] = hint_mq
                self._lwd_done_mqs[connection] = done_mq
                lwd_logger.error("[LWD] runtime hint/done MQs wired for %s", connection)
                return

        if sender is not None and _hint_senders.get(connection) is sender:
            if previous_sender is None:
                _hint_senders.pop(connection, None)
            else:
                _hint_senders[connection] = previous_sender
        for mq in (done_mq, hint_mq):
            if mq is None:
                continue
            try:
                mq.shutdown()
            except Exception:
                lwd_logger.exception(
                    "[LWD] runtime MQ rollback cleanup failed for %s", connection
                )

    def _lwd_handle_range_notify(
        self, connection_id: LwdConnectionId, notify: LwdRangeNotify
    ) -> None:
        """Post each new extended hint exactly once, per source connection."""
        latest = self._lwd_ledger.latest_seqnos.get(connection_id, -1)
        if notify.seqno <= latest:
            lwd_logger.info(
                "[LWD][cloud] ignore duplicate RangeNotify seqno=%d", notify.seqno
            )
            return
        items = notify.items
        request_ids = [item.request_id for item in items]
        prompt_lens = [
            self._lwd_ledger.prompt_lens.get(
                item.request_id,
                self._lwd_ledger.retired_prompt_lens.get(
                    item.request_id, item.prompt_len
                ),
            )
            for item in items
        ]
        if any(prompt_len <= 0 for prompt_len in prompt_lens):
            raise RuntimeError(
                f"[LWD] RangeNotify seqno={notify.seqno} arrived before "
                "RequestNotify prompt lengths were recorded"
            )
        self._lwd_ledger.track_range(connection_id, notify.seqno, request_ids)
        invalid: list[tuple[LwdRangeItem, LwdPeer | None]] = []
        now = time.monotonic()
        for item in items:
            current_nonce = self._lwd_ledger.request_nonces.get(item.request_id)
            request_epoch = self._lwd_ledger.request_epochs.get(item.request_id)
            if (
                current_nonce != item.prefix_nonce
                or request_epoch != notify.owner_epoch
            ):
                continue
            if item.is_refill:
                continue
            self._lwd_ledger.negotiated_generations[item.request_id] = (
                item.prefix_nonce,
                notify.owner_epoch,
            )
            self._lwd_cancel_negotiation_waiter(item.request_id, item.prefix_nonce)
            request = self.scheduler.requests.get(item.request_id)
            expected = self._lwd_prompt_offsets.setdefault(
                item.request_id,
                self._lwd_ledger.prefix_hits.get(
                    item.request_id, getattr(request, "lwd_prefix_start", 0)
                ),
            )
            prompt_len = self._lwd_ledger.prompt_lens.get(item.request_id, 0)
            end = item.offset + item.num_tokens
            if (
                item.offset < 0
                or item.num_tokens <= 0
                or item.offset > expected
                or end > prompt_len
            ):
                lwd_logger.error(
                    "[LWD][cloud] prompt discontinuity req=%s nonce=%d "
                    "range=[%d,%d) expected=%d prompt_len=%d; "
                    "aborting only this request",
                    item.request_id,
                    item.prefix_nonce,
                    item.offset,
                    end,
                    expected,
                    prompt_len,
                )
                invalid.append(
                    (item, self._lwd_ledger.request_routes.get(item.request_id))
                )
                continue
            self._lwd_prompt_offsets[item.request_id] = max(expected, end)
            if end >= prompt_len:
                self._lwd_up_progress.pop(item.request_id, None)
            else:
                self._lwd_up_progress[item.request_id] = now
        for item, source in invalid:
            self._lwd_handle_abort_notify(
                LwdAbortNotify(item.request_id, prefix_nonce=item.prefix_nonce)
            )
            if source is not None:
                self._lwd_send_error_c2e(
                    source, unwrap_req_id(item.request_id), item.prefix_nonce
                )
        from vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv import (
            make_recv_hint,
            post_irecv_hint,
        )

        num_tokens = sum(item.num_tokens for item in items)
        lwd_logger.info(
            "[LWD][pre-recv] HINT seqno=%d num_tokens=%d ts=%.3f",
            notify.seqno,
            num_tokens,
            time.monotonic(),
        )
        # The hint is the engine->worker carrier of the generation pair: the
        # worker processes own the data-plane queues (and their process-local
        # scrambler registry) in their own processes on multi-TP clouds.
        generation = self._lwd_peer_generations.get(connection_id)
        if generation is None:
            raise RuntimeError(
                f"[LWD] RangeNotify seqno={notify.seqno} on {connection_id} "
                "arrived before the peer handshake registered its "
                "generation pair"
            )
        hint_fields: dict[str, Any] = {
            "session_id": generation[0],
            "boot_id": generation[1],
            "req_ids": request_ids,
            "rows": [item.num_tokens for item in items],
            "prompt_offsets": [item.offset for item in items],
            "prompt_lens": prompt_lens,
            "prefix_nonces": [item.prefix_nonce for item in items],
            "owner_epoch": notify.owner_epoch,
        }
        if any(item.is_refill for item in items):
            hint_fields["refills"] = [item.is_refill for item in items]
        post_irecv_hint(
            make_recv_hint(
                notify.seqno,
                num_tokens,
                connection_id=connection_id,
                **hint_fields,
            )
        )

    def _lwd_handle_request_notify(
        self,
        notify: LwdRequestNotify,
        extra: LwdExtra,
        *,
        peer: LwdPeer | None = None,
    ) -> None:
        request_id = notify.request_id
        mixed: LwdCloudMixedGrammar | None = getattr(self, "_lwd_mixed", None)
        use_mixed = mixed is not None and bool(notify.structured_outputs)
        try:
            if use_mixed:
                assert peer is not None
                assert mixed is not None
                mixed.pin(
                    request_id,
                    notify.structured_outputs,
                    str(self._lwd_connection_of(peer)),
                )
            self._lwd_reset_refill_state_for_generation(request_id, notify.prefix_nonce)
            self._lwd_ledger.negotiated_generations.pop(request_id, None)
            self._lwd_prompt_offsets[request_id] = notify.prefix_hit_tokens
            self._lwd_up_progress.pop(request_id, None)
            self._lwd_ledger.prompt_lens[request_id] = notify.num_prompt_tokens
            # Zero is a real generation nonce, not an absent value. Always replace
            # the previous generation before any ERROR/abort path reads the ledger.
            self._lwd_ledger.request_nonces[request_id] = notify.prefix_nonce
            owner_epoch = self._lwd_ledger.request_epochs.get(request_id, 0)
            execution_s = (
                LWD_REQUEST_EXECUTION_TIMEOUT_S
                + notify.max_tokens * LWD_REQUEST_EXECUTION_PER_TOKEN_S
            )
            self._lwd_request_deadlines[request_id] = (
                time.monotonic() + execution_s,
                notify.prefix_nonce,
                owner_epoch,
            )
            request = self._lwd_build_request(notify, extra)
            if request.use_structured_output:
                # This path constructs Request directly and therefore bypasses
                # EngineCore.preprocess_add_request, the native grammar-init hook;
                # without this explicit init the request would sit in
                # WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR forever with no error.
                self.structured_output_manager.grammar_init(request)
        except Exception as exc:
            if not use_mixed:
                raise
            assert mixed is not None
            mixed.release(request_id)
            self._lwd_prompt_offsets.pop(request_id, None)
            self._lwd_up_progress.pop(request_id, None)
            self._lwd_request_deadlines.pop(request_id, None)
            self._lwd_ledger.prompt_lens.pop(request_id, None)
            self._lwd_ledger.request_nonces.pop(request_id, None)
            self._lwd_ledger.request_epochs.pop(request_id, None)
            self._lwd_ledger.request_routes.pop(request_id, None)
            if peer is None:
                raise
            self._lwd_send_until_queued(peer, mixed.status(notify, error=exc))
            lwd_logger.warning(
                "[LWD][cloud] rejected mixed request req=%s: %s", request_id, exc
            )
            return
        if use_mixed:
            assert mixed is not None
            assert peer is not None
            mixed.track(peer, request)
        self.input_queue.put_nowait((EngineCoreRequestType.ADD, (request, 0)))
        # error level: once per request; the notify-processed marker -- its
        # absence pinpoints the request dying before the cloud engine.
        lwd_logger.error(
            "[LWD][cloud] request added req=%s tokens=%d nonce=%d",
            request_id,
            notify.num_prompt_tokens,
            notify.prefix_nonce,
        )
        # A coordinated MoE DP engine must let the native ADD path observe the
        # paused state and emit start_wave. Waking only this rank here suppresses
        # that notification and can leave its peers asleep for the next collective.
        native_dp_wake = isinstance(self, DPEngineCoreProc) and self.has_coordinator
        if not self.engines_running and not native_dp_wake:
            self.engines_running = True
            lwd_logger.info(
                "[LWD][cloud] first request wakes a paused wave (local fallback)"
            )

    def _lwd_handle_abort_notify(self, notify: LwdAbortNotify) -> None:
        request_id = notify.request_id
        mixed = getattr(self, "_lwd_mixed", None)
        if mixed is not None:
            mixed.release(request_id)
        ledger = self._lwd_ledger
        retired = ledger.retired_nonces.get(request_id)
        if request_id in ledger.retired_req_ids and retired == notify.prefix_nonce:
            return
        current = ledger.request_nonces.get(request_id)
        if current is not None and notify.prefix_nonce != current:
            lwd_logger.warning(
                "[LWD][cloud] ignore stale abort for req=%s nonce=%d current=%d",
                request_id,
                notify.prefix_nonce,
                current,
            )
            return
        if current is None and retired is None and notify.prefix_nonce != 0:
            lwd_logger.warning(
                "[LWD][cloud] ignore abort for unknown generation req=%s nonce=%d",
                request_id,
                notify.prefix_nonce,
            )
            return
        self._lwd_request_deadlines.pop(request_id, None)
        self._lwd_prompt_offsets.pop(request_id, None)
        self._lwd_up_progress.pop(request_id, None)
        self._lwd_cancel_negotiation_waiter(request_id)
        self.scheduler._lwd_refill_gate.discard(request_id)
        self.scheduler._lwd_refill_pending.pop(request_id, None)
        refill_deadlines = getattr(self.scheduler, "_lwd_refill_deadlines", None)
        if refill_deadlines is not None:
            refill_deadlines.pop(request_id, None)
        reservations = getattr(self.scheduler, "lwd_prefix_reservations", None)
        if reservations is not None:
            reservations.release(request_id)
        if request_id not in getattr(self.scheduler, "requests", {}):
            # The matching ADD may still be queued (abort won the race); guard
            # it so the late ADD drops instead of resurrecting this generation.
            ledger.retire_pending_add(request_id, notify.prefix_nonce)
        ledger.retire_request(request_id, preserve_prompt=True)
        lwd_logger.info(
            "[LWD][cloud] abort req=%s nonce=%d", request_id, notify.prefix_nonce
        )
        self.aborts_queue.put_nowait([request_id])
        self.input_queue.put_nowait((EngineCoreRequestType.ABORT, [request_id]))

    def shutdown(self) -> None:
        waiters = getattr(self, "_lwd_negotiation_waiters", {})
        for waiter in tuple(waiters.values()):
            waiter.timer.cancel()
        waiters.clear()
        recovery = getattr(self, "_lwd_up_recovery", None)
        if recovery is not None:
            recovery.close()
        deadlines = getattr(self, "_lwd_request_deadlines", None)
        if deadlines is not None:
            deadlines.clear()
        super().shutdown()

    def _lwd_build_request(
        self, req_notify: LwdRequestNotify, extra: LwdExtra
    ) -> Request:
        """Build a placeholder request and adopt the edge's native wire hashes
        for single-instance prefix negotiation."""
        sampling_params = self._lwd_build_sampling_params(req_notify)
        prompt_embeds = torch.empty(
            req_notify.num_prompt_tokens,
            self.vllm_config.model_config.get_hidden_size(),
            dtype=self.vllm_config.model_config.dtype,
            device="meta",
        )
        local_hasher = getattr(self, "request_block_hasher", None)
        hash_block_size = getattr(self, "_lwd_hash_block_size", 0)
        expected = (
            req_notify.num_prompt_tokens // hash_block_size
            if local_hasher is not None and hash_block_size > 0
            else 0
        )

        def block_hasher(request: Request) -> list[BlockHash]:
            if request.num_output_tokens > 0:
                return []
            # The cloud holds only a meta placeholder for the prompt
            # embeddings (the real rows arrive later over the UP channel), so
            # a local token/embedding hash raises "Cannot copy out of meta
            # tensor".  Adopt the edge's wire chain only when it matches the
            # cloud hash granularity; otherwise leave the request without
            # hashes and let add_request fail closed through
            # lwd_wire_hashes_adopted.
            if (
                local_hasher is not None
                and not request.block_hashes
                and len(req_notify.block_hashes) == expected
            ):
                return [BlockHash(h) for h in req_notify.block_hashes]
            return []

        request = Request(
            request_id=req_notify.request_id,
            prompt_token_ids=None,
            prompt_embeds=prompt_embeds,
            sampling_params=sampling_params,
            pooling_params=None,
            block_hasher=block_hasher if local_hasher is not None else None,
            reasoning_ended=req_notify.reasoning_ended,
            reasoning_parser_kwargs=lwd_decode_reasoning_parser_kwargs(
                req_notify.reasoning_parser_kwargs
            ),
        )
        request.lwd_mrope_positions = extra.mrope_positions
        request.lwd_image_placeholder_spans = list(extra.image_placeholder_spans)
        request.lwd_prefix_nonce = req_notify.prefix_nonce
        # A speculative edge already embeds from its probe hit: that row is
        # the stager's floor and the cloud schedules no lower than it.
        request.lwd_prefix_speculative = req_notify.prefix_speculative
        request.lwd_prefix_start = req_notify.prefix_hit_tokens
        request.lwd_wire_hashes_adopted = (
            local_hasher is not None and len(req_notify.block_hashes) == expected
        )
        request.block_hashes = [BlockHash(h) for h in req_notify.block_hashes]
        return request

    def _lwd_build_sampling_params(
        self, req_notify: LwdRequestNotify
    ) -> SamplingParams:
        """Rebuild sampling state carried by the request notify."""
        values = {f: getattr(req_notify, f) for f in LWD_SAMPLING_DEFAULTS}
        values["stop_token_ids"] = list(values["stop_token_ids"])
        sampling_params = SamplingParams(
            **values,
            skip_reading_prefix_cache=req_notify.skip_reading_prefix_cache,
        )
        sampling_params.update_from_generation_config({}, req_notify.eos_token_id)
        if req_notify.structured_outputs:
            # Decoded after update_from_generation_config so no later native
            # hook re-validates and overwrites the edge-chosen `_backend`.
            # Fail fast: a half-parsed request must never enter the queue.
            try:
                sampling_params.structured_outputs = lwd_decode_structured_outputs(
                    req_notify.structured_outputs,
                    StructuredOutputsParams,
                    mixed=getattr(self, "_lwd_mixed", None) is not None,
                )
            except ValueError as exc:
                raise ValueError(
                    f"[LWD][cloud] request {req_notify.request_id}: {exc}"
                ) from exc
        LwdControlDiag.cloud_request_admitted(req_notify, sampling_params)
        return sampling_params

    def _lwd_coord_wake_loop(self) -> None:
        """Hand MP commands to the probe responder, or when it declines (not a
        probe, replica invalid) to a local queue that wakes the engine thread."""
        command_queue = self.cloud_control_command_queue
        assert command_queue is not None, (
            "[LWD] coordination wake loop requires the control command queue"
        )
        responder = self._lwd_probe_responder
        while True:
            try:
                command = command_queue.get()
            except (EOFError, OSError):
                return
            if responder is not None and responder.answer(command):
                continue
            self._lwd_coord_pending.put(command)
            self.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))

    def _lwd_poll_coordination(self) -> None:
        if self._lwd_membership_runtime is not None:
            self._lwd_membership_runtime.poll()
        probe_query = getattr(self, "_lwd_probe_query", None)
        if probe_query is None:
            return
        replica = getattr(self, "_lwd_probe_replica", None)
        if replica is not None:
            replica.resync_if_needed()
        processor = getattr(
            self, "cloud_control_processor", self._lwd_control_processor
        )
        if processor is not None:
            consumed = processor.poll(probe_query)
            if consumed and not self._lwd_coord_pending.empty():
                self.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))

    def _lwd_check_up_progress(self) -> None:
        now = time.monotonic()
        if now - self._lwd_last_up_progress_sweep < 1.0:
            return
        self._lwd_last_up_progress_sweep = now
        for request_id, last in tuple(self._lwd_up_progress.items()):
            if now - last <= self._lwd_up_transfer_idle_timeout_s:
                continue
            nonce = self._lwd_ledger.request_nonces.get(request_id)
            source = self._lwd_ledger.request_routes.get(request_id)
            lwd_logger.error(
                "[LWD][cloud] UP request progress timeout req=%s idle=%.1fs; "
                "aborting only this request",
                request_id,
                now - last,
            )
            self._lwd_up_progress.pop(request_id, None)
            self._lwd_prompt_offsets.pop(request_id, None)
            self._lwd_abort_request_safely(source, request_id, nonce or 0)
        self._lwd_check_execution_deadlines(now)
        self._lwd_check_refill_deadlines(now)
        self._lwd_check_orphan_reservations(now)
        self._lwd_alert_reclaim_pressure(now)

    def _lwd_clear_refill_state(self, request_id: str) -> None:
        """Drop every refill table entry of one request id."""
        scheduler = self.scheduler
        gate = getattr(scheduler, "_lwd_refill_gate", None)
        if gate is not None:
            gate.discard(request_id)
        pending = getattr(scheduler, "_lwd_refill_pending", None)
        if pending is not None:
            pending.pop(request_id, None)
        deadlines = getattr(scheduler, "_lwd_refill_deadlines", None)
        if deadlines is not None:
            deadlines.pop(request_id, None)

    def _lwd_reset_refill_state_for_generation(
        self, request_id: str, prefix_nonce: int
    ) -> None:
        """A new generation must not inherit the previous one's refill
        gate, while a duplicate notify for the same generation must not
        drop a gate the request is waiting on."""
        if self._lwd_ledger.request_nonces.get(request_id) != prefix_nonce:
            self._lwd_clear_refill_state(request_id)

    def _lwd_check_refill_deadlines(self, now: float) -> None:
        scheduler = self.scheduler
        pending = getattr(scheduler, "_lwd_refill_pending", None) or {}
        deadlines = getattr(scheduler, "_lwd_refill_deadlines", None) or {}
        gate = getattr(scheduler, "_lwd_refill_gate", None) or set()
        for request_id in tuple(gate):
            if request_id not in pending:
                # A gate without a pending entry can never be lifted or
                # timed out; drop it instead of leaking it forever.
                self._lwd_clear_refill_state(request_id)
                lwd_logger.error(
                    "[LWD][cloud] drop stuck refill gate req=%s: no pending entry",
                    request_id,
                )
        for request_id in tuple(pending):
            if request_id not in gate or request_id not in deadlines:
                # Half a refill record can neither be lifted nor timed out.
                self._lwd_clear_refill_state(request_id)
                lwd_logger.error(
                    "[LWD][cloud] drop orphan refill record req=%s",
                    request_id,
                )
        if not pending or not deadlines:
            return
        ledger = self._lwd_ledger
        for request_id, entry in tuple(pending.items()):
            deadline = deadlines.get(request_id)
            if deadline is None or deadline > now:
                continue
            nonce = entry.prefix_nonce
            source = ledger.request_routes.get(request_id)
            stale = (
                request_id in ledger.retired_req_ids
                or ledger.request_nonces.get(request_id) != nonce
            )
            if not stale and source is not None:
                connection = self._lwd_connection_of(source)
                request_epoch = ledger.request_epochs.get(request_id, 0)
                if self._lwd_connection_epochs.get(connection, 0) != request_epoch:
                    stale = True
            if stale:
                # The gate belongs to a generation that is gone; leaving it
                # behind would lock a new request with the same id.
                self._lwd_clear_refill_state(request_id)
                lwd_logger.error(
                    "[LWD][cloud] drop stale refill state req=%s nonce=%d",
                    request_id,
                    nonce,
                )
                continue
            deadlines.pop(request_id, None)
            lwd_logger.error(
                "[LWD][cloud] refill deadline req=%s nonce=%d; "
                "aborting only this request",
                request_id,
                nonce,
            )
            self._lwd_abort_request_safely(source, request_id, nonce)
            still_gated = (gate is not None and request_id in gate) or (
                request_id in pending
            )
            if still_gated:
                # The abort path swallowed an error: keep the gate and retry
                # on a slow cadence instead of un-gating a live request.
                deadlines[request_id] = now + _LWD_RECLAIM_ALERT_INTERVAL_S
                lwd_logger.error(
                    "[LWD][cloud] retry refill deadline req=%s: abort left the gate",
                    request_id,
                )

    def _lwd_reservation_is_unreferenced(self, request_id: str) -> bool:
        """No scheduler request, negotiation waiter or execution deadline owns it."""
        return (
            request_id not in getattr(self.scheduler, "requests", {})
            and request_id not in self._lwd_negotiation_waiters
            and request_id not in self._lwd_request_deadlines
        )

    def _lwd_check_orphan_reservations(self, now: float) -> None:
        reservations = getattr(self.scheduler, "lwd_prefix_reservations", None)
        if reservations is None:
            return
        for request_id, entry in tuple(reservations.entries().items()):
            if not self._lwd_reservation_is_unreferenced(request_id):
                continue
            age = now - entry.created_at
            if age < _LWD_RESERVATION_ORPHAN_GRACE_S:
                continue
            lwd_logger.error(
                "[LWD][prefix] orphan reservation req=%s hit=%d age=%.1fs; releasing",
                request_id,
                entry.hit_tokens,
                age,
            )
            reservations.release(request_id)
            self._lwd_ledger.prefix_hits.pop(request_id, None)

    def _lwd_alert_reclaim_pressure(self, now: float) -> None:
        """Rate-limited error when reclaimable state piles up on this engine."""
        last = getattr(self, "_lwd_last_reclaim_alert_s", float("-inf"))
        if now - last < _LWD_RECLAIM_ALERT_INTERVAL_S:
            return
        scheduler = self.scheduler
        gate = getattr(scheduler, "_lwd_refill_gate", None) or ()
        pending = getattr(scheduler, "_lwd_refill_pending", None) or {}
        deadlines = getattr(scheduler, "_lwd_refill_deadlines", None) or {}
        stuck = sum(
            1
            for request_id in gate
            if request_id not in pending
            or (deadlines.get(request_id) is not None and deadlines[request_id] <= now)
        )
        reservations = getattr(scheduler, "lwd_prefix_reservations", None)
        unreferenced = 0
        if reservations is not None:
            unreferenced = sum(
                1
                for request_id in reservations.entries()
                if self._lwd_reservation_is_unreferenced(request_id)
            )
        if max(stuck, unreferenced) < _LWD_RECLAIM_ALERT_THRESHOLD:
            return
        self._lwd_last_reclaim_alert_s = now
        lwd_logger.error(
            "[LWD][prefix] reclaim pressure: stuck_gates=%d "
            "unreferenced_reservations=%d negotiation_waiters=%d",
            stuck,
            unreferenced,
            len(self._lwd_negotiation_waiters),
        )

    def _lwd_check_execution_deadlines(self, now: float) -> None:
        ledger = self._lwd_ledger
        deadlines = self._lwd_request_deadlines
        for request_id, (deadline, nonce, owner_epoch) in tuple(deadlines.items()):
            if deadline > now:
                continue
            deadlines.pop(request_id, None)
            source = ledger.request_routes.get(request_id)
            if (
                request_id in ledger.retired_req_ids
                or ledger.request_nonces.get(request_id) != nonce
                or ledger.request_epochs.get(request_id) != owner_epoch
            ):
                continue
            if source is not None:
                connection = self._lwd_connection_of(source)
                if self._lwd_connection_epochs.get(connection, 0) != owner_epoch:
                    continue
            lwd_logger.error(
                "[LWD][cloud] request execution deadline req=%s nonce=%d epoch=%d; "
                "aborting only this request",
                request_id,
                nonce,
                owner_epoch,
            )
            self._lwd_abort_request_safely(source, request_id, nonce)

    def has_work(self) -> bool:
        # Native WAKEUP reevaluates this predicate even when the scheduler is
        # idle, giving pending HTTP probe commands a non-blocking poll point.
        self._lwd_poll_coordination()
        self._lwd_check_up_progress()
        return super().has_work()

    def _lwd_poll_mixed_grammar(self) -> None:
        mixed = getattr(self, "_lwd_mixed", None)
        if mixed is None:
            return
        for peer, status in mixed.poll():
            self._lwd_send_until_queued(peer, status)
        cloud_params = msgspec.structs.replace(
            self._lwd_current_cloud_params(), structured_output_lock_update=True
        )
        locked_backend = cloud_params.structured_output_locked_backend
        for peer in self._lwd_edges:
            if self._lwd_mixed_notified_backends.get(peer) == locked_backend:
                continue
            self._lwd_send_until_queued(peer, cloud_params)
            self._lwd_mixed_notified_backends[peer] = locked_backend

    def step_with_batch_queue(self):
        """Drain the early-recv watermark at the head of the step (done
        MQ -> gate readiness predicate); the rest is native."""
        self._lwd_poll_coordination()
        self._lwd_check_up_progress()
        self._lwd_poll_mixed_grammar()
        self._lwd_drain_irecv_completions()
        engine_core_outputs, model_executed = super().step_with_batch_queue()
        self._lwd_publish_finished_usage(engine_core_outputs)
        self._lwd_retire_finished_outputs(engine_core_outputs)
        return engine_core_outputs, model_executed

    def _lwd_report_static_plan_peer_liveness(self) -> None:
        """Tell the static plan session when one cloud DP loses an edge peer."""
        if not self.lwd_config.topology.is_static_edge_share_plan:
            return
        event_queue = getattr(self, "cloud_control_event_queue", None)
        if event_queue is None:
            return
        timeout_s = self.lwd_config.topology.control_plane.peer_liveness_timeout_s
        try:
            stale = self._lwd_control_plane.drop_stale_peers(timeout_s)
        except Exception:
            lwd_logger.exception("[LWD][cloud] failed to check stale edge peers")
            return
        for peer in stale:
            if isinstance(peer.instance_id, int):
                self._lwd_retire_connection_requests(self._lwd_connection_of(peer))
                event_queue.put(
                    {
                        "type": "static_plan_peer_lost",
                        "edge_id": peer.instance_id,
                        "dp_idx": self._lwd_engine_index,
                    }
                )

    def _lwd_control_io_tick(self) -> None:
        """Control-plane IO thread: heartbeat never waits for an engine step."""
        now = time.monotonic()
        if now - self._lwd_last_heartbeat_at < self._lwd_hello_interval_s:
            return
        self._lwd_last_heartbeat_at = now
        plane = self._lwd_control_plane
        if plane is None:
            return
        payload = lwd_encode_message(LwdCloudHeartbeat(self._lwd_boot_id))
        for peer in tuple(self._lwd_edges):
            if not plane.send_async(peer, payload, liveness=True):
                lwd_logger.error("[LWD][cloud] heartbeat queue full for %s", peer)
        lwd_logger.debug(
            "[LWD][cloud] heartbeat sent boot_id=%s edges=%d",
            self._lwd_boot_id,
            len(self._lwd_edges),
        )
        self._lwd_report_static_plan_peer_liveness()

    def step(self):
        """Same for the synchronous step path: drain the watermark at
        the head of the step, the rest is native."""
        self._lwd_poll_coordination()
        self._lwd_check_up_progress()
        self._lwd_poll_mixed_grammar()
        self._lwd_drain_irecv_completions()
        engine_core_outputs, model_executed = super().step()
        self._lwd_publish_finished_usage(engine_core_outputs)
        self._lwd_retire_finished_outputs(engine_core_outputs)
        return engine_core_outputs, model_executed

    def _lwd_publish_finished_usage(self, engine_core_outputs: Any) -> None:
        records = self.scheduler.lwd_finished_records
        event_queue = getattr(
            self, "cloud_control_event_queue", self.cloud_control_event_queue
        )
        from vllm.v1.lwd_control.lwd_comm.lwd_prefix import LwdUsage

        for request_id, (prompt_tokens, completion_tokens, prefix_nonce) in list(
            records.items()
        ):
            cached_tokens = self._lwd_ledger.prefix_hits.get(request_id, 0)
            usage = None
            if completion_tokens is not None:
                usage = LwdUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cached_tokens=cached_tokens,
                )
            if event_queue is not None:
                event_queue.put(
                    {
                        "type": "usage",
                        "request_id": request_id,
                        "usage": usage,
                        "engine_index": self._lwd_engine_index,
                        "prefix_nonce": prefix_nonce,
                    }
                )
            records.pop(request_id, None)
            self._lwd_ledger.prefix_hits.pop(request_id, None)

    def _lwd_retire_finished_outputs(self, engine_core_outputs: Any) -> None:
        if not engine_core_outputs:
            return
        for outputs in engine_core_outputs.values():
            for request_id in outputs.finished_requests or ():
                self._lwd_cancel_negotiation_waiter(request_id)
                self._lwd_request_deadlines.pop(request_id, None)
                self._lwd_prompt_offsets.pop(request_id, None)
                self._lwd_up_progress.pop(request_id, None)
                self._lwd_ledger.retire_request(request_id)
                mixed = getattr(self, "_lwd_mixed", None)
                if mixed is not None:
                    mixed.release(request_id)
            for output in outputs.outputs:
                if output.finish_reason is not None:
                    self._lwd_cancel_negotiation_waiter(output.request_id)
                    self._lwd_request_deadlines.pop(output.request_id, None)
                    self._lwd_prompt_offsets.pop(output.request_id, None)
                    self._lwd_up_progress.pop(output.request_id, None)
                    self._lwd_ledger.retire_request(output.request_id)
                    mixed = getattr(self, "_lwd_mixed", None)
                    if mixed is not None:
                        mixed.release(output.request_id)

    def _lwd_drain_irecv_completions(self) -> None:
        """Merge every connection's done MQ into independent watermarks."""
        from vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv import (
            record_irecv_completions,
        )

        watermark_items: list[Any] = []
        for connection, done_mq in self._lwd_done_mqs.items():
            while True:
                try:
                    item = done_mq.dequeue(timeout=0)
                except TimeoutError:
                    break
                except Exception:
                    lwd_logger.exception(
                        "[LWD][pre-recv] done MQ drain failed for %s", connection
                    )
                    break
                if (
                    isinstance(item, tuple)
                    and len(item) == 5
                    and item[1] == "refill_done"
                ):
                    if item[0] != connection:
                        lwd_logger.error(
                            "[LWD][cloud] drop cross-connection refill done: %r", item
                        )
                        continue
                    if item[4] != self._lwd_connection_epochs.get(connection, 0):
                        lwd_logger.error(
                            "[LWD][cloud] ignore old-epoch refill done: %r", item
                        )
                        continue
                    try:
                        request_id = str(item[2])
                        prefix_nonce = int(item[3])
                    except (TypeError, ValueError, OverflowError):
                        lwd_logger.error(
                            "[LWD][cloud] drop invalid refill done: %r", item
                        )
                        continue
                    self.scheduler.lwd_refill_done(request_id, prefix_nonce)
                    continue
                if isinstance(item, tuple) and len(item) == 6 and item[1] == "op_error":
                    if item[0] != connection:
                        lwd_logger.error(
                            "[LWD][cloud] drop cross-connection op error: %r", item
                        )
                        continue
                    try:
                        channel = LwdChannelType(item[2])
                    except ValueError:
                        lwd_logger.error("[LWD][cloud] drop invalid op error: %r", item)
                        continue
                    self._lwd_handle_op_error(
                        connection,
                        channel,
                        item[3],
                        item[4],
                        item[5],
                    )
                    continue
                if (
                    isinstance(item, tuple)
                    and len(item) == 5
                    and item[1] == "link_error"
                ):
                    if item[0] != connection:
                        lwd_logger.error(
                            "[LWD][cloud] drop cross-connection link error: %r", item
                        )
                        continue
                    if item[3] != self._lwd_connection_epochs.get(connection, 0):
                        lwd_logger.error(
                            "[LWD][cloud] ignore old-epoch link error: %r", item
                        )
                        continue
                    lwd_logger.error(
                        "[LWD][pre-recv] link error on %s at seqno=%s: %s "
                        "(transient: retiring only epoch=%d)",
                        connection,
                        item[2],
                        item[4],
                        item[3],
                    )
                    self._lwd_retire_connection_requests(connection, item[3])
                    continue
                if isinstance(item, tuple) and len(item) == 4 and item[1] == "error":
                    if item[0] != connection:
                        lwd_logger.error(
                            "[LWD][cloud] drop cross-connection early-recv error: %r",
                            item,
                        )
                        continue
                    self._lwd_fail_connection(connection, item[2], item[3])
                    continue
                if (
                    isinstance(item, tuple)
                    and len(item) == 3
                    and isinstance(item[0], tuple)
                ):
                    key, arrived, owner_epoch = item
                    if len(key) != 3:
                        lwd_logger.error(
                            "[LWD][cloud] drop invalid early-recv key: %r", key
                        )
                        continue
                    if key[0] != connection:
                        lwd_logger.error(
                            "[LWD][cloud] drop cross-connection completion: %r", item
                        )
                        continue
                    if owner_epoch != self._lwd_connection_epochs.get(connection, 0):
                        lwd_logger.error(
                            "[LWD][cloud] ignore old-epoch completion: %r", item
                        )
                        continue
                    try:
                        self._lwd_note_arrived(key[0], key[2], arrived)
                    except (TypeError, ValueError, OverflowError):
                        lwd_logger.error(
                            "[LWD][cloud] drop invalid early-recv arrival: %r", item
                        )
                        continue
                    watermark_items.append(key)
                    continue
                lwd_logger.error(
                    "[LWD][cloud] drop unsupported early-recv item: %r", item
                )
        if not watermark_items:
            return
        advanced = record_irecv_completions(watermark_items)
        for connection, _, seqno in advanced:
            self._lwd_ledger.complete_seqno(connection, seqno)
        lwd_logger.info(
            "[LWD][pre-recv] DRAIN n=%d advanced=%s ts=%.3f",
            len(watermark_items),
            advanced,
            time.monotonic(),
        )

    def _lwd_c2e_connection(self, notify: LwdC2eNotify) -> LwdConnectionId | None:
        peers = {
            self._lwd_ledger.request_routes.get(request_id)
            or self._lwd_ledger.retired_routes.get(request_id)
            for request_id in notify.req_ids
        }
        if len(peers) != 1:
            return None
        peer = next(iter(peers))
        return self._lwd_connection_of(peer) if peer is not None else None

    def _lwd_handle_op_error(
        self,
        connection: LwdConnectionId,
        channel: LwdChannelType,
        seqno: int,
        owner_epoch: int,
        error: str,
    ) -> None:
        if owner_epoch != self._lwd_connection_epochs.get(connection, 0):
            lwd_logger.error(
                "[LWD][cloud] ignore old-epoch op error conn=%s channel=%s "
                "seqno=%d epoch=%d",
                connection,
                channel.value,
                seqno,
                owner_epoch,
            )
            return
        aborted = 0
        if channel is LwdChannelType.UP:
            request_ids = tuple(
                self._lwd_ledger.pending_seqnos.get(connection, {}).get(seqno, ())
            )
            for request_id in request_ids:
                if self._lwd_ledger.request_epochs.get(request_id, 0) != owner_epoch:
                    continue
                self._lwd_abort_request_safely(
                    self._lwd_ledger.request_routes.get(request_id),
                    request_id,
                    self._lwd_ledger.request_nonces.get(request_id, 0),
                )
                aborted += 1
            self._lwd_ledger.complete_seqno(connection, seqno)
        else:
            discarded = self._lwd_discarded_seqnos.setdefault(connection, {})
            discarded[seqno] = None
            while len(discarded) > _LWD_DOWN_DISCARD_HISTORY_CAP:
                discarded.pop(next(iter(discarded)))
            pending = next(
                (
                    item
                    for item in self.scheduler.pending_c2e
                    if item.down_seqno == seqno
                    and self._lwd_c2e_connection(item) == connection
                ),
                None,
            )
            notify = self._lwd_down_metadata.get(connection, {}).get(seqno)
            if notify is None and pending is not None:
                notify = msgspec.structs.replace(
                    pending,
                    req_ids=[unwrap_req_id(rid) for rid in pending.req_ids],
                )
            peer = next(
                (
                    item
                    for item in self._lwd_edges
                    if self._lwd_connection_of(item) == connection
                ),
                None,
            )
            if notify is None or peer is None:
                key = (connection, seqno, owner_epoch)
                self._lwd_deferred_down_errors[key] = error
                while len(self._lwd_deferred_down_errors) > 256:
                    self._lwd_deferred_down_errors.pop(
                        next(iter(self._lwd_deferred_down_errors))
                    )
                return
            self._lwd_down_metadata.get(connection, {}).pop(seqno, None)
            self._lwd_down_metadata_times.get(connection, {}).pop(seqno, None)
            aborted = self._lwd_abort_down_notify(peer, notify, owner_epoch)
            if pending is not None:
                self.scheduler.pending_c2e = [
                    item for item in self.scheduler.pending_c2e if item is not pending
                ]
        lwd_logger.error(
            "[LWD][cloud] contained op error conn=%s channel=%s seqno=%d "
            "epoch=%d aborted=%d: %s",
            connection,
            channel.value,
            seqno,
            owner_epoch,
            aborted,
            error,
        )

    def _lwd_abort_down_notify(
        self, peer: LwdPeer, notify: LwdC2eNotify, owner_epoch: int
    ) -> int:
        aborted = 0
        for index, request_id in enumerate(notify.req_ids):
            canonical_id = wrap_req_id(peer.instance_id, request_id)
            if self._lwd_ledger.request_epochs.get(canonical_id, 0) != owner_epoch:
                continue
            nonce = (
                notify.prefix_nonces[index] if index < len(notify.prefix_nonces) else 0
            )
            self._lwd_abort_request_safely(peer, canonical_id, nonce)
            aborted += 1
        return aborted

    def _lwd_fail_connection(
        self, connection: LwdConnectionId, seqno: int, error: Any
    ) -> None:
        """Abort only the failed connection; other edges keep making progress."""
        ledger = self._lwd_ledger
        if connection in ledger.failed_connections:
            return
        ledger.failed_connections.add(connection)
        lwd_logger.error(
            "[LWD][pre-recv] connection %s failed at seqno=%s: %s",
            connection,
            seqno,
            error,
        )
        self._lwd_retire_connection_requests(connection)

    def _lwd_retire_connection_requests(
        self, connection: LwdConnectionId, epoch: int | None = None
    ) -> None:
        """Abort only requests admitted to this connection and link epoch."""
        ledger = self._lwd_ledger
        owner_epoch = (
            self._lwd_connection_epochs.get(connection, 0) if epoch is None else epoch
        )
        self._lwd_cancel_connection_negotiations(connection, owner_epoch)
        request_ids = [
            request_id
            for request_id, peer in ledger.request_routes.items()
            if self._lwd_connection_of(peer) == connection
            and ledger.request_epochs.get(request_id, 0) == owner_epoch
            and request_id not in ledger.retired_req_ids
        ]
        for request_id in request_ids:
            self._lwd_request_deadlines.pop(request_id, None)
            self._lwd_prompt_offsets.pop(request_id, None)
            self._lwd_up_progress.pop(request_id, None)
            self._lwd_clear_refill_state(request_id)
            reservations = getattr(self.scheduler, "lwd_prefix_reservations", None)
            if reservations is not None:
                reservations.release(request_id)
            try:
                self._lwd_send_error_c2e(
                    ledger.request_routes[request_id],
                    unwrap_req_id(request_id),
                    ledger.request_nonces.get(request_id, 0),
                )
            except Exception:
                lwd_logger.exception(
                    "[LWD][cloud] retirement ERROR C2E failed req=%s; "
                    "continuing old-epoch cleanup",
                    request_id,
                )
            if request_id not in getattr(self.scheduler, "requests", {}):
                # Same abort-before-ADD race as a plain abort: guard the
                # queued ADD so it drops instead of resurrecting the request.
                ledger.retire_pending_add(
                    request_id, ledger.request_nonces.get(request_id, 0)
                )
            ledger.retire_request(request_id, preserve_prompt=True)
            self.aborts_queue.put_nowait([request_id])
            self.input_queue.put_nowait((EngineCoreRequestType.ABORT, [request_id]))
        if request_ids:
            lwd_logger.warning(
                "[LWD][cloud] retired %d in-flight requests connection=%s",
                len(request_ids),
                connection,
            )
        mixed = getattr(self, "_lwd_mixed", None)
        if mixed is not None:
            mixed.clear_connection(str(connection))

    def _lwd_note_arrived(
        self,
        connection_id: LwdConnectionId,
        seqno: int,
        arrived: Iterable[tuple[str, int]] | None,
    ) -> None:
        """Merge arrivals only for requests in this connection's pending seqno."""
        ledger = self._lwd_ledger
        pending = ledger.pending_seqnos.get(connection_id, {})
        request_ids = pending.get(seqno)
        if not arrived or request_ids is None:
            return
        touched: list[tuple[str, int, int]] = []
        for request_id, rows in arrived:
            try:
                request_id, rows = str(request_id), int(rows)
            except (TypeError, ValueError):
                continue
            if (
                rows <= 0
                or request_id not in request_ids
                or request_id in ledger.retired_req_ids
            ):
                continue
            previous = self.scheduler.lwd_recv_rows.get(request_id, 0)
            if rows > previous:
                self.scheduler.lwd_recv_rows[request_id] = rows
                prompt_len = ledger.prompt_lens.get(request_id, 0)
                if rows < prompt_len:
                    self._lwd_up_progress[request_id] = time.monotonic()
                else:
                    self._lwd_up_progress.pop(request_id, None)
                touched.append((request_id, previous, rows))
        if touched:
            lwd_logger.info("[LWD][cloud] arrival high watermarks updated: %s", touched)

    def _lwd_log_cloud_concurrency(self) -> None:
        """Debug-level snapshot of this engine's concurrency: how many
        requests it is running right now, plus the backlog and the KV
        cache occupancy they hold."""
        now = time.monotonic()
        if now - self._lwd_cloud_conc_last_log < _LWD_CLOUD_CONC_LOG_INTERVAL_S:
            return
        self._lwd_cloud_conc_last_log = now
        scheduler = self.scheduler
        block_pool = scheduler.kv_cache_manager.block_pool
        reservations = getattr(scheduler, "lwd_prefix_reservations", None)
        lwd_logger.debug(
            "[LWD][dbg] cloud concurrency cloud_id=%d engine=%d running=%d "
            "waiting=%d skipped=%d total=%d step=%d | kv_cache usage=%.1f%% "
            "free=%d total=%d | prefix reservations=%d refill_gate=%d waiters=%d",
            self.lwd_config.instance_id,
            self._lwd_engine_index,
            len(scheduler.running),
            len(scheduler.waiting),
            len(scheduler.deferred_waiting),
            len(scheduler.requests),
            scheduler.current_step,
            block_pool.get_usage() * 100.0,
            block_pool.get_num_free_blocks(),
            max(0, block_pool.num_gpu_blocks - 1),
            len(reservations.entries()) if reservations is not None else 0,
            len(getattr(scheduler, "_lwd_refill_gate", ())),
            len(getattr(self, "_lwd_negotiation_waiters", ())),
        )

    def post_step(self, model_executed: bool) -> None:
        """Flush pending c2e to the edge at the end of the step (the
        scheduler only queues them; both native step paths reach this hook)."""
        # Send-side failures are reported during model execution. Consume them
        # before advertising any carrier from this step, or the edge would post
        # a receive for a frame that was never submitted.
        self._lwd_drain_irecv_completions()
        self._lwd_log_cloud_concurrency()
        if self.scheduler.pending_c2e:
            finished_ids: list[str] = []
            contained_ids: list[str] = []
            try:
                for notify in self.scheduler.pending_c2e:
                    peer: LwdPeer | None = None
                    try:
                        if not notify.req_ids:
                            continue
                        peers = {
                            self._lwd_ledger.request_routes.get(request_id)
                            or self._lwd_ledger.retired_routes.get(request_id)
                            for request_id in notify.req_ids
                        }
                        if len(peers) != 1 or None in peers:
                            raise RuntimeError(
                                "C2E requests have no single known source"
                            )
                        peer = next(iter(peers))
                        restored = msgspec.structs.replace(
                            notify,
                            req_ids=[
                                unwrap_req_id(request_id)
                                for request_id in notify.req_ids
                            ],
                        )
                        if notify.down_seqno >= 0:
                            connection = self._lwd_connection_of(peer)
                            ledger = self._lwd_down_metadata.setdefault(connection, {})
                            ledger[notify.down_seqno] = restored
                            times = self._lwd_down_metadata_times.setdefault(
                                connection, {}
                            )
                            times[notify.down_seqno] = time.monotonic()
                            for old_seqno, recorded in tuple(times.items()):
                                if time.monotonic() - recorded > 300.0:
                                    times.pop(old_seqno, None)
                                    ledger.pop(old_seqno, None)
                            if len(ledger) > 4096:
                                oldest = next(iter(ledger))
                                ledger.pop(oldest, None)
                                times.pop(oldest, None)
                            drop_notify = False
                            for key in tuple(self._lwd_deferred_down_errors):
                                if key[0] != connection or key[1] != notify.down_seqno:
                                    continue
                                self._lwd_deferred_down_errors.pop(key, None)
                                if key[2] != self._lwd_connection_epochs.get(
                                    connection, 0
                                ):
                                    continue
                                ledger.pop(notify.down_seqno, None)
                                times.pop(notify.down_seqno, None)
                                self._lwd_abort_down_notify(peer, restored, key[2])
                                contained_ids.extend(notify.req_ids)
                                drop_notify = True
                            if drop_notify:
                                continue
                        if not self._lwd_send_until_queued(peer, restored):
                            raise RuntimeError("C2E outbound queue unavailable")
                        # Finished routes stay pinned until every pending C2E has
                        # flushed; later zero-accepted/retirement notices are legal.
                        for index, request_id in enumerate(notify.req_ids):
                            if (
                                notify.finish_reasons
                                and notify.finish_reasons[index] != -1
                            ):
                                finished_ids.append(request_id)
                    except Exception:
                        lwd_logger.exception(
                            "[LWD][cloud] containing C2E seqno=%d at request scope",
                            notify.down_seqno,
                        )
                        self._lwd_abort_c2e_safely(peer, notify)
                        contained_ids.extend(notify.req_ids)
            finally:
                self.scheduler.pending_c2e.clear()
            for request_id in finished_ids + contained_ids:
                self._lwd_ledger.clear_retired(request_id)
        super().post_step(model_executed)


class LwdCloudEngineCore(LwdCloudEngineCoreMixin, EngineCoreProc):
    """Cloud PO engine of one DP rank (dp=1 and non-MoE multi-DP): the
    engine processes of a multi-DP non-MoE cloud are independent, so the
    native EngineCoreProc base is the whole story."""


class LwdCloudDPEngineCore(LwdCloudEngineCoreMixin, DPEngineCoreProc):
    """Cloud PO engine of a MoE multi-DP cloud: the native DP engine base
    carries the wave state machine, dummy batches, START_DP_WAVE handling
    and stats publishing, so the MoE engines stay in lockstep exactly as a
    centralized DP deployment; the LWD seams come from the mixin."""
