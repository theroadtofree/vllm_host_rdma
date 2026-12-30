# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Edge scheduler: per-cloud-DP routing and gating + chunked prefill batch
assembly + control-plane egress (RangeNotify/seqno).

The edge side only does embedding (no decode); the request lifecycle stays
with the native scheduler throughout: enqueue -> EMBED (chunk batch
assembly / range announcement) -> on embedding completion, transition to
decode phase and stay in running awaiting the cloud result -> the cloud
result terminates the request (finish code mapped to native finish), and
late results are idempotently dropped.

One LwdCloudDpAccount holds every per-engine bookkeeping (seqno stream,
pending batches, gate); the routing table is pinned at admission and
never changes, so a request's chunks, aborts and results all travel
through its engine's account. Each schedule step serves one engine: a
RangeNotify, a seqno and a UP channel belong to exactly one engine. With
one cloud DP rank every account method degenerates to the previous
single-cloud behaviour.
"""

from __future__ import annotations

import copy
import time
from bisect import bisect_right
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

from vllm.config.lwd import LwdConnectionId
from vllm.lwd_logger import lwd_logger
from vllm.outputs import RequestError
from vllm.v1.core.sched.output import (
    LwdBatch,
    LwdBatchType,
    LwdEmbedBatch,
    LwdUnembedBatch,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    FinishReason,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_cloud_dp_account import (
    LwdCloudDpAccount,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_cloud_health import (
    lwd_rotate_targets,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_picker import (
    LwdPrefillCandidate,
    lwd_grammar_ready,
    lwd_pick_prefill_batch,
)
from vllm.v1.lwd_control.control_scheduler.lwd_base_scheduler import (
    LwdBaseScheduler,
    LwdReqPhase,
)
from vllm.v1.lwd_control.lwd_comm.lwd_id_adapter import lwd_instance_identity
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LWD_NOT_FINISHED,
    LwdC2eNotify,
    LwdCloudParamsNotify,
    LwdEdgeToCloudMessage,
    LwdExtra,
    LwdRangeItem,
    LwdRangeNotify,
    LwdRefillNotify,
)
from vllm.v1.lwd_control.lwd_control_diag import LwdControlDiag
from vllm.v1.lwd_control.lwd_mixed.lwd_replay import (
    LwdMixedReplayError,
    align_replay_codes,
)
from vllm.v1.lwd_control.lwd_model.lwd_model_family import (
    LwdModelFamily,
    lwd_select_model_family,
)
from vllm.v1.metrics.stats import PrefillStats
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.request import Request

LwdSendToCloud = Callable[[LwdConnectionId, LwdEdgeToCloudMessage], None]
"""Sends one message on a full edge -> cloud DP connection."""

# Cloud finish code -> edge terminal state (frontend reason goes through the
# output channel; ERROR maps to ABORTED)
_LWD_FINISH_STATUS = {
    FinishReason.STOP: RequestStatus.FINISHED_STOPPED,
    FinishReason.LENGTH: RequestStatus.FINISHED_LENGTH_CAPPED,
    FinishReason.ABORT: RequestStatus.FINISHED_ABORTED,
    FinishReason.ERROR: RequestStatus.FINISHED_ABORTED,
}


def lwd_edge_scheduler_config(vllm_config: VllmConfig) -> VllmConfig:
    scheduler_config = copy.copy(vllm_config)
    scheduler_config.cache_config = copy.copy(vllm_config.cache_config)
    scheduler_config.cache_config.enable_prefix_caching = False
    return scheduler_config


def _lwd_first_connection(
    connections: tuple[LwdConnectionId, ...], edge_id: int | str
) -> int:
    """Index of the connection of the edge's staggered first DP."""
    pairs = tuple(
        (connection_id.cloud_id, connection_id.dp_idx) for connection_id in connections
    )
    rotated = lwd_rotate_targets(pairs, edge_id)
    if not rotated:
        return 0
    first = rotated[0]
    return next(
        index
        for index, connection_id in enumerate(connections)
        if (connection_id.cloud_id, connection_id.dp_idx) == first
    )


def _lwd_route_order(
    connections: tuple[LwdConnectionId, ...],
    edge_id: int | str,
    last: LwdConnectionId | None,
) -> tuple[LwdConnectionId, ...]:
    """Rotate one logical edge's routes without consuming an admission."""
    routes = tuple(cid for cid in connections if cid.edge_id == edge_id)
    if last is None:
        start = _lwd_first_connection(routes, edge_id)
    else:
        # Continue in sorted order even if the last connection has left.
        start = bisect_right(routes, last)
    return routes[start:] + routes[:start]


class LwdEdgeScheduler(LwdBaseScheduler):
    """Per-cloud-DP routing/gating + chunked prefill scheduling +
    control-plane egress (RangeNotify/seqno)."""

    def __init__(self, *args, **kwargs) -> None:
        original_config = args[0] if args else kwargs["vllm_config"]
        self._lwd_prefix_enabled = bool(
            original_config.cache_config.enable_prefix_caching
        )
        if args:
            args = (lwd_edge_scheduler_config(args[0]), *args[1:])
        else:
            kwargs["vllm_config"] = lwd_edge_scheduler_config(kwargs["vllm_config"])
        super().__init__(*args, **kwargs)
        self._lwd_prefix_hash_block_size = 0
        self._lwd_prefix_hits: dict[str, int] = {}
        self._lwd_pending_refills: deque[SchedulerOutput] = deque()
        self._lwd_announced_refills: set[tuple[LwdConnectionId, int]] = set()
        # Injected by the engine once every cloud accepted the handshake.
        self.lwd_send_to_cloud: LwdSendToCloud | None = None
        self.lwd_refill_abort: Callable[[str], None] | None = None
        self.lwd_on_finish: Callable[[Request], None] | None = None
        self.lwd_on_tokens: Callable[[Request], None] | None = None
        self.lwd_has_pending: Callable[[], bool] | None = None
        self.lwd_embed_queue_has_capacity: Callable[[], bool] | None = None
        # One account per full connection: dp_idx alone is not unique when
        # this edge connects to several clouds.
        lwd_config = self.vllm_config.lwd_config
        assert lwd_config is not None
        self._lwd_instance_id = lwd_instance_identity(lwd_config, 0)
        self._lwd_edge_share = (
            lwd_config.topology.deployment.scene == "edge_share"
            and not lwd_config.topology.dynamic_membership
        )
        self._lwd_on_demand_membership = lwd_config.topology.on_demand_membership
        connections = tuple(
            sorted(c.connection_id for c in lwd_config.initial_connections)
        )
        self._lwd_connections = connections
        # Liveness verdict of the engine's sweep (frozen snapshot,
        # atomically swapped in via lwd_update_silent_routes): a route the
        # sweep declared dead stays out of the routing candidates while
        # its siblings are alive.
        self._lwd_silent_routes: frozenset[LwdConnectionId] = frozenset()
        self._lwd_accounts: dict[LwdConnectionId, LwdCloudDpAccount] = {
            connection_id: LwdCloudDpAccount(connection_id)
            for connection_id in connections
        }
        self._lwd_aborted_req_ids: dict[LwdConnectionId, list[str]] = {
            connection_id: [] for connection_id in connections
        }
        self._lwd_route: dict[str, LwdConnectionId] = {}
        """Request id -> full connection, pinned at admission."""
        # Coordinated requests rotate only when submitting a tied probe winner.
        # Admission must not replay turns when activations finish out of order.
        coordination = lwd_config.coordination
        self._lwd_last_routed: dict[int | str, LwdConnectionId] | None = (
            None if coordination is not None and coordination.enabled else {}
        )
        self._lwd_last_tied_probe: dict[int | str, LwdConnectionId] = {}
        self._lwd_last_engine = (
            _lwd_first_connection(connections, self._lwd_instance_id) - 1
        )
        """Dispatch order also handles the fallback when all probes fail."""
        # max_num_seqs is one cloud DP's seat count (the handshake rejects a
        # mismatch), so the edge serves that many per connection and this
        # product is the concurrency the deployment actually offers.
        lwd_logger.info(
            "[edge-sched] seats: %d per connection x %d connections = %d",
            self.max_num_running_reqs,
            len(connections),
            self.max_num_running_reqs * len(connections),
        )
        self._lwd_seat_cap = self.max_num_running_reqs
        self._lwd_resize_seat_pool()
        # Prefix caching: manager-level hits must stay off (the edge holds
        # no KV cache -- a hit would skip embedding blocks never written);
        # the config-level flag stays on so the engine still builds the
        # block hash chain for cloud-side hits.
        self.kv_cache_manager.enable_caching = False
        # c2e notify queue: appended by the control-plane IO thread with the
        # delivering link's dp_idx, consumed within a scheduling step to
        # produce an UNEMBED batch
        self.unembed_notify_queue: deque[tuple[LwdConnectionId, LwdC2eNotify]] = deque()
        # Settle causes, consumed by the dead-request strip classification:
        # how each request left the scheduler ("finish" / "abort" / "cancel"
        # / "stale" / "settle") + monotonic time for pruning. A stripped
        # trailing alignment row reads "finish"+acc==0 (expected once per
        # normal request); a post-break backlog row reads "abort"; anything
        # else at strip time is a liveness-misjudgment suspect.
        self._lwd_settle_cause: dict[str, tuple[str, float]] = {}
        # Per-model-family admission metadata: whole-prompt M-RoPE
        # positions for multimodal families. Computed once at admission from
        # the real prompt (only the edge holds it) and announced with the
        # request; reclaimed by the harvest reconciliation once the prompt
        # is fully sent.
        self.lwd_model_family: LwdModelFamily = lwd_select_model_family(
            self.vllm_config
        )
        # Chunk unit C = min(remaining, C): taken from the local
        # long_prefill_token_threshold (native truncation boundary,
        # naturally reproduced on both sides); when unset (<=0), falls back
        # to the aligned budget max_num_scheduled_tokens. The cloud does not
        # read this value; it overwrites per the in-batch max(items)
        threshold = self.scheduler_config.long_prefill_token_threshold
        self._lwd_chunk_unit: int = (
            threshold if threshold > 0 else self.max_num_scheduled_tokens
        )

    # ------------------------------------------------------------- routing

    def lwd_update_cloud_params(
        self, connection_id: LwdConnectionId, params: LwdCloudParamsNotify
    ) -> None:
        """Apply one cloud's HELLO parameters without mutating global config."""
        account = self._lwd_accounts[connection_id]
        account.prefix_use_eagle = params.prefix_use_eagle
        account.prefix_alignment_tokens = max(0, params.prefix_alignment_tokens)
        account.prefix_alignment_required = params.prefix_alignment_required

    def lwd_add_runtime_connection(self, connection_id: LwdConnectionId) -> None:
        """Seed a runtime-added connection's bookkeeping BEFORE its link
        opens: the cloud's limits can arrive on the IO thread within one
        hello-retry of registration and `lwd_update_cloud_params`
        subscripts these maps. Idempotent. The connection deliberately
        does NOT join the routing candidates — the admission gate keeps
        rejecting it until its data-plane link exists (a later phase),
        and routing an unservable connection is worse than refusing it."""
        if connection_id not in self._lwd_accounts:
            self._lwd_accounts[connection_id] = LwdCloudDpAccount(connection_id)
        self._lwd_aborted_req_ids.setdefault(connection_id, [])

    def lwd_update_silent_routes(self, silent: frozenset[LwdConnectionId]) -> None:
        """Engine thread: the liveness sweep's frozen verdict (a cloud DP
        went silent, or its heartbeat resumed). One atomic frozenset swap;
        routing reads it on the same thread."""
        self._lwd_silent_routes = silent

    def finish_requests(self, request_ids, finished_status) -> dict:
        """Mirror the cloud scheduler's abort-drop log: an ABORTED finish is
        the last silent killer of post-recovery requests (the frontend sees a
        bare "internal error"); this line names the victim set so the caller
        is identifiable from the timeline."""
        if finished_status is RequestStatus.FINISHED_ABORTED:
            import sys

            # caller attribution, three frames: abort_requests is itself an
            # intermediate -- the caller OF the caller names the killer
            # (retire sweep / membership release / containment / watchdog).
            caller = " <- ".join(
                sys._getframe(depth).f_code.co_name for depth in (1, 2, 3)
            )
            lwd_logger.error(
                "[edge-sched] requests finished ABORTED ids=%s caller=%s",
                list(request_ids),
                caller,
            )
        return super().finish_requests(request_ids, finished_status)

    def lwd_add_runtime_route(self, connection_id: LwdConnectionId) -> None:
        """Open a runtime connection for service: it joins the routing
        candidates (sorted, so the round-robin order stays stable).
        Idempotent. Legacy int-indexed send watermarks
        (`_lwd_connections[dp_idx]`) predate runtime additions and keep
        meaning link indices of the startup plan."""
        if connection_id in self._lwd_connections:
            return
        self._lwd_connections = tuple(sorted((*self._lwd_connections, connection_id)))
        self._lwd_resize_seat_pool()

    def lwd_begin_connection_release(
        self, connection_id: LwdConnectionId
    ) -> tuple[str, ...]:
        self._lwd_connections = tuple(
            candidate
            for candidate in self._lwd_connections
            if candidate != connection_id
        )
        self._lwd_resize_seat_pool()
        return tuple(
            sorted(
                request_id
                for request_id, route in self._lwd_route.items()
                if route == connection_id
            )
        )

    def lwd_connection_idle(self, connection_id: LwdConnectionId) -> bool:
        account = self._lwd_accounts.get(connection_id)
        if account is None:
            return True
        if connection_id in self._lwd_route.values() or account.pending_batches:
            return False
        if self._lwd_aborted_req_ids.get(connection_id):
            return False
        if any(route == connection_id for route, _ in self.unembed_notify_queue):
            return False
        return not any(
            output.lwd_batch.batch_meta.connection_id == connection_id
            for output in self._lwd_pending_refills
        )

    def lwd_finish_connection_release(self, connection_id: LwdConnectionId) -> None:
        if not self.lwd_connection_idle(connection_id):
            raise RuntimeError(f"[LWD] cannot remove active connection {connection_id}")
        self._lwd_accounts.pop(connection_id, None)
        self._lwd_aborted_req_ids.pop(connection_id, None)
        self._lwd_announced_refills = {
            key for key in self._lwd_announced_refills if key[0] != connection_id
        }

    def _lwd_dp_of(self, request_id: str) -> LwdConnectionId:
        """Routed dp_idx of an active request; unrouted ids are a bug."""
        return self._lwd_route[request_id]

    def _lwd_dp_of_settling(self, request_id: str) -> LwdConnectionId | None:
        """Routed dp_idx, None for a request that already left the books
        (a late result racing its own finish)."""
        return self._lwd_route.get(request_id)

    def _lwd_edge_id_of(self, request: Request) -> int | str:
        """Logical edge id owning the request. In static edge_share the shared
        edge engine serves every logical frontend, whose identity is the attach
        client_index; a standalone edge process owns exactly its instance_id,
        which is its name in dynamic membership."""
        if self._lwd_edge_share:
            return request.client_index
        return self._lwd_instance_id

    def lwd_select_probe_target(
        self, request: Request, hits: dict[LwdConnectionId, int]
    ) -> LwdConnectionId:
        """Select a probe winner without pinning or charging an account."""
        target, _ = self.lwd_plan_probe_activation(request, hits)
        return target

    def lwd_plan_probe_activation(
        self, request: Request, hits: dict[LwdConnectionId, int]
    ) -> tuple[LwdConnectionId, bool]:
        """Return the target and whether its activation consumes a tie turn."""
        edge_id = self._lwd_edge_id_of(request)
        candidates = {
            connection_id: self._lwd_accounts[connection_id]
            for connection_id in self._lwd_connections
            if connection_id.edge_id == edge_id
        }
        if hits:
            best_hit = max(hits.values())
            candidates = {
                connection_id: account
                for connection_id, account in candidates.items()
                if hits.get(connection_id) == best_hit
            }
            if len(candidates) > 1:
                order = _lwd_route_order(
                    self._lwd_connections,
                    edge_id,
                    self._lwd_last_tied_probe.get(edge_id),
                )
                return next(cid for cid in order if cid in candidates), True
        if not candidates:
            raise RuntimeError(f"[LWD] no probe target for edge_id={edge_id}")
        best = min(
            candidates.values(),
            key=lambda account: (
                (
                    self._lwd_connections.index(account.connection_id)
                    - self._lwd_last_engine
                    - 1
                )
                % len(self._lwd_connections),
            ),
        )
        return best.connection_id, False

    def lwd_record_probe_tie(self, target: LwdConnectionId) -> None:
        """Record a submitted activation on its logical edge."""
        self._lwd_last_tied_probe[target.edge_id] = target

    def _lwd_route_request(
        self,
        request_id: str,
        edge_id: int | str,
        preferred: LwdConnectionId | None = None,
        candidate_filter: Callable[[LwdConnectionId], bool] | None = None,
    ) -> LwdConnectionId:
        """Pick and pin the target connection for the requesting edge. Only
        connections originating at edge_id are candidates (the shared
        edge_share engine would otherwise balance every logical edge's
        request across every cloud); a healthy preferred route wins when
        supplied, otherwise ordered round-robin decides."""
        accounts = self._lwd_accounts
        candidates = {
            connection_id: accounts[connection_id]
            for connection_id in self._lwd_connections
            if connection_id.edge_id == edge_id
        }
        if not candidates:
            raise RuntimeError(
                f"[LWD] no cloud connection for edge_id={edge_id} "
                f"(request {request_id})"
            )
        # Liveness: a route the sweep declared silent is not a candidate —
        # round-robin must not keep sending requests to a dead cloud while
        # a sibling route is alive (partial silence: the gate admits, so
        # the dead cloud would otherwise eat every other request). Fail
        # open when every candidate is silent: the scan/static gate already
        # rejects the fully-silent case at admission, so this covers only the
        # admit/route race. On-demand activation rejects an unavailable
        # preferred route below after its recovery attempt.
        healthy = {
            connection_id: account
            for connection_id, account in candidates.items()
            if connection_id not in self._lwd_silent_routes
        }
        if healthy:
            candidates = healthy
        if candidate_filter is not None:
            candidates = {
                connection_id: account
                for connection_id, account in candidates.items()
                if candidate_filter(connection_id)
            }
            if not candidates:
                raise RuntimeError(
                    f"[LWD] no compatible cloud connection for edge_id={edge_id} "
                    f"(request {request_id})"
                )
        if (
            preferred is not None
            and preferred not in candidates
            and getattr(self, "_lwd_on_demand_membership", False)
        ):
            raise RuntimeError(
                f"[LWD] selected route {preferred} is unavailable for "
                f"request {request_id}"
            )
        if preferred is not None and preferred not in candidates:
            # The probe produced a preference the router cannot honor: the
            # connection is not a serviceable routing candidate (data-plane
            # build refused) or the liveness sweep declared it silent. The
            # request silently falls back — this log is the elastic
            # scale-out diagnosis cue.
            lwd_logger.error(
                "[LWD] preferred %s is not a routing candidate for "
                "edge_id=%s (request %s): candidates=%s silent=%s; "
                "falling back to score/round-robin",
                preferred,
                edge_id,
                request_id,
                [cid for cid in candidates],
                sorted(self._lwd_silent_routes),
            )
        if preferred is not None and preferred in candidates:
            best = candidates[preferred]
        elif preferred is None and self._lwd_last_routed is not None:
            # Several requests can arrive before the first EMBED dispatch.
            order = _lwd_route_order(
                self._lwd_connections, edge_id, self._lwd_last_routed.get(edge_id)
            )
            best = next(candidates[cid] for cid in order if cid in candidates)
            self._lwd_last_routed[edge_id] = best.connection_id
        elif len(candidates) == 1:
            best = next(iter(candidates.values()))
        else:
            best = min(
                candidates.values(),
                key=lambda account: (
                    (
                        self._lwd_connections.index(account.connection_id)
                        - self._lwd_last_engine
                        - 1
                    )
                    % len(self._lwd_connections),
                ),
            )
        connection_id = best.connection_id
        self._lwd_route[request_id] = connection_id
        lwd_logger.info(
            "[edge-route] req=%s edge=%s -> %s",
            request_id,
            edge_id,
            connection_id,
        )
        return connection_id

    def _lwd_account_of(self, request_id: str) -> LwdCloudDpAccount | None:
        dp_idx = self._lwd_dp_of_settling(request_id)
        if dp_idx is None:
            return None
        return self._lwd_accounts[dp_idx]

    # ------------------------------------------------------------- stepping

    def has_requests(self) -> bool:
        """Whether this step has anything to do; False parks the engine on
        its input queue.

        Keep stepping while any UP send still needs watermark settlement: a
        full pending gate stops new EMBED batches, but the empty UNEMBED
        step still executes the worker and harvests completed sends, and
        without that term the edge sleeps holding sends no later batch can
        clear.

        Every term is one an event can clear while parked: requests arrive
        on the input queue, and the control plane posts a WAKEUP for c2e,
        prefix-ready and refill notifies
        (`LwdEdgeEngineCore._lwd_dispatch_message`). A term no such event
        follows would park the edge for good -- which is why
        dispatchability asks for prefill work rather than for routed
        requests: a connection whose requests have all sent their prompts
        keeps the latter true in every decode steady state, and the edge
        then runs a worker round trip per step producing nothing, competing
        with the control-plane IO thread for the GIL.
        """
        return (
            bool(self.unembed_notify_queue)
            or bool(self._lwd_pending_refills)
            or (self.lwd_has_pending is not None and self.lwd_has_pending())
            or any(self._lwd_aborted_req_ids.values())
            or any(account.pending_chunks() for account in self._lwd_accounts.values())
            or self._lwd_embed_dispatchable()
        )

    def _lwd_schedule_step(self) -> SchedulerOutput:
        """Reserve queue capacity for UNEMBED, otherwise dispatch EMBED first."""
        if (
            self.unembed_notify_queue
            and self.lwd_embed_queue_has_capacity is not None
            and not self.lwd_embed_queue_has_capacity()
        ):
            return self._lwd_schedule_unembed()
        if self._lwd_pending_refills:
            return self._lwd_dispatch_refill(self._lwd_pending_refills.popleft())
        LwdControlDiag.edge_step_activity(
            len(self.running),
            sum(1 for _ in self._lwd_reqs_in_phase(LwdReqPhase.DECODE, self.running)),
        )
        out = self._lwd_schedule_embed()
        if out is not None:
            return out
        return self._lwd_schedule_unembed()

    def _lwd_servable_connection(self) -> tuple[int, LwdConnectionId] | None:
        """The connection this step would serve, with its rotation index.

        Pure by contract: the liveness predicate calls this on every step,
        so advancing the rotation anchor or logging a gate transition here
        would make a query indistinguishable from a dispatch -- the
        rotation would skip connections nobody served and the log would
        flip on every step. Both belong to the dispatching caller.
        """
        connections = self._lwd_connections
        for offset in range(len(connections)):
            index = (self._lwd_last_engine + 1 + offset) % len(connections)
            connection_id = connections[index]
            if not self._lwd_has_prefill_work(connection_id):
                continue
            if self._lwd_accounts[connection_id].is_gated(
                self._lwd_seat_cap,
                self._lwd_has_prefill_chunk_inflight(connection_id),
                num_running_reqs=self._lwd_running_on(connection_id),
            ):
                continue
            return index, connection_id
        return None

    def _lwd_take_servable_connection(self) -> LwdConnectionId | None:
        """`_lwd_servable_connection` for the step that actually serves it:
        advances the rotation anchor and reports the gate transitions."""
        servable = self._lwd_servable_connection()
        for connection_id, account in self._lwd_accounts.items():
            if self._lwd_has_prefill_work(connection_id):
                self._lwd_log_gate_transition(account)
        if servable is None:
            return None
        self._lwd_last_engine, connection_id = servable
        return connection_id

    def _lwd_log_gate_transition(self, account: LwdCloudDpAccount) -> None:
        held = account.pending_chunks() >= account.max_pending_chunks
        if held != account.gate_held:
            account.gate_held = held
            lwd_logger.info(
                "[edge-sched] prefill gate %s: %s pending_chunks=%d",
                "HOLD" if held else "OPEN",
                account.connection_id,
                account.pending_chunks(),
            )

    def _lwd_embed_dispatchable(self) -> bool:
        """EMBED dispatchability: some connection holds prefill work and
        passes its gate."""
        return self._lwd_servable_connection() is not None

    def _lwd_schedule_embed(self) -> SchedulerOutput | None:
        """Chunked batch + budget clamp + RangeNotify of one engine, then
        the EMBED batch (seqno bound to the notify). None when nothing is
        dispatchable.

        The batch is never dropped once scheduled: scheduling already
        advanced num_computed_tokens, so a dropped chunk would never be
        embedded and the next offset would not match the cloud. A notify
        that cannot be sent raises instead."""
        dp_idx = self._lwd_take_servable_connection()
        if dp_idx is None:
            self._lwd_log_embed_wedge()
            return self._lwd_schedule_abort_notice()
        out = self._lwd_schedule_batch(dp_idx)
        if not out.num_scheduled_tokens:
            return self._lwd_schedule_abort_notice()
        self._lwd_embed_wedge_steps = 0
        self.lwd_edge_notify_range(dp_idx, out)
        return out

    def _lwd_log_embed_wedge(self) -> None:
        """Wedge detector (error level, every 100th stuck step): waiting
        requests exist but no connection is servable -- the exact state that
        freezes post-recovery requests (no embed batch, no UP data, no READY,
        the client hangs forever). Dumps every gate the picker consults so
        the log names the blocking one by itself."""
        waiting = list(self.kv_holding_waiting) + list(self.waiting)
        if not waiting:
            self._lwd_embed_wedge_steps = 0
            return
        steps = getattr(self, "_lwd_embed_wedge_steps", 0) + 1
        self._lwd_embed_wedge_steps = steps
        if steps % 100:
            return
        unrouted = sum(
            1 for request in waiting if request.request_id not in self._lwd_route
        )
        gates = {
            str(connection_id): (
                account.pending_chunks(),
                account.max_pending_chunks,
                self._lwd_running_on(connection_id),
            )
            for connection_id, account in self._lwd_accounts.items()
        }
        lwd_logger.error(
            "[edge-sched] embed wedge: waiting=%d unrouted=%d silent=%s "
            "gates(conn:(pending,max,running))=%s",
            len(waiting),
            unrouted,
            sorted(self._lwd_silent_routes),
            gates,
        )

    def _lwd_schedule_abort_notice(self) -> SchedulerOutput | None:
        for dp_idx, request_ids in self._lwd_aborted_req_ids.items():
            if not request_ids:
                continue
            out = SchedulerOutput.make_empty()
            out.lwd_batch = LwdBatch(
                batch_type=LwdBatchType.LWD_EMBED,
                seqno=-1,
                batch_meta=LwdEmbedBatch(
                    aborted_req_ids=request_ids,
                    connection_id=dp_idx,
                ),
            )
            self._lwd_aborted_req_ids[dp_idx] = []
            return out
        return None

    def _lwd_schedule_unembed(self) -> SchedulerOutput:
        """Consume a c2e notify to produce an UNEMBED batch."""
        if not self.unembed_notify_queue:
            return SchedulerOutput.make_empty()
        dp_idx, notify = self.unembed_notify_queue.popleft()
        if (
            notify.hidden_num_elements > 0
            and notify.down_seqno >= 0
            and not self._lwd_notify_has_live_request(notify)
        ):
            # Every request of this step is already finished/aborted AND
            # it still carries hidden states: posting that DOWN receive
            # would block on data the cloud will never re-deliver (a dead
            # request's frames -- typically a pre-break C2E backlog
            # draining after recovery), cycling the dead-link breaker
            # every _EXPECTS_DEAD_S. Strip the request rows instead of
            # dropping the notify: the batch still runs the worker's
            # empty-rows early exit (no receive, no lm_head, UP watermarks
            # still advance) and delivery still settles the stale rows
            # through the normal machinery -- dropping the whole notify
            # (a previous attempt at this fix) also skipped those side
            # effects AND left a hole in the DOWN recv queue's strict
            # seqno FIFO, wedging the connection's next request behind it.
            # The skip below advances the FIFO past the dead seqno and
            # arms the wire-level discard recv, so a frame the cloud does
            # deliver still gets consumed and ACKed. warning level, NOT
            # error: the cloud sends a trailing zero-accept alignment row
            # (acc=0, fin=-1, hidden>0) after every normally-finished
            # request, and that row lands here exactly once per request --
            # an error-level line on every healthy request reads as a
            # fault. It is still visible under VLLM_LWD_LOG_LEVEL=warning
            # when debugging a break backlog.
            #
            # The log classifies WHY the rows are dead, from each request's
            # recorded settle cause (_lwd_settle_cause):
            #  * trailing alignment row -- the cloud sends one zero-accept
            #    row (acc=0, fin=-1, hidden>0) after every normally-finished
            #    request: "finish" causes + all-accepted==0. Expected once
            #    per healthy request -> info, silent by default.
            #  * dead-request steps -- "abort" causes (containment/membership
            #    aborts: the post-break backlog drain), or steps still racing
            #    a "finish" -> warning, visible when debugging.
            #  * anything else ("cancel"/"stale"/"settle"/unknown) at strip
            #    time means the liveness judgment's premise is suspect ->
            #    error, default-visible alarm.
            now = time.monotonic()
            if len(self._lwd_settle_cause) > 256:
                self._lwd_settle_cause = {
                    rid: rec
                    for rid, rec in self._lwd_settle_cause.items()
                    if now - rec[1] < 600.0
                }
            causes = {
                self._lwd_settle_cause.get(rid, ("unknown", 0.0))[0]
                for rid in notify.req_ids
            }
            accepted_total = sum(notify.num_accepted_tokens)
            if causes == {"finish"} and accepted_total == 0:
                lwd_logger.info(
                    "[edge] strip trailing alignment row (request "
                    "finished normally): dp=%s seqno=%s reqs=%s",
                    dp_idx,
                    notify.down_seqno,
                    notify.req_ids,
                )
            elif causes <= {"finish", "abort"}:
                lwd_logger.warning(
                    "[edge] strip dead-request step (post-break backlog "
                    "or racing finish; causes=%s): dp=%s seqno=%s reqs=%s "
                    "accepted=%d",
                    sorted(causes),
                    dp_idx,
                    notify.down_seqno,
                    notify.req_ids,
                    accepted_total,
                )
            else:
                lwd_logger.error(
                    "[edge] strip rows with unexpected settle causes "
                    "(possible liveness misjudgment; causes=%s): dp=%s "
                    "seqno=%s reqs=%s accepted=%d",
                    sorted(causes),
                    dp_idx,
                    notify.down_seqno,
                    notify.req_ids,
                    accepted_total,
                )
            self._lwd_skip_down_seqno(dp_idx, notify)
            out = lwd_build_unembed_batch(dp_idx, notify)
            out.lwd_batch.batch_meta.req_ids = []
            out.lwd_batch.batch_meta.num_accept_tokens = []
            return out
        return lwd_build_unembed_batch(dp_idx, notify)

    def _lwd_skip_down_seqno(
        self, connection_id: LwdConnectionId, notify: LwdC2eNotify
    ) -> None:
        """Advance the DOWN recv FIFO past a dead request's seqno."""
        from vllm.distributed.lwd.lwd_data_plane import lwd_get_data_plane
        from vllm.distributed.lwd.lwd_types import LwdChannelType

        try:
            lwd_get_data_plane().skip_seqno(
                LwdChannelType.DOWN,
                notify.down_seqno,
                connection_id,
                op="recv",
            )
        except Exception:
            # The plane may not be initialized (no host comm): nothing to
            # advance, and the batch strip above already prevented the
            # never-filling receive.
            lwd_logger.exception(
                "[edge] skip_seqno failed for dead DOWN step seqno=%s",
                notify.down_seqno,
            )

    def _lwd_notify_has_live_request(self, notify: LwdC2eNotify) -> bool:
        """A step whose requests this edge already aborted must not post a
        DOWN receive: the cloud's hidden states for a dead request never
        arrive, and the receive would cycle the dead-link breaker forever.
        Delivery for dead rows is idempotently dropped anyway, so
        stripping the batch's rows loses nothing. Liveness is two-keyed,
        and ``_lwd_route`` (admitted, not yet settled) comes FIRST: it
        covers requests announced to the cloud but not yet in
        ``self.requests`` (prefix-control waiters between admit and
        READY); judging those by ``self.requests`` alone stripped a LIVE
        request's receive and wedged it forever."""
        for request_id in notify.req_ids:
            if request_id in self._lwd_route:
                return True
            request = self.requests.get(request_id)
            if request is not None and not request.is_finished():
                return True
        return False

    def update_from_output(self, scheduler_output, model_runner_output):
        """LWD harvest (the return value is the engine step output; none of
        it goes through native bookkeeping): EMBED batches register
        execution progress (finished ones stay in running and transition to
        decode phase); UNEMBED batches deliver per request via the
        worker-filled req_ids x sampled_token_ids; placeholder batches
        without lwd_batch (the underlying layer returns None on normal
        completion, replaced by the engine proxy with a placeholder) only
        consume send watermarks."""
        watermarks = getattr(model_runner_output, "lwd_up_send_watermarks", {})
        for connection_id, watermark in watermarks.items():
            account = self._lwd_accounts.get(connection_id)
            if account is None:
                continue
            account.note_send_watermark(watermark)
            self._lwd_announced_refills = {
                key
                for key in getattr(self, "_lwd_announced_refills", set())
                if key[0] != connection_id or key[1] > watermark
            }
        batch = getattr(scheduler_output, "lwd_batch", None)
        outputs: dict[int, list[EngineCoreOutput]] = {}
        finished: dict[int, set[str]] = {}
        if batch is not None and batch.batch_type == LwdBatchType.LWD_UNEMBED:
            notify = scheduler_output.lwd_c2e_notify[0]
            req_ids = getattr(model_runner_output, "req_ids", None) or ()
            sampled = (
                dict(zip(req_ids, model_runner_output.sampled_token_ids))
                if req_ids
                else {}
            )
            sampled, replay_errors, replayed = self._lwd_replay_tokens(notify, sampled)
            outputs, finished = self._lwd_deliver_unembed(
                notify,
                sampled,
                replay_errors=replay_errors,
                replayed_request_ids=replayed,
            )
        # EMBED batches have no local accounting: progress was advanced
        # optimistically during scheduling.
        self._lwd_release_expired_admission_metadata()
        if not outputs:
            return {}
        return {
            client_index: EngineCoreOutputs(
                outputs=outs,
                finished_requests=finished.get(client_index) or None,
            )
            for client_index, outs in outputs.items()
        }

    @staticmethod
    def _lwd_row_disposition(accepted: int, has_tokens: bool, finished: bool) -> str:
        """Per-row delivery disposition (pad-and-skip, ported from the mm
        branch 7ff2ddc3e):

        - "skip": zero-accepted live row (accepted=0 and not finished) -- in
          a mixed step, prefill requests occupy only reserved slots in the
          sampling layout (Ascend MTP sampling only fills rows the draft
          participated in), so the collector computes accepted=0 via
          (sampled != -1).sum(). Such rows are protocol artifacts of the
          mixed step; they are kept in the notify only for DOWN tensor
          alignment: no delivery, no ERROR, no first-token marking (before
          the fix this form used to kill requests as ERROR);
        - "error": declares accepted>0 yet has no token = a real unembed
          failure; ERROR takes precedence over the cloud finish code
          (original semantics preserved);
        - "deliver": everything else (including zero-accepted closing rows
          that carry a finish code -- the termination signal must be passed
          through; swallowing it would lose the completion)."""
        if accepted == 0 and not finished:
            return "skip"
        if not has_tokens and not finished:
            return "error"
        return "deliver"

    def _lwd_replay_tokens(
        self, notify: LwdC2eNotify, sampled_token_map: dict[str, list[int]]
    ) -> tuple[dict[str, list[int]], dict[str, RequestError], set[str]]:
        recovered = {
            request_id: list(sampled_token_map.get(request_id, []))
            for request_id in notify.req_ids
        }
        errors: dict[str, RequestError] = {}
        replayed_request_ids: set[str] = set()
        for index, request_id in enumerate(notify.req_ids):
            request = self.requests.get(request_id)
            if request is None or request.is_finished():
                continue
            if notify.prefix_nonces and notify.prefix_nonces[index] != getattr(
                request, "lwd_prefix_nonce", 0
            ):
                continue
            raw_tokens = recovered[request_id]
            codes = notify.top_id_ths[index]
            structured = request.structured_output_request
            if structured is None or not structured.uses_remote_grammar:
                if any(code < 0 for code in codes):
                    errors[request_id] = RequestError(
                        code="replay_error",
                        message="plain request received an allowed-token ordinal",
                    )
                    recovered[request_id] = []
                continue
            replayed_request_ids.add(request_id)
            accepted = (
                notify.num_accepted_tokens[index]
                if notify.num_accepted_tokens
                else None
            )
            try:
                codes = align_replay_codes(codes, len(raw_tokens), accepted)
            except LwdMixedReplayError as exc:
                lwd_logger.error(
                    "[edge-replay] count mismatch req=%s raw=%d codes=%d accepted=%s",
                    request_id,
                    len(raw_tokens),
                    len(codes),
                    accepted,
                )
                errors[request_id] = RequestError(
                    code="replay_error",
                    message=str(exc),
                )
                recovered[request_id] = []
                continue
            tokens: list[int] = []
            for raw_token_id, replay_code in zip(raw_tokens, codes):
                if raw_token_id == -1 and replay_code >= 0 and tokens:
                    continue
                appended = False
                try:
                    token_id = self.structured_output_manager.replay_token(
                        request, raw_token_id, replay_code
                    )
                    request.append_output_token_ids(token_id)
                    appended = True
                    if not self.structured_output_manager.accept_tokens(
                        request, [token_id]
                    ):
                        raise ValueError(
                            "request-local grammar rejected replayed token"
                        )
                except Exception as exc:
                    if appended:
                        request._output_token_ids.pop()
                        request._all_token_ids.pop()
                    lwd_logger.error(
                        "[edge-replay] failed req=%s code=%d: %s",
                        request_id,
                        replay_code,
                        exc,
                    )
                    errors[request_id] = RequestError(
                        code="replay_error", message=str(exc)
                    )
                    break
                tokens.append(token_id)
            recovered[request_id] = tokens
        return recovered, errors, replayed_request_ids

    def _lwd_deliver_unembed(
        self,
        notify: LwdC2eNotify,
        sampled_token_map: dict[str, list[int]],
        *,
        replay_errors: dict[str, RequestError] | None = None,
        replayed_request_ids: set[str] | None = None,
    ) -> tuple[dict[int, list[EngineCoreOutput]], dict[int, set[str]]]:
        """Per-request delivery: row disposition goes through
        _lwd_row_disposition (zero-accepted live rows are skipped; ERROR
        only when accepted>0 yet token missing); late results not in
        awaiting are idempotently dropped.

        Results are grouped by ``request.client_index`` so each logical edge
        receives only its own outputs (edge0->client 0, edge2->client 2)."""
        outputs: dict[int, list[EngineCoreOutput]] = {}
        finished: dict[int, set[str]] = {}
        # accepted is position-aligned with rows (same contract as
        # lwd_build_unembed_batch)
        accepts = notify.num_accepted_tokens
        prefix_nonces = notify.prefix_nonces
        if prefix_nonces and len(prefix_nonces) != len(notify.req_ids):
            raise RuntimeError("[LWD] C2E prefix_nonces is not aligned with req_ids")
        for index, request_id in enumerate(notify.req_ids):
            if prefix_nonces:
                request = self.requests.get(request_id)
                current_nonce = getattr(request, "lwd_prefix_nonce", 0)
                if request is None or prefix_nonces[index] != current_nonce:
                    lwd_logger.warning(
                        "[edge-deliver] drop stale generation req=%s nonce=%d "
                        "current=%d",
                        request_id,
                        prefix_nonces[index],
                        current_nonce,
                    )
                    continue
            finish_reason = self._lwd_finish_code(notify, index)
            replay_error = (replay_errors or {}).get(request_id)
            if replay_error is not None:
                finish_reason = FinishReason.ERROR
            finished_now = finish_reason is not None
            sampled_token_ids = list(sampled_token_map.get(request_id, []))
            accepted = accepts[index]
            disposition = self._lwd_row_disposition(
                accepted, bool(sampled_token_ids), finished_now
            )
            if disposition == "skip":
                # Zero-accepted live row: no delivery, no empty output, and
                # no needless debug-tax logging
                continue
            LwdControlDiag.edge_tokens_delivered(
                request_id,
                sampled_token_ids,
                finish_reason,
                self.vllm_config,
            )
            if disposition == "error":
                # [Lwd][eos-trace] point B: leave a trace for kill rows;
                # pair by down_seqno with A (cloud zero-accepted row) / C
                # (worker missing row) to settle the root cause
                LwdControlDiag.trace_edge_kill_row(
                    seqno=notify.down_seqno,
                    rid=request_id,
                    accepted=accepted,
                    finish_code=(
                        notify.finish_reasons[index] if notify.finish_reasons else -1
                    ),
                    batch_rows=len(notify.req_ids),
                    sampled_rows=len(sampled_token_map),
                )
                finish_reason = FinishReason.ERROR
                finished_now = True
            if not self.lwd_edge_deliver_tokens(
                request_id, sampled_token_ids, finished=finished_now
            ):
                lwd_logger.warning(
                    "[edge-deliver] drop stale cloud payload for %s (not awaiting)",
                    request_id,
                )
                continue
            request = self.requests[request_id]
            client_index = getattr(request, "client_index", 0)
            if sampled_token_ids:
                if (
                    replayed_request_ids is None
                    or request_id not in replayed_request_ids
                ):
                    request.append_output_token_ids(sampled_token_ids)
                if self.lwd_on_tokens is not None:
                    self.lwd_on_tokens(request)
            if finished_now and self.lwd_on_finish is not None:
                self.lwd_on_finish(request)
            # Settling drops the recorded prefix hit, so take the one-shot
            # stats before a request whose first output also finishes is
            # settled below.
            prefill_stats = self._lwd_take_prefill_stats(request)
            if finished_now:
                # The ground truth of the cloud's stop decision lands here:
                # native finish settles the account (KV/cache release and
                # the finished_req_ids handover all go through the native
                # path). Settle the books BEFORE finish_requests: the
                # native path removes the request, after which the engine's
                # route entry and pending state would have no owner left
                # to clean them -- a leak would hold the gate forever
                # (both sides then idle: the edge gates every engine, the
                # cloud has no work).
                self._lwd_settle_request(request_id, cause="finish")
                assert finish_reason is not None
                self.finish_requests(
                    [request_id],
                    _LWD_FINISH_STATUS.get(
                        finish_reason, RequestStatus.FINISHED_STOPPED
                    ),
                )
            c2e_error = replay_error or self._lwd_c2e_request_error(
                notify, index, finish_reason
            )
            if finish_reason is FinishReason.ERROR:
                # error level: the cloud's kill decision for this request;
                # without it the cloud-side abort reason is invisible.
                lwd_logger.error(
                    "[edge] cloud finished request with ERROR req=%s "
                    "detail=%r",
                    request_id,
                    c2e_error,
                )
            outputs.setdefault(client_index, []).append(
                EngineCoreOutput(
                    request_id,
                    sampled_token_ids,
                    finish_reason=finish_reason,
                    prefill_stats=prefill_stats,
                    error=c2e_error,
                )
            )
            if finished_now:
                finished.setdefault(client_index, set()).add(request_id)
        return outputs, finished

    @staticmethod
    def _lwd_finish_code(notify: LwdC2eNotify, index: int) -> FinishReason | None:
        """Per-request finish code: sentinel = not finished (None);
        position-aligned with req_ids, a mismatch raises IndexError
        fail-fast."""
        code = notify.finish_reasons[index]
        return None if code == LWD_NOT_FINISHED else FinishReason(code)

    @staticmethod
    def _lwd_c2e_request_error(
        notify: LwdC2eNotify, index: int, finish_reason: FinishReason | None
    ) -> RequestError | None:
        """The cloud's error detail for an ERROR-finished row, or None.

        Cancellations (ABORT) carry no error by contract; every other finish
        without a detail stays a plain finish so the client sees exactly
        what the cloud decided.
        """
        if finish_reason != FinishReason.ERROR or not notify.error_codes:
            return None
        if index >= len(notify.error_codes) or not notify.error_codes[index]:
            return None
        message = (
            notify.error_messages[index] if index < len(notify.error_messages) else ""
        )
        return RequestError(code=notify.error_codes[index], message=message)

    @staticmethod
    def _lwd_grammar_ready(request: Request) -> bool:
        """Keep grammar-compiling requests out of the native visible set."""
        if request.status != RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            return True
        structured = request.structured_output_request
        if structured is None:
            return False
        if structured.uses_remote_grammar:
            return structured.is_grammar_ready
        return bool(structured.grammar)

    def _lwd_pick_prefill_batch(
        self, dp_idx: LwdConnectionId
    ) -> tuple[list[str], dict[str, int]]:
        """Pick routed candidates within the native token and seat budgets."""
        account = self._lwd_accounts[dp_idx]
        # Seats are per connection: new starts draw only on this
        # connection's free seats, so a sibling cloud at full occupancy
        # does not block admission here (the gate bills the same way
        # through _lwd_running_on; waiting requests never reserve seats).
        free_seq = self._lwd_seat_cap - self._lwd_running_on(dp_idx)
        # Resume candidates take only the prefill phase (decode-phase
        # residents have remaining=0, which the picker would skip anyway;
        # after the filter, a non-empty candidate list is itself the resume
        # criterion). Batch engine uniformity: only requests routed to
        # dp_idx enter -- one RangeNotify, one seqno, one UP channel.
        running = [
            LwdPrefillCandidate(
                r.request_id, r.num_prompt_tokens, r.num_computed_tokens
            )
            for r in self._lwd_reqs_in_phase(LwdReqPhase.PREFILL, self.running)
            if self._lwd_dp_of(r.request_id) == dp_idx
        ]
        waiting = [
            LwdPrefillCandidate(
                r.request_id, r.num_prompt_tokens, r.num_computed_tokens
            )
            for r in [*self.kv_holding_waiting, *self.waiting]
            if self._lwd_dp_of(r.request_id) == dp_idx
            and lwd_grammar_ready(
                r, RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
            )
        ]
        req_ids, expected = lwd_pick_prefill_batch(
            running,
            waiting,
            cap=self.max_num_scheduled_tokens,
            free_seq=free_seq,
            chunk_unit=(
                account.prefix_alignment_tokens
                if account.prefix_alignment_required
                and account.prefix_alignment_tokens > 0
                else self._lwd_chunk_unit
            ),
        )
        return req_ids, expected

    def _lwd_schedule_batch(self, dp_idx: LwdConnectionId) -> SchedulerOutput:
        """Chunk batch assembly: the picker selects the batch of one engine,
        scheduled via the base-class visible-set mechanism and native budget.

        Only this connection's hidden requests are charged against the seat
        budget; the siblings' seats belong to other cloud DPs."""
        req_ids, _expected = self._lwd_pick_prefill_batch(dp_idx)
        picked = set(req_ids)
        hidden_seats = sum(
            1
            for request in self.running
            if request.request_id not in picked
            and self._lwd_route.get(request.request_id) == dp_idx
        )
        return self._lwd_schedule(req_ids, hidden_seats=hidden_seats)

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int], list[int]]:
        """Edge-side passthrough: encoder execution and caching are managed
        by the worker itself; native rollback would break the chunk
        contract, so nothing is scheduled, consumed, or rolled back."""
        return [], num_new_tokens, encoder_compute_budget, [], []

    def _lwd_resize_seat_pool(self) -> None:
        """Set the native running ceiling to one connection's seats times
        the connections this edge serves.

        The native admission ceiling (the waiting queue and the
        post-schedule assert) must cover what the per-connection gate may
        legally admit; billing stays per connection (``is_gated`` and the
        picker's ``free_seq`` bill ``_lwd_running_on`` against one
        connection's cap), so an edge serving several cloud DPs runs at
        the fleet's concurrency instead of one DP's.
        """
        self.max_num_running_reqs = self._lwd_seat_cap * len(self._lwd_connections)

    def _lwd_running_on(self, dp_idx: LwdConnectionId) -> int:
        """Native running requests routed to one connection.

        The seat unit is one cloud DP, not the whole edge: each connection
        serves a cloud DP with its own `max_num_seqs`, and the handshake
        makes the edge's value that single DP's. Counting the whole running
        queue would stop admission once the fleet total reached one DP's
        cap, running an N-DP cloud at 1/N of its concurrency.
        """
        return sum(
            1
            for request in self.running
            if self._lwd_route.get(request.request_id) == dp_idx
        )

    def _lwd_has_prefill_work(self, dp_idx: LwdConnectionId) -> bool:
        """Whether this connection holds prefill the picker could batch.

        Same two sources as `_lwd_pick_prefill_batch`: a resume still in
        running, or a queued request routed here. A routed request that
        already sent its whole prompt is not edge work -- only the cloud
        advances it -- so a connection holding nothing else is the normal
        decode steady state, and stepping for it produces nothing.
        """
        if self._lwd_has_prefill_chunk_inflight(dp_idx):
            return True
        return any(
            self._lwd_route.get(request.request_id) == dp_idx
            for queue in (self.kv_holding_waiting, self.waiting)
            for request in queue
        )

    def _lwd_has_prefill_chunk_inflight(self, dp_idx: LwdConnectionId) -> bool:
        """Whether dp_idx has an embed request not fully sent; same
        criterion as the picker resume branch -- the two must stay
        consistent (the gate lets a resume finish before new work)."""
        return any(
            req.num_computed_tokens < req.num_prompt_tokens
            and self._lwd_route.get(req.request_id) == dp_idx
            for req in self.running
            if not req.is_finished()
        )

    def lwd_edge_request_active(self, request_id: str) -> bool:
        if request_id in self._lwd_route or request_id in self.requests:
            return True
        announced: set[tuple[LwdConnectionId, int]] = getattr(
            self, "_lwd_announced_refills", set()
        )
        return any(
            (account.connection_id, seqno) in announced and request_id in request_ids
            for account in self._lwd_accounts.values()
            for seqno, request_ids in account.pending_batches.items()
        )

    def lwd_admit_request(
        self,
        request: Request,
        preferred: LwdConnectionId | None = None,
        candidate_filter: Callable[[LwdConnectionId], bool] | None = None,
    ) -> LwdConnectionId:
        """Scheduler-local half of request admission: mode boundary
        validation, model-family metadata precomputation and routing.
        Returns the routed dp_idx; the cloud announcement and enqueueing
        belong to the engine's add_request; abort_immediately goes through
        the native engine path (the ledger is pruned in the abort_requests
        override)."""
        self._lwd_validate_request(request)
        self.lwd_model_family.admit(request)
        return self._lwd_route_request(
            request.request_id,
            self._lwd_edge_id_of(request),
            preferred,
            candidate_filter,
        )

    def lwd_edge_prefix_ready(
        self, request: Request, hit_tokens: int, replay_start: int = -1
    ) -> bool:
        hash_block_size = self._lwd_prefix_hash_block_size
        start = hit_tokens if replay_start < 0 else replay_start
        valid = 0 <= start <= hit_tokens < request.num_prompt_tokens and (
            hash_block_size <= 0 or hit_tokens % hash_block_size == 0
        )
        if not valid:
            lwd_logger.error(
                "[prefix] invalid READY hit req=%s hit=%d replay_start=%d",
                request.request_id,
                hit_tokens,
                replay_start,
            )
            request.num_computed_tokens = 0
            return False
        request.num_computed_tokens = start
        if 0 <= replay_start < hit_tokens:
            request.replay_start = replay_start
        self.lwd_edge_record_prefix_hit(request, hit_tokens)
        return True

    def lwd_edge_record_prefix_hit(self, request: Request, hit_tokens: int) -> None:
        """Record a cloud-reserved prefix hit for the usage counters.

        The edge owns no KV cache, so the API server reports cached_tokens=0
        unless the reservation is surfaced here. The record is consumed by
        the request's first delivered output (see _lwd_take_prefill_stats).
        """
        if hit_tokens > 0:
            self._lwd_prefix_hits[request.request_id] = hit_tokens

    def lwd_edge_settle_prefix_hit(self, request: Request, hit_tokens: int) -> bool:
        """Overwrite a recorded hit with the cloud's authoritative value.

        A speculative request records its probe hit at admission and the
        cloud confirms it with READY. The record is consumed by the first
        delivered output, and the output processor reads prefill_stats on
        that output only, so a READY that lands later cannot reach the
        client: report it instead of recording it.

        An out-of-range hit keeps the probe hit: PrefillStats asserts
        cached <= prompt, so a bogus cloud value must not reach the first
        output's stats.
        """
        if request.request_id not in self._lwd_prefix_hits:
            return False
        if not 0 <= hit_tokens < request.num_prompt_tokens:
            lwd_logger.warning(
                "[prefix] READY hit %d out of range for req=%s (prompt=%d); "
                "keeping the probe hit",
                hit_tokens,
                request.request_id,
                request.num_prompt_tokens,
            )
            return True
        self._lwd_prefix_hits[request.request_id] = hit_tokens
        return True

    def lwd_edge_cancel_admission(self, request_id: str) -> None:
        self._lwd_settle_request(request_id, cause="cancel")
        self.lwd_model_family.release(request_id)

    def lwd_mrope_positions(self, request_id: str) -> bytes:
        """Return full-prompt positions for the engine's RequestNotify."""
        return self.lwd_model_family.prompt_mrope_positions(request_id) or b""

    def lwd_edge_notify_range(
        self, dp_idx: LwdConnectionId, scheduler_output: SchedulerOutput
    ) -> None:
        """Send one batch RangeNotify of dp_idx and attach the EMBED batch;
        a seqno of that engine is only taken by a notify that was sent."""
        built = self._lwd_build_range_items(scheduler_output.num_scheduled_tokens)
        if built is None:
            return
        items, req_ids, token_slices, prompt_offsets, has_mrope = built
        account = self._lwd_accounts[dp_idx]
        seqno = account.take_seqno()
        assert self.lwd_send_to_cloud is not None, "cloud not connected"
        lwd_logger.info(
            "[edge] range announced %s seqno=%d reqs=%d tokens=%d",
            dp_idx,
            seqno,
            len(items),
            sum(i.num_tokens for i in items),
        )
        owner_epoch = (
            getattr(self.requests.get(items[0].request_id), "lwd_link_epoch", 0)
            if items
            else 0
        )
        self.lwd_send_to_cloud(
            dp_idx,
            LwdRangeNotify(seqno=seqno, items=items, owner_epoch=owner_epoch),
        )
        for request_id in req_ids:
            request = self.requests.get(request_id)
            if request is None:
                continue
            if not getattr(request, "lwd_first_range_announced", False):
                request.lwd_first_range_announced = True
                # A refill held back until this first range can go out now.
                self._lwd_flush_deferred_refill(request)
        account.register_batch(seqno, set(req_ids))
        # On successful send, assemble the EMBED batch and attach it to SO:
        # seqno is the pairing key of the data-plane tensor sent to the
        # cloud (same value as registered by the cloud-side RangeNotify);
        # the embed payload is this batch's per-request token slices (the
        # edge worker flattens them in req_ids order).
        aborted_req_ids = self._lwd_aborted_req_ids[dp_idx]
        scheduler_output.lwd_batch = LwdBatch(
            batch_type=LwdBatchType.LWD_EMBED,
            seqno=seqno,
            batch_meta=LwdEmbedBatch(
                req_ids=req_ids,
                token_ids=token_slices,
                prompt_offsets=prompt_offsets,
                has_mrope=has_mrope,
                connection_id=dp_idx,
                aborted_req_ids=aborted_req_ids,
            ),
        )
        self._lwd_aborted_req_ids[dp_idx] = []

    def lwd_edge_defer_refill(self, notify: LwdRefillNotify) -> None:
        """Hold a refill until the request's first RangeNotify is out (the
        cloud stager seeds its stage floor from that first chunk)."""
        self._lwd_deferred_refills = getattr(self, "_lwd_deferred_refills", {})
        self._lwd_deferred_refills[notify.request_id] = notify

    def _lwd_flush_deferred_refill(self, request: Request) -> None:
        deferred = getattr(self, "_lwd_deferred_refills", None)
        if not deferred:
            return
        notify = deferred.pop(request.request_id, None)
        if notify is None:
            return
        outputs = self.lwd_edge_build_refill(notify)
        if outputs is None:
            lwd_logger.error(
                "[edge-refill] deferred req=%s cannot be served", request.request_id
            )
            if self.lwd_refill_abort is None:
                raise RuntimeError(
                    f"[LWD] refill abort channel is not wired for {request.request_id}"
                )
            self.lwd_refill_abort(request.request_id)
            return
        self.lwd_edge_queue_refill(outputs)

    def lwd_edge_build_refill(
        self, notify: LwdRefillNotify
    ) -> list[SchedulerOutput] | None:
        request_id = notify.request_id
        request = self.requests.get(request_id)
        dp_idx = self._lwd_dp_of_settling(request_id)
        if request is None or dp_idx is None:
            return []
        prefix_nonce = getattr(request, "lwd_prefix_nonce", 0)
        if notify.prefix_nonce != prefix_nonce:
            lwd_logger.warning(
                "[edge-refill] stale req=%s nonce=%d ignored: current=%d",
                request_id,
                notify.prefix_nonce,
                prefix_nonce,
            )
            return []
        if request.prompt_token_ids is None:
            return None
        start, end = notify.start_row, notify.end_row
        if not 0 <= start < end <= request.num_prompt_tokens:
            return None
        chunk_size = min(
            self._lwd_chunk_unit, self.scheduler_config.max_num_batched_tokens
        )
        if chunk_size <= 0:
            return None

        outputs: list[SchedulerOutput] = []
        for chunk_start in range(start, end, chunk_size):
            chunk_end = min(chunk_start + chunk_size, end)
            scheduler_output = SchedulerOutput.make_empty()
            if request.mm_features:
                scheduler_output.scheduled_new_reqs = [
                    NewRequestData(
                        req_id=request_id,
                        prompt_token_ids=None,
                        mm_features=list(request.mm_features),
                        sampling_params=None,
                        pooling_params=None,
                        block_ids=tuple(),
                        num_computed_tokens=chunk_start,
                        lora_request=None,
                        lwd_mrope_positions=self.lwd_mrope_positions(request_id),
                    )
                ]
            batch_meta = LwdEmbedBatch(
                req_ids=[request_id],
                token_ids=[list(request.prompt_token_ids[chunk_start:chunk_end])],
                prompt_offsets=[chunk_start],
                has_mrope=[False],
                connection_id=dp_idx,
            )
            batch_meta.is_refill = True
            batch_meta.lwd_prefix_nonce = prefix_nonce
            scheduler_output.lwd_batch = LwdBatch(
                batch_type=LwdBatchType.LWD_EMBED,
                seqno=-1,
                batch_meta=batch_meta,
            )
            outputs.append(scheduler_output)
        return outputs

    def lwd_edge_queue_refill(self, outputs: list[SchedulerOutput]) -> None:
        self._lwd_pending_refills.extend(outputs)

    def _lwd_dispatch_refill(
        self, scheduler_output: SchedulerOutput
    ) -> SchedulerOutput:
        batch = scheduler_output.lwd_batch
        assert batch is not None and batch.batch_meta is not None
        meta = batch.batch_meta
        request_id = meta.req_ids[0]
        connection = meta.connection_id
        request = self.requests.get(request_id)
        prefix_nonce = getattr(meta, "lwd_prefix_nonce", 0)
        if (
            request is None
            or getattr(request, "lwd_prefix_nonce", 0) != prefix_nonce
            or self._lwd_dp_of_settling(request_id) != connection
        ):
            lwd_logger.warning(
                "[edge-refill] drop stale queued chunk req=%s nonce=%d",
                request_id,
                prefix_nonce,
            )
            return SchedulerOutput.make_empty()

        start = meta.prompt_offsets[0]
        item = LwdRangeItem(
            request_id=request_id,
            offset=start,
            num_tokens=len(meta.token_ids[0]),
            is_refill=True,
            prefix_nonce=prefix_nonce,
            prompt_len=request.num_prompt_tokens,
        )
        account = self._lwd_accounts[connection]
        seqno = account.seqno
        assert self.lwd_send_to_cloud is not None, "cloud not connected"
        try:
            self.lwd_send_to_cloud(
                connection,
                LwdRangeNotify(
                    seqno=seqno,
                    items=[item],
                    owner_epoch=getattr(request, "lwd_link_epoch", 0),
                ),
            )
        except Exception:
            lwd_logger.exception("[edge-refill] send failed req=%s", request_id)
            if self.lwd_refill_abort is None:
                raise
            self.lwd_refill_abort(request_id)
            return SchedulerOutput.make_empty()
        account.take_seqno()
        account.register_batch(seqno, {request_id})
        self._lwd_announced_refills.add((connection, seqno))
        batch.seqno = seqno
        return scheduler_output

    def _lwd_build_range_items(
        self, scheduled: dict[str, int]
    ) -> (
        tuple[list[LwdRangeItem], list[str], list[list[int]], list[int], list[bool]]
        | None
    ):
        """Assemble per-request RangeItems and EMBED payload slices.
        Returns None when there are no entries."""
        items: list[LwdRangeItem] = []
        req_ids: list[str] = []
        token_slices: list[list[int]] = []
        prompt_offsets: list[int] = []
        has_mrope: list[bool] = []
        for request_id, num_tokens in scheduled.items():
            request = self.requests.get(request_id)
            if request is None:
                continue
            # _update_after_schedule already advanced num_computed
            # optimistically; the start offset must step back by this
            # step's amount
            offset = request.num_computed_tokens - num_tokens
            req_has_mrope = self.lwd_model_family.has_mrope_positions(request_id)
            items.append(
                LwdRangeItem(
                    request_id=request_id,
                    offset=offset,
                    num_tokens=num_tokens,
                    prefix_nonce=getattr(request, "lwd_prefix_nonce", 0),
                    extra=LwdExtra(has_mrope=req_has_mrope),
                    prompt_len=request.num_prompt_tokens,
                )
            )
            req_ids.append(request_id)
            token_slices.append(
                list(request.prompt_token_ids[offset : offset + num_tokens])
            )
            prompt_offsets.append(offset)
            has_mrope.append(req_has_mrope)
        return (
            (items, req_ids, token_slices, prompt_offsets, has_mrope) if items else None
        )

    def lwd_edge_abort(
        self, request_ids: list[str]
    ) -> list[tuple[LwdConnectionId, str]]:
        """Settle aborted requests and return their original DP routes."""
        aborted = set(request_ids)
        self._lwd_pending_refills = deque(
            output
            for output in getattr(self, "_lwd_pending_refills", ())
            if not aborted.intersection(output.lwd_batch.batch_meta.req_ids)
        )
        deferred = getattr(self, "_lwd_deferred_refills", None)
        if deferred:
            for request_id in aborted:
                deferred.pop(request_id, None)
        routed_aborts = []
        for request_id in request_ids:
            dp_idx = self._lwd_dp_of_settling(request_id)
            if dp_idx is not None:
                routed_aborts.append((dp_idx, request_id))
                self._lwd_aborted_req_ids[dp_idx].append(request_id)
            self.lwd_model_family.release(request_id)
            self._lwd_settle_request(request_id, cause="abort")
        return routed_aborts

    def lwd_edge_up_batch_request_ids(
        self, connection: LwdConnectionId, seqnos: list[int]
    ) -> list[str]:
        """Requests whose UP send failed mid-flight (containment input): the
        batch entries still sit in the account's pending bookkeeping and
        release through the abort path that follows this lookup."""
        account = self._lwd_accounts.get(connection)
        if account is None:
            return []
        request_ids: set[str] = set()
        for seqno in seqnos:
            request_ids.update(account.pending_batches.get(seqno, ()))
        return sorted(request_ids)

    def lwd_edge_deliver_tokens(
        self, request_id: str, token_ids: list[int], finished: bool
    ) -> bool:
        """Claim a live cloud result; terminated/unknown requests are
        idempotently dropped."""
        request = self.requests.get(request_id)
        if request is None or request.is_finished():
            # A late cloud result racing the request's own finish: the
            # books may still hold it if the finish path did not pass
            # through here (stale payload drop idempotent). Clean the
            # account, or leaked pending state holds the gate forever.
            self._lwd_settle_request(request_id, cause="stale")
            lwd_logger.warning(
                "[edge-deliver] stale result for req=%s (not awaiting)",
                request_id,
            )
            return False
        return True

    def _lwd_take_prefill_stats(self, request: Request) -> PrefillStats | None:
        """Report the cloud's reserved prefix as cached prompt tokens.

        The edge owns no KV cache, so the API server's usage counters stay
        at zero unless the reservation is surfaced here. The hit is
        reported once, on the request's first delivered output.
        """
        hit_tokens = self._lwd_prefix_hits.pop(request.request_id, 0)
        if hit_tokens <= 0:
            return None
        stats = PrefillStats()
        stats.set(
            num_prompt_tokens=request.num_prompt_tokens,
            num_local_cached_tokens=0,
            num_external_cached_tokens=hit_tokens,
        )
        return stats

    def _lwd_settle_request(self, request_id: str, cause: str = "settle") -> None:
        """Drop all request state on finish/abort. Send watermarks alone
        release pending batches after the first token. ``cause`` feeds the
        strip classification (see _lwd_settle_cause)."""
        self._lwd_settle_cause[request_id] = (cause, time.monotonic())
        self._lwd_prefix_hits.pop(request_id, None)
        account = self._lwd_account_of(request_id)
        if account is None:
            return
        refill_batches = {
            seqno: set(account.pending_batches[seqno])
            for connection_id, seqno in getattr(self, "_lwd_announced_refills", set())
            if connection_id == account.connection_id
            and seqno in account.pending_batches
            and request_id in account.pending_batches[seqno]
        }
        account.drop_request(request_id)
        account.pending_batches.update(refill_batches)
        self._lwd_route.pop(request_id, None)

    def _lwd_release_expired_admission_metadata(self) -> None:
        """Release metadata whose request is gone or whose prefill is complete.

        Resident requests remain in `self.requests` while waiting for cloud
        decode, so request removal alone cannot reclaim admission metadata.
        """
        for request_id in self.lwd_model_family.held_request_ids():
            request = self.requests.get(request_id)
            prefill_finished = (
                request is not None
                and self._lwd_req_phase(request) is LwdReqPhase.DECODE
            )
            if request is None or prefill_finished:
                self.lwd_model_family.release(request_id)

    def _lwd_validate_request(self, request: Request) -> None:
        """Validate client-provided embeddings and multimodal inputs."""
        if request.prompt_embeds is not None:
            raise ValueError(
                f"[LWD] prefill-only mode does not accept client-provided "
                f"prompt_embeds (request {request.request_id}); the edge "
                "is the embedding owner"
            )
        self._lwd_validate_mm_request(request)

    def _lwd_validate_mm_request(self, request: Request) -> None:
        """Multimodal allowlist: image and video (the merge/mrope chain and
        the media hash cover both; other modalities are unadapted, silently
        letting them through would compute wrongly); reject EVS
        (multimodal pruning)."""
        if not request.mm_features:
            return
        unsupported_mm = sorted(
            {
                feature.modality
                for feature in request.mm_features
                if feature.modality not in ("image", "video", "prompt_embeds")
            }
        )
        if unsupported_mm:
            raise ValueError(
                f"[LWD] prefill-only mode supports image and video "
                f"multimodal requests; got modality "
                f"{', '.join(unsupported_mm)} "
                f"(request {request.request_id})"
            )
        mm_config = self.vllm_config.model_config.multimodal_config
        if mm_config.is_multimodal_pruning_enabled():
            raise ValueError(
                "[LWD] prefill-only mode does not support multimodal "
                f"pruning (EVS) (request {request.request_id})"
            )


def lwd_build_unembed_batch(
    dp_idx: LwdConnectionId, notify: LwdC2eNotify
) -> SchedulerOutput:
    """Assemble the UNEMBED batch: cloud results bypass native scheduling;
    use make_empty as the skeleton and attach LwdUnembedBatch of dp_idx."""
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = dict(
        zip(notify.req_ids, notify.num_accepted_tokens)
    )
    scheduler_output.total_num_scheduled_tokens = sum(notify.num_accepted_tokens)
    scheduler_output.lwd_batch = LwdBatch(
        batch_type=LwdBatchType.LWD_UNEMBED,
        seqno=notify.down_seqno,
        batch_meta=LwdUnembedBatch(
            req_ids=list(notify.req_ids),
            num_accept_tokens=list(notify.num_accepted_tokens),
            recv_num_elements=notify.hidden_num_elements,
            out_token_idxs=[],
            top_id_ths=list(notify.top_id_ths),
            connection_id=dp_idx,
        ),
    )
    scheduler_output.lwd_c2e_notify = [notify]
    return scheduler_output
