# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Arrival-driven cloud prefill/decode scheduling.

RangeNotify only drives early data-plane receives. The scheduler opens a
per-request window from the cumulative arrived-row high watermark and the
native computed-token watermark, then lets the native scheduler allocate and
account for the mixed batch. Prefix hits use short-lived reservations and
frozen snapshots. Native preemption resets the computed-token watermark while
the arrived-row high watermark is retained for readmission.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from vllm.config.lwd import LwdConnectionId
from vllm.lwd_logger import lwd_logger
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import (
    LwdBatch,
    LwdBatchType,
    LwdEmbedBatch,
    SchedulerOutput,
)
from vllm.v1.core.sched.scheduler import Scheduler as _NativeScheduler
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_prefix_cache import (
    LwdPrefixReservations,
    prefix_start,
)
from vllm.v1.lwd_control.control_cloud_scheduler.prefix.lwd_prefix_admission import (
    lwd_prefix_replay_start,
)
from vllm.v1.lwd_control.control_scheduler.lwd_base_scheduler import (
    LwdBaseScheduler,
    LwdReqPhase,
)
from vllm.v1.lwd_control.lwd_comm.lwd_id_adapter import parse_edge_id
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LWD_NOT_FINISHED,
    LwdC2eNotify,
)
from vllm.v1.lwd_control.lwd_control_diag import LwdControlDiag
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.outputs import RequestError
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.outputs import ModelRunnerOutput

LwdDownCarrier = tuple[torch.Tensor, list[str], int, int]
"""Finished entry of ModelRunnerOutput.lwd_down_carriers harvested by the
executor output thread."""


@dataclass
class LwdC2eMeta:
    """Step metadata unpacked from the cloud worker's DOWN carrier."""

    hidden_num_elements: int
    top_id_ths: list[list[int]]
    num_accepted_tokens: list[int]
    req_ids: list[str]
    down_seqno: int


@dataclass(frozen=True)
class _LwdPrefillWindow:
    request: Request
    num_rows: int
    start: int


class _LwdRefillPending(NamedTuple):
    hit_tokens: int
    prefix_nonce: int


# Fallback when the engine has not wired ``lwd_refill_timeout_s``.
_LWD_REFILL_TIMEOUT_S = 90.0


class LwdCloudScheduler(LwdBaseScheduler):
    """Mix all decode requests with prefill windows whose rows have arrived."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.lwd_recv_rows: dict[str, int] = {}
        self._lwd_dropped: set[str] = set()
        self._lwd_abort_pending: list[str] = []
        self._lwd_prefix_enabled = bool(
            self.vllm_config.cache_config.enable_prefix_caching
        )
        self._lwd_refill_gate: set[str] = set()
        self._lwd_refill_pending: dict[str, _LwdRefillPending] = {}
        self._lwd_refill_deadlines: dict[str, float] = {}
        self._lwd_diag = LwdControlDiag()
        self._lwd_prefill_lookahead_tokens = (
            self.vllm_config.num_prefill_lookahead_tokens
        )
        self.pending_c2e: list[LwdC2eNotify] = []
        self._lwd_prefill_group_cursor = 0
        self.lwd_finished_records: dict[str, tuple[int, int | None, int]] = {}
        self.lwd_hash_block_size = 0
        self.lwd_prefix_hits: dict[str, int] = {}
        # Wired by the cloud engine during assembly: merges early-recv
        # completions right before windows are collected (prefix-cache init
        # also wires the reservation table + refill notify sender here).
        self.lwd_prefix_reservations: LwdPrefixReservations | None = None
        self.lwd_refill_sender: Callable[[str, int, int, int], None] | None = None
        lwd_logger.info("[cloud-sched] arrival-driven prefill/decode scheduling")

    def has_requests(self) -> bool:
        """Keep the engine alive until an abort-only worker notice is sent."""
        return bool(self._lwd_abort_pending) or super().has_requests()

    def _lwd_schedule_step(self) -> SchedulerOutput:
        decode_ids = self._lwd_collect_decode_requests()
        decode_exact = self._lwd_compute_decode_consumption(decode_ids)
        room = self.max_num_scheduled_tokens - decode_exact
        windows = self._lwd_collect_prefill_windows(room)
        if windows:
            out = self._lwd_dispatch_windows(windows, decode_ids, decode_exact)
        else:
            out = self._lwd_schedule(decode_ids)
        if windows:
            self._lwd_verify_w2(out, windows, decode_exact)
        self._lwd_attach_request_metadata(out)
        self._lwd_attach_abort_notice(out)
        return out

    def _lwd_collect_decode_requests(self) -> list[str]:
        return [
            request.request_id
            for request in self._lwd_reqs_in_phase(
                LwdReqPhase.DECODE,
                self.running,
                self.waiting,
                self.kv_holding_waiting,
            )
        ]

    def _lwd_compute_decode_consumption(self, decode_ids: list[str]) -> int:
        """Mirror native decode guards and placeholder accounting exactly.

        The one native term no static mirror can know is the spec-decode
        padding of a decode admission: native pads ``num_new_tokens == 1``
        to ``1 + num_spec_tokens`` by queue order (waiting-path spec
        padding), and an undercount here shrinks the dispatch budget cap by
        exactly that padding -- cutting the last rows off a freshly
        dispatched prefill window and then starving the tail chunk to zero
        for consecutive steps (observed: want=2/24 got=0 while the big
        window was cut by the same amount). An overcount is harmless: the
        cap only loosens, and ``lwd_window_cap`` still clamps every window
        request to its arrived rows, so the padding is counted whenever it
        may apply.

        The eligibility guard must use the step number native is about to
        execute, not the last one: this mirror runs before native's
        ``schedule()`` increments ``current_step``, while native's running
        loop checks after. With the V2 runner's decode stagger
        (``next_decode_eligible_step = step + pp_size`` after every decode
        step, pp_size == 1), comparing against the stale step excluded
        every active decode request every step -- a deficit of 2 rows per
        decode request that came straight off the prefill windows.
        """
        decode_exact = 0
        for request_id in decode_ids:
            request = self.requests[request_id]
            placeholders = request.num_output_placeholders
            if (
                placeholders > 0
                and request.num_computed_tokens + 2 - placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                continue
            if self.current_step + 1 < request.next_decode_eligible_step:
                continue
            consumption = (
                request.num_tokens_with_spec
                + placeholders
                - request.num_computed_tokens
            )
            if (
                consumption == 1
                and self.num_spec_tokens > 0
                and self.num_sampled_tokens_per_step > 0
                and self.dynamic_sd_lookup is None
            ):
                consumption += self.num_spec_tokens
            decode_exact += max(
                0,
                min(
                    consumption,
                    self.max_model_len
                    - self.num_sampled_tokens_per_step
                    - request.num_computed_tokens,
                ),
            )
        return decode_exact

    def _lwd_prep_prefix_readmission(self, request: Request) -> bool:
        """Revalidate a preempted request against live blocks and arrivals.

        Every admitted request went through nonce/READY negotiation: it
        carries a reservation floor and its staged prompt may be trimmed up
        to that floor, regardless of whether the edge's gateway probe
        succeeded. Readmission must therefore never bypass this
        revalidation: scheduling below the floor without a refill reads
        host-stage rows the edge never sent.
        """
        reservations = getattr(self, "lwd_prefix_reservations", None)
        assert reservations is not None
        floor = self.lwd_prefix_hits.get(
            request.request_id, getattr(request, "lwd_resume_cap_tokens", 0)
        )
        groups: tuple[list[KVCacheBlock], ...]
        if request.skip_reading_prefix_cache:
            groups, h_prime = (), 0
            shared_prefix_boundary = 0
        else:
            groups, h_prime, uncached = (
                self.kv_cache_manager.coordinator.find_longest_cache_hit(
                    request.block_hashes,
                    max_cache_hit_length=max(0, request.num_prompt_tokens - 1),
                )
            )
            shared_prefix_boundary = h_prime + uncached if uncached else 0

        recv_rows = self.lwd_recv_rows.get(request.request_id, 0)
        # Same alignment the probe path lands hits on (compressed-state
        # boundaries on fine-grained deployments), not the scheduling block:
        # clamping to the latter would discard a fine hit whenever recv_rows
        # is below one scheduler block.
        alignment = self.kv_cache_manager.coordinator.cache_hit_alignment_tokens
        clamped_hit = min(h_prime, recv_rows // alignment * alignment)
        if clamped_hit < h_prime:
            groups = reservations.truncate(groups, clamped_hit)
            h_prime = clamped_hit

        reservations.reserve_hit(request, groups, h_prime, shared_prefix_boundary)
        if h_prime >= floor:
            return True
        # Same replay window as the speculative shortfall: the batch starts at
        # f(h_prime) and the edge's stream at f(floor), so the refill spans
        # exactly the gap between them.
        self.lwd_request_refill(
            request,
            lwd_prefix_replay_start(self, request, h_prime),
            lwd_prefix_replay_start(self, request, floor),
            h_prime,
        )
        return False

    def lwd_request_refill(
        self, request: Request, start_row: int, floor: int, hit_tokens: int
    ) -> None:
        """Gate ``request`` until the edge re-sends rows ``[start_row, floor)``.

        ``floor`` is the row the edge embeds from (the stager's stage floor),
        ``hit_tokens`` the hit to schedule from once the refill lands and
        ``start_row`` that hit minus any bounded replay. ``lwd_refill_done``
        lifts the gate for this generation only."""
        sender = getattr(self, "lwd_refill_sender", None)
        if sender is None:
            raise RuntimeError("[LWD] refill channel is not wired")
        prefix_nonce = getattr(request, "lwd_prefix_nonce", 0)
        self._lwd_refill_gate.add(request.request_id)
        self._lwd_refill_pending[request.request_id] = _LwdRefillPending(
            hit_tokens, prefix_nonce
        )
        deadlines = getattr(self, "_lwd_refill_deadlines", None)
        if deadlines is not None:
            timeout = getattr(self, "lwd_refill_timeout_s", _LWD_REFILL_TIMEOUT_S)
            if not isinstance(timeout, (int, float)) or timeout <= 0:
                timeout = _LWD_REFILL_TIMEOUT_S
            deadlines[request.request_id] = time.monotonic() + timeout
        sender(request.request_id, start_row, floor, prefix_nonce)

    def lwd_refill_done(self, request_id: str, prefix_nonce: int = 0) -> None:
        """Lift only the gate belonging to this exact request generation."""
        pending = self._lwd_refill_pending.get(request_id)
        request = self.requests.get(request_id)
        current_nonce = getattr(request, "lwd_prefix_nonce", 0) if request else 0
        if (
            pending is None
            or prefix_nonce != pending.prefix_nonce
            or (request is not None and current_nonce != pending.prefix_nonce)
        ):
            lwd_logger.warning(
                "[cloud-sched] stale refill_done req=%s nonce=%d ignored",
                request_id,
                prefix_nonce,
            )
            return
        self._lwd_refill_pending.pop(request_id)
        self._lwd_refill_gate.discard(request_id)
        deadlines = getattr(self, "_lwd_refill_deadlines", None)
        if deadlines is not None:
            deadlines.pop(request_id, None)
        self.lwd_prefix_hits[request_id] = pending.hit_tokens
        if request is not None:
            request.lwd_resume_cap_tokens = (  # type: ignore[attr-defined]
                pending.hit_tokens
            )

    def _lwd_collect_prefill_windows(self, room: int) -> list[_LwdPrefillWindow]:
        windows: list[_LwdPrefillWindow] = []
        reservations = getattr(self, "lwd_prefix_reservations", None)
        prefix_enabled = getattr(self, "_lwd_prefix_enabled", False)
        requests = list(
            itertools.chain(self.running, self.waiting, self.kv_holding_waiting)
        )
        grouped: dict[int, list[Request]] = {}
        for request in requests:
            edge_id, _ = parse_edge_id(request.request_id)
            grouped.setdefault(edge_id, []).append(request)
        edge_ids = sorted(grouped)
        if edge_ids:
            start = self._lwd_prefill_group_cursor % len(edge_ids)
            self._lwd_prefill_group_cursor = start + 1
            edge_ids = edge_ids[start:] + edge_ids[:start]
        ordered = itertools.chain.from_iterable(
            grouped[edge_id] for edge_id in edge_ids
        )
        for request in ordered:
            if room <= 0:
                break
            request_id = request.request_id
            if request_id in self._lwd_dropped or request.is_finished():
                continue
            start = request.num_computed_tokens
            if prefix_enabled:
                if request_id in self._lwd_refill_gate:
                    continue
                if start == 0:
                    if (
                        request.num_preemptions > 0
                        and reservations is not None
                        and not reservations.has(request_id)
                        and not self._lwd_prep_prefix_readmission(request)
                    ):
                        continue
                    start = prefix_start(request, reservations)
            if start >= request.num_prompt_tokens:
                continue
            recv_rows = self.lwd_recv_rows.get(request_id, 0)
            arrived = recv_rows - start
            if arrived <= 0:
                continue
            num_rows = min(arrived, room)
            if num_rows < room and recv_rows < request.num_prompt_tokens:
                continue
            lookahead = getattr(self, "_lwd_prefill_lookahead_tokens", 0)
            if (
                start + num_rows < request.num_prompt_tokens
                and start + num_rows + lookahead > recv_rows
            ):
                continue
            windows.append(_LwdPrefillWindow(request, num_rows, start))
            room -= num_rows
        return windows

    def _lwd_dispatch_windows(
        self,
        windows: list[_LwdPrefillWindow],
        decode_ids: list[str],
        decode_exact: int,
    ) -> SchedulerOutput:
        total_windows = sum(window.num_rows for window in windows)
        request_ids = decode_ids + [window.request.request_id for window in windows]
        for window in windows:
            window.request.lwd_window_cap = (  # type: ignore[attr-defined]
                window.num_rows
            )
        try:
            return self._lwd_schedule(
                request_ids,
                token_budget_cap=decode_exact + total_windows,
            )
        finally:
            for window in windows:
                window.request.lwd_window_cap = None  # type: ignore[attr-defined]

    def _lwd_verify_w2(
        self,
        out: SchedulerOutput,
        windows: list[_LwdPrefillWindow],
        decode_exact: int,
    ) -> None:
        for window in windows:
            request_id = window.request.request_id
            scheduled = out.num_scheduled_tokens.get(request_id, 0)
            if scheduled == 0:
                continue
            recv_rows = self.lwd_recv_rows.get(request_id, 0)
            lookahead = getattr(self, "_lwd_prefill_lookahead_tokens", 0)
            needs_lookahead = (
                window.start + scheduled < window.request.num_prompt_tokens
                and window.start + scheduled + lookahead > recv_rows
            )
            if (
                scheduled > window.num_rows
                or window.start + scheduled > recv_rows
                or needs_lookahead
            ):
                raise RuntimeError(
                    f"[LWD] W2 violation req={request_id}: scheduled rows "
                    f"[{window.start}, {window.start + scheduled}) with "
                    f"window={window.num_rows}, recv_rows={recv_rows}, "
                    f"lookahead={lookahead}, decode_exact={decode_exact}"
                )

    def _lwd_attach_request_metadata(self, out: SchedulerOutput) -> None:
        """Hand the whole-request values the edge announced to the runner."""
        for data in out.scheduled_new_reqs:
            request = self.requests.get(data.req_id)
            if request is None:
                continue
            positions = getattr(request, "lwd_mrope_positions", b"")
            data.lwd_mrope_positions = b"" if positions is None else positions
            spans = getattr(request, "lwd_image_placeholder_spans", None)
            data.lwd_image_placeholder_spans = list(spans) if spans else []

    @staticmethod
    def _lwd_cache_tokens(request: Request) -> int:
        """LWD cache publication covers prompt blocks only."""
        return request.num_computed_tokens - request.num_output_placeholders

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        status_before_update = request.status
        new_token_ids, stopped = _NativeScheduler._update_request_with_output(
            self, request, new_token_ids
        )
        if not is_stale:
            request.num_output_placeholders -= len(new_token_ids)
            assert request.num_output_placeholders >= 0
        if status_before_update == RequestStatus.RUNNING:
            self.kv_cache_manager.cache_blocks(request, self._lwd_cache_tokens(request))
        return new_token_ids, stopped

    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: RequestStatus,
    ) -> list[Request]:
        if request_ids is None:
            request_ids = list(self.requests)
        elif isinstance(request_ids, str):
            request_ids = (request_ids,)
        else:
            request_ids = tuple(request_ids)
        if finished_status == RequestStatus.FINISHED_ABORTED:
            for request_id in request_ids:
                self._lwd_drop_request(request_id)
        return super().finish_requests(request_ids, finished_status)

    def _lwd_drop_request(self, request_id: str) -> None:
        if request_id in self._lwd_dropped:
            return
        self._lwd_dropped.add(request_id)
        self._lwd_abort_pending.append(request_id)
        request = self.requests.get(request_id)
        if request is not None:
            remaining = max(request.num_prompt_tokens - request.num_computed_tokens, 0)
            # error level: the cloud's own kill decision per request;
            # without it the cloud-side abort reason is invisible.
            lwd_logger.error(
                "[cloud-sched] abort dropped req=%s remaining_rows=%d",
                request_id,
                remaining,
            )

    def _lwd_abort_connection(self, request_id: str) -> LwdConnectionId:
        edge_id, _ = parse_edge_id(request_id)
        lwd_config = self.vllm_config.lwd_config
        assert lwd_config is not None
        if lwd_config.topology.dynamic_membership:
            return LwdConnectionId(
                edge_id,
                lwd_config.instance.name,
                self.vllm_config.parallel_config.data_parallel_index,
            )
        return LwdConnectionId(
            edge_id,
            lwd_config.instance_id,
            self.vllm_config.parallel_config.data_parallel_index,
        )

    def _lwd_attach_sparse_abort_notice(self, out: SchedulerOutput) -> None:
        grouped: dict[LwdConnectionId, list[str]] = {}
        for request_id in self._lwd_abort_pending:
            grouped.setdefault(self._lwd_abort_connection(request_id), []).append(
                request_id
            )

        batch = out.lwd_batch
        if batch is None:
            connection, request_ids = next(iter(grouped.items()))
            out.lwd_batch = LwdBatch(
                batch_type=LwdBatchType.LWD_EMBED,
                seqno=-1,
                batch_meta=LwdEmbedBatch(
                    aborted_req_ids=request_ids,
                    connection_id=connection,
                ),
            )
        elif batch.batch_type is LwdBatchType.LWD_EMBED and isinstance(
            batch.batch_meta, LwdEmbedBatch
        ):
            connection = batch.batch_meta.connection_id
            request_ids = grouped.get(connection, [])
            if not request_ids:
                return
            existing = list(batch.batch_meta.aborted_req_ids or ())
            batch.batch_meta.aborted_req_ids = existing + [
                request_id for request_id in request_ids if request_id not in existing
            ]
        else:
            return
        sent = set(request_ids)
        self._lwd_abort_pending = [
            request_id
            for request_id in self._lwd_abort_pending
            if request_id not in sent
        ]

    def _lwd_attach_legacy_abort_notice(self, out: SchedulerOutput) -> None:
        pending = self._lwd_abort_pending
        batch = out.lwd_batch
        if batch is None:
            out.lwd_batch = LwdBatch(
                batch_type=LwdBatchType.LWD_EMBED,
                seqno=-1,
                batch_meta=LwdEmbedBatch(aborted_req_ids=list(pending)),
            )
        elif batch.batch_type is LwdBatchType.LWD_EMBED and isinstance(
            batch.batch_meta, LwdEmbedBatch
        ):
            existing = list(batch.batch_meta.aborted_req_ids or ())
            batch.batch_meta.aborted_req_ids = existing + [
                request_id for request_id in pending if request_id not in existing
            ]
        else:
            return
        self._lwd_abort_pending = []

    def _lwd_attach_abort_notice(self, out: SchedulerOutput) -> None:
        if not self._lwd_abort_pending:
            return
        lwd_config = self.vllm_config.lwd_config
        assert lwd_config is not None
        topology = lwd_config.topology
        if topology.allows_sparse_instance_ids:
            self._lwd_attach_sparse_abort_notice(out)
            return
        self._lwd_attach_legacy_abort_notice(out)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        nonce_snapshot = {
            request_id: getattr(request, "lwd_prefix_nonce", 0)
            for request_id, request in self.requests.items()
        }
        self._lwd_diag.observe_spec_acceptance(
            scheduler_output, model_runner_output, self.requests
        )
        engine_core_outputs = super().update_from_output(
            scheduler_output, model_runner_output
        )
        self._lwd_cleanup_arrivals(engine_core_outputs)
        carriers = getattr(model_runner_output, "lwd_down_carriers", None)
        if carriers:
            committed = {
                out.request_id: len(out.new_token_ids)
                for outputs in engine_core_outputs.values()
                for out in outputs.outputs
            }
            for carrier in carriers:
                self._lwd_append_carrier_c2e(
                    carrier[:4], engine_core_outputs, nonce_snapshot, committed
                )
        return engine_core_outputs

    def _lwd_cleanup_arrivals(
        self, engine_core_outputs: dict[int, EngineCoreOutputs]
    ) -> None:
        for outputs in engine_core_outputs.values():
            for request_id in outputs.finished_requests or ():
                self.lwd_recv_rows.pop(request_id, None)
                self._lwd_refill_gate.discard(request_id)
                self._lwd_refill_pending.pop(request_id, None)
                deadlines = getattr(self, "_lwd_refill_deadlines", None)
                if deadlines is not None:
                    deadlines.pop(request_id, None)
                self._lwd_dropped.discard(request_id)

    def _lwd_c2e_prefix_nonces(
        self, request_ids: list[str], nonce_snapshot: dict[str, int]
    ) -> list[int]:
        return [nonce_snapshot.get(request_id, 0) for request_id in request_ids]

    def _lwd_append_carrier_c2e(
        self,
        carrier: LwdDownCarrier,
        engine_core_outputs: dict[int, EngineCoreOutputs],
        nonce_snapshot: dict[str, int],
        committed: dict[str, int],
    ) -> None:
        meta = self._lwd_carrier_to_meta(carrier)
        meta.num_accepted_tokens = [committed.get(rid, 0) for rid in meta.req_ids]
        LwdControlDiag.cloud_step(self, meta, engine_core_outputs)
        finish_reasons = self._lwd_c2e_finish_reasons(meta.req_ids, engine_core_outputs)
        LwdControlDiag.trace_cloud_c2e_rows(
            meta.down_seqno,
            meta.req_ids,
            meta.num_accepted_tokens,
            finish_reasons,
        )
        error_codes, error_messages = self._lwd_c2e_error_details(
            meta.req_ids, engine_core_outputs
        )
        self.pending_c2e.append(
            LwdC2eNotify(
                hidden_num_elements=meta.hidden_num_elements,
                top_id_ths=meta.top_id_ths,
                num_accepted_tokens=meta.num_accepted_tokens,
                req_ids=meta.req_ids,
                finish_reasons=finish_reasons,
                error_codes=error_codes,
                error_messages=error_messages,
                down_seqno=meta.down_seqno,
                prefix_nonces=self._lwd_c2e_prefix_nonces(meta.req_ids, nonce_snapshot),
            )
        )

    @staticmethod
    def _lwd_carrier_to_meta(carrier: LwdDownCarrier) -> LwdC2eMeta:
        packed, request_ids, hidden_numel, seqno = carrier
        num_requests = len(request_ids)
        values = packed.tolist()
        counts = values[-2 * num_requests : -num_requests]
        segment_lengths = values[-num_requests:]
        ranks_flat = values[: -2 * num_requests]
        top_id_ths: list[list[int]] = []
        offset = 0
        for segment_length in segment_lengths:
            top_id_ths.append(ranks_flat[offset : offset + segment_length])
            offset += segment_length
        return LwdC2eMeta(
            hidden_num_elements=hidden_numel,
            top_id_ths=top_id_ths,
            num_accepted_tokens=list(counts),
            req_ids=list(request_ids),
            down_seqno=seqno,
        )

    @staticmethod
    def _lwd_c2e_finish_reasons(
        request_ids: list[str], engine_core_outputs: dict[int, EngineCoreOutputs]
    ) -> list[int]:
        from vllm.v1.engine import FinishReason

        reasons: dict[str, int] = {}
        for outputs in engine_core_outputs.values():
            for out in outputs.outputs:
                if out.finish_reason is not None:
                    reasons.setdefault(out.request_id, int(out.finish_reason))
            for request_id in outputs.finished_requests or ():
                reasons.setdefault(request_id, int(FinishReason.ABORT))
        return [reasons.get(request_id, LWD_NOT_FINISHED) for request_id in request_ids]

    @staticmethod
    def _lwd_c2e_error_details(
        request_ids: list[str], engine_core_outputs: dict[int, EngineCoreOutputs]
    ) -> tuple[list[str], list[str]]:
        """Per-request RequestError detail, aligned with `request_ids`.

        The native output already separates error finishes (FinishReason.ERROR
        with a RequestError) from cancellations; the C2E finish codes alone
        lose the error's code and message, so they travel next to them.
        """
        details: dict[str, RequestError] = {}
        for outputs in engine_core_outputs.values():
            for out in outputs.outputs:
                if out.error is not None:
                    details.setdefault(out.request_id, out.error)
        codes: list[str] = []
        messages: list[str] = []
        for request_id in request_ids:
            error = details.get(request_id)
            codes.append(error.code if error is not None else "")
            messages.append(error.message if error is not None else "")
        return codes, messages
