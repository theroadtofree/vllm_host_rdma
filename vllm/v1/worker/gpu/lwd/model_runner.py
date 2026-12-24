# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.lwd import LwdConnectionId
from vllm.distributed.parallel_state import get_pcp_group, get_tp_group
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.lwd_control.lwd_comm.lwd_id_adapter import parse_edge_id
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.lwd.cloud_input import LwdCloudBatchView
from vllm.v1.worker.gpu.lwd.down_payload import (
    LwdDownBatch,
    LwdDownPayload,
    LwdDownPayloadBuilder,
)
from vllm.v1.worker.gpu.lwd.model_state import (
    LwdCloudModelState,
    LwdCloudModelStateMixin,
)
from vllm.v1.worker.gpu.lwd.mtp_speculator import LwdCloudMTPSpeculator
from vllm.v1.worker.gpu.lwd.penalties import LwdCloudPenaltiesState
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.model_states import init_model_state
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.output import SamplerOutput


def _validate_lwd_v2_config(vllm_config: VllmConfig) -> None:
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None:
        if (
            speculative_config.method not in ("mtp", "dspark")
            or speculative_config.use_step3p5_mtp()
            or speculative_config.use_multi_module_mtp()
        ):
            raise ValueError("[LWD] MRV2 currently supports standard MTP and DSpark")
        if (
            speculative_config.use_dspark()
            and speculative_config.enable_adaptive_verification
        ):
            raise ValueError("[LWD] MRV2 DSpark adaptive verification is deferred")
    parallel_config = vllm_config.parallel_config
    if parallel_config.enable_batch_sharded_sampling:
        raise ValueError("[LWD] MRV2 does not support batch-sharded sampling")
    if parallel_config.prefill_context_parallel_size > 1:
        _validate_lwd_pcp_config(vllm_config)
    if parallel_config.decode_context_parallel_size != 1:
        raise ValueError("[LWD] MRV2 DCP support is deferred")
    if parallel_config.enable_dbo:
        raise ValueError("[LWD] MRV2 DBO is not supported")


def _validate_lwd_pcp_config(vllm_config: VllmConfig) -> None:
    """First-version scope of PCP on the cloud: text-only inputs, MTP only.

    The PCP manager's own `validate_config` still applies on top; these are
    the combinations LWD has not analysed.
    """
    lwd_config = vllm_config.lwd_config
    if lwd_config is not None and lwd_config.topology.dynamic_membership:
        # Dynamic membership names the early-recv endpoint by TP rank alone,
        # which under PCP is the TP0 rank of every PCP group and not only the
        # DP's (PCP 0, TP 0) leader that the UP payload is sent to.
        raise ValueError(
            "[LWD] MRV2 PCP supports static membership only; dynamic "
            "membership with cloud PCP is deferred"
        )
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None and speculative_config.method != "mtp":
        raise ValueError(
            "[LWD] MRV2 PCP supports standard MTP only; DSpark with PCP is deferred"
        )
    model_config = vllm_config.model_config
    if model_config is None:
        return
    if model_config.is_multimodal_model:
        multimodal_config = model_config.multimodal_config
        assert multimodal_config is not None
        # A multimodal model may still run as a language model: with
        # --language-model-only every per-prompt modality limit is 0, so no
        # MM input can reach the PCP path.
        if not multimodal_config.language_model_only:
            raise ValueError(
                "[LWD] MRV2 PCP supports text-only inputs; MM inputs are "
                "deferred. Start a multimodal model with --language-model-only "
                "to run it text-only"
            )


class LwdCloudModelRunnerMixin(GPUModelRunner):
    model_state: LwdCloudModelStateMixin
    runner_kind = "v2"

    def init_lwd_cloud_runner(self, worker: Any) -> None:
        _validate_lwd_v2_config(self.vllm_config)
        self.worker = worker
        self._lwd_pending_down_payload: list[LwdDownPayload] | None = None
        self._lwd_request_connections: dict[str, LwdConnectionId] = {}
        self._lwd_down_builder = LwdDownPayloadBuilder(self.device)

    def create_speculator(self) -> Any:
        assert self.speculative_config is not None
        if self.speculative_config.method == "mtp":
            return LwdCloudMTPSpeculator(self.vllm_config, self.device)
        return super().create_speculator()

    def lwd_model_state_overrides(self) -> dict[type[ModelState], type[ModelState]]:
        return {DefaultModelState: LwdCloudModelState}

    def create_model_state(self) -> ModelState:
        native_cls = self.resolve_model_state_cls(self.model)
        model_state_cls = self.lwd_model_state_overrides().get(native_cls, native_cls)
        return init_model_state(
            self.vllm_config,
            self.model,
            self.encoder_cache,
            self.device,
            model_state_cls=model_state_cls,
        )

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        super().load_model(*args, **kwargs)
        if not isinstance(self.model_state, LwdCloudModelStateMixin):
            raise TypeError(
                "[LWD] MRV2 requires the LWD model state, got "
                f"{type(self.model_state).__name__}"
            )
        prompt_stage = getattr(self.worker, "_lwd_stager", None)
        self.model_state.bind_lwd_prompt_stage(
            prompt_stage,
            self._lwd_request_connection,
            getattr(self.worker, "_lwd_up_src_ranks", None),
            get_tp_group().rank,
        )
        self._install_lwd_penalties()
        self._install_lwd_model_wrapper()

    def _install_lwd_penalties(self) -> None:
        if self.sampler is None:
            return
        previous = self.sampler.penalties_state
        penalties = LwdCloudPenaltiesState(self.vllm_config, previous.req_states)
        self.sampler.penalties_state = penalties
        self.sampler.logits_processors = [
            penalties if processor is previous else processor
            for processor in self.sampler.logits_processors
        ]

    def _install_lwd_model_wrapper(self) -> None:
        return

    def initialize_kv_cache(self, *args: Any, **kwargs: Any) -> None:
        super().initialize_kv_cache(*args, **kwargs)
        # The PCP manager gets its block tables here; the model state plans
        # the prompt window on the global batch it keeps.
        self.model_state.pcp_manager = self.pcp_manager

    def _lwd_request_connection(self, req_id: str) -> LwdConnectionId:
        stamped = getattr(self, "_lwd_request_connections", {}).get(req_id)
        if stamped is not None:
            return stamped
        worker = getattr(self, "worker", None)
        # fan-out test mode: several connections share one edge, so the
        # edge_id lookup below is ambiguous. Two authoritative sources, in
        # arrival order: the stager's per-request ledger (set when the UP
        # data is staged -- before the request can be scheduled) and the
        # engine-injected route ledger (set at RequestNotify, i.e. before
        # ADD; covers fully-prefix-cached requests that send no UP data)
        stager = getattr(worker, "_lwd_stager", None) if worker is not None else None
        req_conn_map = getattr(stager, "_req_connections", None)
        routed = req_conn_map.get(req_id) if req_conn_map is not None else None
        if routed is not None:
            return routed
        routes = getattr(worker, "_lwd_request_route_peers", None) if worker is not None else None
        peer = routes.get(req_id) if routes else None
        if peer is not None:
            lwd_config = self.vllm_config.lwd_config
            if lwd_config.topology.dynamic_membership:
                return LwdConnectionId(
                    peer.instance_id, lwd_config.instance.name, peer.dp_rank
                )
            return LwdConnectionId(
                peer.instance_id, lwd_config.instance_id, peer.dp_rank
            )
        connections = getattr(worker, "_lwd_connections", ())
        if not connections:
            return LwdConnectionId(0, 0, 0)
        edge_id, _ = parse_edge_id(req_id)
        candidates = [
            connection for connection in connections if connection.edge_id == edge_id
        ]
        if len(candidates) != 1:
            # fan-out diagnostics: pinpoint WHICH resolution source was
            # missing, so the log answers the question in one line
            stamped_map = getattr(self, "_lwd_request_connections", {})
            routes = (
                getattr(worker, "_lwd_request_route_peers", None)
                if worker is not None
                else None
            )
            stager = (
                getattr(worker, "_lwd_stager", None) if worker is not None else None
            )
            stager_desc = (
                f"{type(stager).__name__}"
                + ("[has _req_connections]" if hasattr(stager, "_req_connections") else "[no _req_connections]")
                if stager is not None
                else "None"
            )
            worker_desc = (
                f"{type(worker).__name__}" if worker is not None else "None"
            )
            raise RuntimeError(
                f"[LWD] req={req_id} has no unique local connection for edge "
                f"{edge_id} (fan-out resolution state: "
                f"stamped={req_id in stamped_map}, "
                f"stager={stager_desc}, "
                f"route_peers="
                f"{'bound:' + str(len(routes)) if routes is not None else 'UNBOUND'}, "
                f"candidates={len(candidates)}, "
                f"worker={worker_desc})"
            )
        return candidates[0]

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        super().update_requests(scheduler_output)
        cached = scheduler_output.scheduled_cached_reqs
        requests = [
            (req.req_id, req.num_computed_tokens)
            for req in scheduler_output.scheduled_new_reqs
        ]
        requests.extend(zip(cached.req_ids, cached.num_computed_tokens))
        req_ids = [req_id for req_id, _ in requests]
        for req_id in req_ids:
            self._lwd_request_connections[req_id] = self._lwd_request_connection(req_id)
        if self.worker is None:
            return
        req_indices = np.array(
            [self.req_states.req_id_to_index[req_id] for req_id in req_ids],
            dtype=np.intp,
        )
        view = LwdCloudBatchView(
            req_ids=req_ids,
            idx_mapping_np=req_indices,
            num_scheduled_tokens=np.array(
                [scheduler_output.num_scheduled_tokens[req_id] for req_id in req_ids],
                dtype=np.int32,
            ),
            num_computed_tokens_np=np.array(
                [num_computed for _, num_computed in requests], dtype=np.int32
            ),
            prompt_len_np=self.req_states.prompt_len.np[req_indices],
            query_start_loc_np=np.array([], dtype=np.int32),
        )
        self.model_state.lwd_input_assembler.align_consumed(view)

    def _lwd_collect_down_payloads(
        self,
        batch: LwdDownBatch,
        input_batch: InputBatch,
    ) -> list[LwdDownPayload]:
        req_ids = list(input_batch.req_ids)
        request_connections = {
            req_id: self._lwd_request_connection(req_id) for req_id in req_ids
        }
        payloads = []
        for connection in sorted(set(request_connections.values())):
            connection_rows = batch.valid_rows & np.asarray(
                [request_connections[req_id] == connection for req_id in req_ids],
                dtype=np.bool_,
            )
            payload = self._lwd_down_builder.build(
                batch._replace(valid_rows=connection_rows, connection=connection)
            )
            if payload is not None:
                payloads.append(payload)
        return payloads

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        # Under PCP every PCP rank restores the global hidden states, so the
        # DOWN payload is collected on (PCP 0, TP 0) only: the rank the
        # executor reports and the data-plane endpoint sends from. The
        # endpoint of every connection of a DP is that leader rank (see
        # LwdParallelGroupsSpec), so no other rank has a payload to send.
        wire_endpoint = (
            get_tp_group().rank_in_group == 0 and get_pcp_group().rank_in_group == 0
        )
        if not wire_endpoint:
            return super().sample(hidden_states, input_batch, grammar_output)
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        valid_rows = input_batch.idx_mapping_np >= 0
        num_draft = input_batch.num_draft_tokens_per_req
        if num_draft is not None:
            num_draft = num_draft.copy()
        self.model_state.clear_lwd_sample_logits()
        sampler_output, num_sampled, num_rejected = super().sample(
            hidden_states, input_batch, grammar_output
        )
        logits = self.model_state.take_lwd_sample_logits()
        self._lwd_pending_down_payload = None
        if logits is not None:
            if logits.shape[0] != sample_hidden_states.shape[0]:
                raise RuntimeError("[LWD] captured logits do not match sampled rows")
            self._lwd_pending_down_payload = self._lwd_collect_down_payloads(
                LwdDownBatch(
                    sample_hidden_states=sample_hidden_states,
                    logits=logits,
                    sampled_token_ids=sampler_output.sampled_token_ids,
                    req_ids=list(input_batch.req_ids),
                    valid_rows=valid_rows,
                    num_draft_tokens_per_req=num_draft,
                    num_sampled_tokens=num_sampled,
                ),
                input_batch,
            )
        return sampler_output, num_sampled, num_rejected

    def take_lwd_pending_down_payload(self) -> list[LwdDownPayload] | None:
        payload = self._lwd_pending_down_payload
        self._lwd_pending_down_payload = None
        return payload

    def lwd_release_finished(self, finished_req_ids: list[str]) -> None:
        for req_id in finished_req_ids:
            self._lwd_request_connections.pop(req_id, None)
            req_index = self.req_states.req_id_to_index.get(req_id)
            if req_index is not None:
                self.model_state.next_prompt_embeds[req_index].zero_()


class LwdCloudModelRunnerV2(LwdCloudModelRunnerMixin, GPUModelRunner):
    def __init__(
        self, vllm_config: Any, device: torch.device, worker: Any = None
    ) -> None:
        super().__init__(vllm_config, device)
        self.init_lwd_cloud_runner(worker)
