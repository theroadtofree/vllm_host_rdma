# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.lwd import LwdConnectionId
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.lwd.cloud_input import (
    LwdCloudBatchView,
    LwdCloudInputAssembler,
    LwdPcpRowLayout,
    LwdPromptStage,
)
from vllm.v1.worker.gpu.lwd.pinned_staging import LwdPinnedStaging
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.pcp_manager import PCPManager
from vllm.v1.worker.gpu.states import RequestState


class LwdCloudModelStateMixin(DefaultModelState):
    pcp_manager: PCPManager | None = None
    """The runner's PCP manager, attached at KV cache initialization."""
    global_prompt_embeds: torch.Tensor | None = None
    """Prompt embeddings in global-batch rows; allocated under PCP only."""

    def init_lwd_cloud_state(self, enable_lookahead: bool) -> None:
        self.prompt_embeds_state = None
        self.remote_inputs_embeds = torch.zeros(
            (self.max_num_tokens, self.inputs_embeds_size),
            dtype=self.dtype,
            device=self.device,
        )
        self.next_prompt_embeds = torch.zeros(
            (self.max_num_reqs, self.inputs_embeds_size),
            dtype=self.dtype,
            device=self.device,
        )
        self.lwd_input_assembler = LwdCloudInputAssembler(
            device=self.device,
            hidden_size=self.inputs_embeds_size,
            max_num_tokens=self.max_num_tokens,
            enable_lookahead=enable_lookahead,
        )
        self._lwd_sample_logits: torch.Tensor | None = None
        self._lwd_req_indices: dict[str, int] = {}
        self._lwd_prompt_row_staging: LwdPinnedStaging | None = None
        if self.vllm_config.parallel_config.prefill_context_parallel_size > 1:
            self._init_lwd_pcp_buffers()

    def _init_lwd_pcp_buffers(self) -> None:
        """PCP plans and consumes the prompt window on the global batch, then
        maps its rows into the rank-local batch."""
        self.global_prompt_embeds = torch.zeros(
            (self.max_num_tokens, self.inputs_embeds_size),
            dtype=self.dtype,
            device=self.device,
        )
        self._lwd_prompt_row_staging = LwdPinnedStaging(
            dtype=torch.bool,
            min_capacity=self.max_num_tokens,
            device=self.device,
        )

    def bind_lwd_prompt_stage(
        self,
        prompt_stage: LwdPromptStage | None,
        request_connection: Callable[[str], LwdConnectionId] | None = None,
        up_src_ranks: dict[LwdConnectionId, int] | None = None,
        local_rank: int = 0,
    ) -> None:
        self.lwd_input_assembler.bind_prompt_stage(
            prompt_stage,
            request_connection,
            up_src_ranks,
            local_rank,
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        self.next_prompt_embeds[req_index].zero_()
        self._lwd_req_indices[new_req_data.req_id] = req_index
        payload = new_req_data.lwd_mrope_positions
        if not payload:
            return
        prompt_len = new_req_data.prompt_len
        if prompt_len <= 0:
            raise ValueError("[LWD] M-RoPE prompt length is missing")
        expected_numel = 3 * prompt_len
        if len(payload) != expected_numel * 8:
            raise ValueError(
                f"[LWD] invalid M-RoPE payload for {new_req_data.req_id}: "
                f"{len(payload)} != {expected_numel * 8}"
            )
        positions = torch.frombuffer(bytearray(payload), dtype=torch.int64).view(
            3, prompt_len
        )
        delta = int(positions.max().item()) + 1 - prompt_len
        if self.rope_state is not None:
            self.rope_state.update_prefill_positions(req_index, positions, delta)

    def remove_request(self, req_id: str) -> None:
        req_index = self._lwd_req_indices.pop(req_id, None)
        if req_index is not None:
            self.next_prompt_embeds[req_index].zero_()
        super().remove_request(req_id)

    def dummy_inputs_embeds(self, num_tokens: int) -> torch.Tensor:
        return self.remote_inputs_embeds[:num_tokens]

    @property
    def prompt_embeds_by_batch_rows(self) -> torch.Tensor:
        """This step's prompt embeddings in the rows a speculator's batch uses:
        the global batch rows under PCP, which is where the window is staged
        and where a replicated draft runs."""
        if self.global_prompt_embeds is not None:
            return self.global_prompt_embeds
        return self.remote_inputs_embeds

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        model_inputs["inputs_embeds"] = self.dummy_inputs_embeds(num_tokens)
        return model_inputs

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        del scheduled_encoder_inputs
        pcp_manager = self.pcp_manager
        if pcp_manager is not None:
            return self._prepare_pcp_inputs_embeds(input_batch, pcp_manager)
        num_tokens = input_batch.num_tokens
        prompt_len_np = req_states.prompt_len.np[input_batch.idx_mapping_np]
        view = LwdCloudBatchView(
            req_ids=list(input_batch.req_ids),
            idx_mapping_np=input_batch.idx_mapping_np,
            num_scheduled_tokens=input_batch.num_scheduled_tokens,
            num_computed_tokens_np=input_batch.num_computed_tokens_np,
            prompt_len_np=prompt_len_np,
            query_start_loc_np=input_batch.query_start_loc_np,
        )
        # The plan is built once and reused by the staging step below. A decode
        # step has no prompt rows, so it embeds the ids it already holds.
        plan = self.lwd_input_assembler.prompt_plan(view)
        if plan:
            # Prompt rows are replaced by the remote window; keep their local
            # embedding input from carrying a real token id.
            safe_input_ids = input_batch.input_ids[:num_tokens].clone()
            for window in plan:
                start = int(input_batch.query_start_loc_np[window.req_index])
                safe_input_ids[start : start + window.rows] = 0
            input_embeddings = self.model.embed_input_ids(safe_input_ids)
        else:
            input_embeddings = self.model.embed_input_ids(
                input_batch.input_ids[:num_tokens]
            )
        self.remote_inputs_embeds[:num_tokens].copy_(input_embeddings)
        self.lwd_input_assembler.stage_prompt_window(
            view,
            self.remote_inputs_embeds,
            self.next_prompt_embeds,
            input_batch.input_ids[:num_tokens],
            plan=plan,
        )
        return self.remote_inputs_embeds[: input_batch.num_tokens_after_padding]

    def _prepare_pcp_inputs_embeds(
        self,
        input_batch: InputBatch,
        pcp_manager: PCPManager,
    ) -> torch.Tensor:
        """Stage the prompt window on the PCP global batch and map its rows.

        The host stage accounts rows of the whole prompt, so the window is
        planned and consumed on the global batch; the rank-local rows then
        take theirs from it with the mapping the token ids were gathered
        with. Token ids stay rank-local: under PCP x TP vocabulary sharding
        the embedding lookup is a collective over each rank's own rows.
        """
        num_tokens = input_batch.num_tokens
        num_tokens_after_padding = input_batch.num_tokens_after_padding
        prompt_len_np = input_batch.prompt_len_np
        if prompt_len_np is None:
            raise ValueError("[LWD] the PCP batch carries no original prompt lengths")
        is_prompt_row = np.zeros(num_tokens_after_padding, dtype=np.bool_)
        safe_input_ids = input_batch.input_ids[:num_tokens].clone()
        for index, req_id in enumerate(input_batch.req_ids):
            del req_id
            start = int(input_batch.query_start_loc_np[index])
            end = int(input_batch.query_start_loc_np[index + 1])
            prompt_len = int(prompt_len_np[index])
            computed = int(input_batch.num_computed_tokens_np[index])
            prompt_rows = min(max(prompt_len - computed, 0), end - start)
            if prompt_rows > 0:
                safe_input_ids[start : start + prompt_rows] = 0
                is_prompt_row[start : start + prompt_rows] = True
        input_embeddings = self.model.embed_input_ids(safe_input_ids)
        self.remote_inputs_embeds[:num_tokens].copy_(input_embeddings)
        global_prompt_embeds = self.global_prompt_embeds
        assert global_prompt_embeds is not None
        view = LwdCloudBatchView.from_input_batch(
            pcp_manager.global_batch,
            LwdPcpRowLayout(pcp_manager.local_gather_idx, num_tokens),
        )
        self.lwd_input_assembler.stage_prompt_window(
            view,
            global_prompt_embeds,
            self.next_prompt_embeds,
            input_batch.input_ids[:num_tokens],
        )
        self._scatter_lwd_prompt_rows(input_batch, is_prompt_row)
        return self.remote_inputs_embeds[:num_tokens_after_padding]

    def _scatter_lwd_prompt_rows(
        self, input_batch: InputBatch, is_prompt_row: np.ndarray
    ) -> None:
        """Overwrite the rank-local prompt rows with the staged global rows."""
        pcp_manager = self.pcp_manager
        global_prompt_embeds = self.global_prompt_embeds
        staging = self._lwd_prompt_row_staging
        assert pcp_manager is not None and global_prompt_embeds is not None
        assert staging is not None
        num_tokens_after_padding = input_batch.num_tokens_after_padding
        staged = global_prompt_embeds.index_select(0, pcp_manager.local_gather_idx)
        assert staged.shape[0] == num_tokens_after_padding
        local_rows = self.remote_inputs_embeds[:num_tokens_after_padding]
        prompt_row = staging.stage_to_device(is_prompt_row, num_tokens_after_padding)
        local_rows.copy_(torch.where(prompt_row.unsqueeze(1), staged, local_rows))

    def capture_sample_logits(self, logits: torch.Tensor) -> None:
        self._lwd_sample_logits = logits

    def clear_lwd_sample_logits(self) -> None:
        self._lwd_sample_logits = None

    def take_lwd_sample_logits(self) -> torch.Tensor | None:
        return self._lwd_sample_logits


class LwdCloudModelState(LwdCloudModelStateMixin, DefaultModelState):
    def __init__(
        self,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.init_lwd_cloud_state(
            enable_lookahead=vllm_config.num_prefill_lookahead_tokens > 0
        )
