# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.lwd.model_state import LwdCloudModelState
from vllm.v1.worker.gpu.lwd.mtp_speculator import LwdCloudMTPSpeculator


class _EmbeddingModel(torch.nn.Module):
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids.to(torch.float32).unsqueeze(-1)


def _batch(computed: int) -> InputBatch:
    buffers = InputBuffers(3, 4, torch.device("cpu"))
    buffers.input_ids[:4] = torch.tensor([0, 0, 7, 0])
    batch = InputBatch.make_dummy(1, 4, buffers)
    return replace(
        batch,
        req_ids=["r1"],
        idx_mapping=torch.tensor([2]),
        idx_mapping_np=np.array([2]),
        num_scheduled_tokens=np.array([3], dtype=np.int32),
        query_start_loc=torch.tensor([0, 3]),
        query_start_loc_np=np.array([0, 3], dtype=np.int32),
        seq_lens=torch.tensor([computed + 3]),
        num_computed_tokens_np=np.array([computed], dtype=np.int32),
        prefill_len_np=np.array([4], dtype=np.int32),
        prompt_len_np=np.array([4], dtype=np.int32),
        has_prefill=computed < 4,
    )


def _speculator() -> LwdCloudMTPSpeculator:
    speculator = LwdCloudMTPSpeculator.__new__(LwdCloudMTPSpeculator)
    speculator.max_num_tokens = 4
    speculator.dtype = torch.float32
    speculator.device = torch.device("cpu")
    speculator.input_buffers = InputBuffers(3, 4, speculator.device)
    speculator.input_buffers.input_ids[:4] = torch.tensor([0, 0, 7, 0])
    speculator.inputs_embeds = torch.zeros((4, 1))
    speculator.supports_mm_inputs = False
    speculator.hidden_states = torch.zeros((4, 1))
    speculator.model = _EmbeddingModel()
    speculator.pcp_manager = None
    speculator.model_state = LwdCloudModelState.__new__(LwdCloudModelState)
    speculator.model_state.remote_inputs_embeds = torch.tensor(
        [[1.0], [2.0], [3.0], [4.0]]
    )
    speculator.model_state.next_prompt_embeds = torch.tensor([[0.0], [0.0], [11.0]])
    speculator._lwd_draft_batch = None
    speculator._lwd_use_remote_embeds = False
    return speculator


def test_nonfinal_prefill_uses_shifted_remote_and_lookahead_embeddings() -> None:
    speculator = _speculator()
    batch = _batch(computed=0)
    speculator._lwd_draft_batch = batch

    speculator.on_prefill_begin(1)
    model_inputs = speculator._prepare_draft_model_inputs(
        speculator.input_buffers, 4, None
    )

    inputs_embeds = model_inputs["inputs_embeds"]
    assert inputs_embeds is not None
    assert speculator.inputs_embeds is not None
    assert inputs_embeds.squeeze(-1).tolist() == [2.0, 3.0, 11.0, 0.0]
    assert speculator.inputs_embeds.data_ptr() == inputs_embeds.data_ptr()
    speculator.on_prefill_end(1)


def test_pure_decode_keeps_native_token_input_path() -> None:
    speculator = _speculator()
    batch = _batch(computed=4)
    speculator._lwd_draft_batch = batch

    speculator.on_prefill_begin(1)
    model_inputs = speculator._prepare_draft_model_inputs(
        speculator.input_buffers, 4, None
    )

    input_ids = model_inputs["input_ids"]
    assert not speculator._lwd_use_remote_embeds
    assert model_inputs["inputs_embeds"] is None
    assert input_ids is not None
    assert input_ids.data_ptr() == speculator.input_buffers.input_ids.data_ptr()
    speculator.on_prefill_end(1)


def test_resumed_output_tokens_keep_native_embeddings() -> None:
    speculator = _speculator()
    speculator.input_buffers.input_ids[:2] = torch.tensor([7, 8])
    batch = replace(
        _batch(computed=3),
        num_scheduled_tokens=np.array([2], dtype=np.int32),
        num_tokens=2,
        num_tokens_after_padding=2,
        query_start_loc=torch.tensor([0, 2]),
        query_start_loc_np=np.array([0, 2], dtype=np.int32),
        seq_lens=torch.tensor([5]),
        prefill_len_np=np.array([5], dtype=np.int32),
        prompt_len_np=np.array([4], dtype=np.int32),
    )
    speculator._lwd_draft_batch = batch

    speculator.on_prefill_begin(1)
    model_inputs = speculator._prepare_draft_model_inputs(
        speculator.input_buffers, 2, None
    )

    inputs_embeds = model_inputs["inputs_embeds"]
    assert inputs_embeds is not None
    assert inputs_embeds.squeeze(-1).tolist() == [7.0, 8.0]
    speculator.on_prefill_end(1)


def test_replicated_draft_overlays_the_globally_staged_prompt_rows() -> None:
    """The Ascend draft runs replicated on the global batch. Under PCP the
    target staged the prompt embeddings in global rows, which are the draft's
    own rows; the rank-local buffer is not what the draft consumes."""
    speculator = _speculator()
    speculator.model_state.remote_inputs_embeds = torch.full((4, 1), -1.0)
    speculator.model_state.global_prompt_embeds = torch.tensor(
        [[1.0], [2.0], [3.0], [4.0]]
    )
    # A replicated draft has no partitioned draft batch of its own.
    speculator.pcp_manager = SimpleNamespace(draft_prefill_batch=None)
    speculator._lwd_draft_batch = _batch(computed=0)

    speculator.on_prefill_begin(1)

    assert speculator.inputs_embeds is not None
    assert speculator.inputs_embeds.squeeze(-1).tolist() == [2.0, 3.0, 11.0, 0.0]


def test_partition_following_draft_gathers_the_global_overlay() -> None:
    """A draft that follows the target's PCP partition runs on rank-local
    rows: the overlay is built in global rows, then gathered with the mapping
    the draft token ids were gathered with."""
    speculator = _speculator()
    speculator.model_state.global_prompt_embeds = torch.tensor(
        [[1.0], [2.0], [3.0], [4.0]]
    )
    local_rows = replace(
        _batch(computed=0),
        num_tokens=2,
        num_tokens_after_padding=2,
        query_start_loc=torch.tensor([0, 2]),
        query_start_loc_np=np.array([0, 2], dtype=np.int32),
    )
    speculator.pcp_manager = SimpleNamespace(
        draft_prefill_batch=local_rows, local_gather_idx=torch.tensor([2, 0])
    )
    speculator._lwd_draft_batch = _batch(computed=0)

    speculator.on_prefill_begin(1)
    model_inputs = speculator._prepare_draft_model_inputs(
        speculator.input_buffers, 2, None
    )

    # The global overlay is [2, 3, lookahead, 0]; the rank holds rows 2 and 0.
    inputs_embeds = model_inputs["inputs_embeds"]
    assert inputs_embeds is not None
    assert inputs_embeds.squeeze(-1).tolist() == [11.0, 2.0]
