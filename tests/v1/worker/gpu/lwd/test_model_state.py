# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_cloud_input import _PromptStage
from transformers import PreTrainedConfig

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.model import ModelConfig
from vllm.v1.worker.gpu import pcp_manager as pcp_manager_module
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.lwd.model_state import LwdCloudModelState
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.pcp_manager import PCPManager

_PCP_SIZE = 2
_MAX_NUM_TOKENS = 16


class _EmbeddingModel(torch.nn.Module):
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids.to(torch.bfloat16)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * 2


class _RowEmbeddingModel(torch.nn.Module):
    """Every row of the embedding repeats the row's token id."""

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids.to(torch.float32).unsqueeze(1).expand(-1, 2).clone()


class _Qwen3Config(PreTrainedConfig):
    model_type = "qwen3"


def _model_config(tmp_path) -> ModelConfig:
    hf_config = _Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=2,
        vocab_size=8,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
    )
    hf_config.model_type = "qwen3"
    hf_config.save_pretrained(tmp_path)
    return ModelConfig(model=str(tmp_path), enable_prompt_embeds=True, max_model_len=16)


def test_lwd_state_owns_fixed_buffers_and_captures_logits(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    state = LwdCloudModelState(config, _EmbeddingModel(), None, torch.device("cpu"))

    assert state.prompt_embeds_state is None
    assert state.global_prompt_embeds is None
    assert state.prompt_embeds_by_batch_rows is state.remote_inputs_embeds
    dummy_ptr = state.dummy_inputs_embeds(1).data_ptr()
    assert dummy_ptr == state.remote_inputs_embeds.data_ptr()

    logits = state.compute_sample_logits(torch.tensor([1.0, 2.0]))
    assert logits.tolist() == [2.0, 4.0]
    assert state.take_lwd_sample_logits() is logits

    state.clear_lwd_sample_logits()
    assert state.take_lwd_sample_logits() is None


def test_lwd_state_prepares_dummy_embeds_without_local_mm_inputs(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    state = LwdCloudModelState(config, _EmbeddingModel(), None, torch.device("cpu"))
    assert not state.supports_mm_inputs
    assert state.prompt_embeds_state is None

    model_inputs = state.prepare_dummy_inputs(num_reqs=1, num_tokens=3)

    inputs_embeds = model_inputs["inputs_embeds"]
    assert inputs_embeds.shape == (3, 2)
    assert inputs_embeds.data_ptr() == state.remote_inputs_embeds.data_ptr()


def test_default_state_delegates_sample_logits_to_model(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    state = DefaultModelState(config, _EmbeddingModel(), None, torch.device("cpu"))

    logits = state.compute_sample_logits(torch.tensor([1.0, 2.0]))

    assert logits.tolist() == [2.0, 4.0]


def _copy_to_cpu(value, device=None, dtype=None, out=None):
    tensor = torch.as_tensor(value)
    return out.copy_(tensor) if out is not None else tensor


def _pcp_state(tmp_path, prompt_rows: int) -> tuple[LwdCloudModelState, _PromptStage]:
    """An LWD state whose cloud runs PCP, with a host stage of whole-prompt
    rows: row `i` holds `[100 + 2i, 101 + 2i]`."""
    config = VllmConfig(model_config=_model_config(tmp_path))
    config.parallel_config.prefill_context_parallel_size = _PCP_SIZE
    state = LwdCloudModelState.__new__(LwdCloudModelState)
    state.vllm_config = config
    state.device = torch.device("cpu")
    state.dtype = torch.float32
    state.max_num_tokens = _MAX_NUM_TOKENS
    state.max_num_reqs = 4
    state.inputs_embeds_size = 2
    state.model = _RowEmbeddingModel()
    state.init_lwd_cloud_state(enable_lookahead=False)
    host = torch.arange(100, 100 + 2 * prompt_rows, dtype=torch.float32)
    state.lwd_input_assembler.bind_prompt_stage(_PromptStage(host, 2))
    return state, state.lwd_input_assembler.prompt_stage


def _pcp_local_batch(
    state: LwdCloudModelState,
    pcp_rank: int,
    requests: list[tuple[str, int, int, int]],
    padded_tokens: int | None,
    monkeypatch,
) -> InputBatch:
    """The batch PCP rank `pcp_rank` runs for `(req_id, prompt_len,
    computed, scheduled)` requests, partitioned by a real PCP manager. Token
    ids are the global row index plus one, so a rank-local embedding of a
    row is recognizable; `padded_tokens` adds graph padding."""
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    num_reqs = len(requests)
    num_tokens = sum(request[3] for request in requests)
    buffers = InputBuffers(4, _MAX_NUM_TOKENS, state.device)
    batch = InputBatch.make_dummy(num_reqs, num_tokens, buffers, is_padding=False)
    scheduled = np.array([request[3] for request in requests], dtype=np.int32)
    computed = np.array([request[2] for request in requests], dtype=np.int32)
    prefill_len = np.array([request[1] for request in requests], dtype=np.int32)
    query_start_loc_np = np.concatenate(([0], np.cumsum(scheduled))).astype(np.int32)
    buffers.query_start_loc[: num_reqs + 1] = torch.from_numpy(query_start_loc_np)
    buffers.input_ids[:num_tokens] = torch.arange(1, num_tokens + 1)
    is_prefilling = computed < prefill_len
    global_batch = replace(
        batch,
        req_ids=[request[0] for request in requests],
        num_scheduled_tokens=scheduled,
        query_start_loc=buffers.query_start_loc[: num_reqs + 1],
        query_start_loc_np=query_start_loc_np,
        num_computed_tokens_np=computed,
        prefill_len_np=prefill_len,
        prompt_len_np=prefill_len,
        num_computed_prefill_tokens_np=np.minimum(computed, prefill_len),
        is_prefilling_np=is_prefilling,
        has_prefill=bool(is_prefilling.any()),
        input_ids=buffers.input_ids[:num_tokens],
        positions=buffers.positions[:num_tokens],
        is_padding=buffers.is_padding[:num_tokens],
        num_tokens=num_tokens,
        num_tokens_after_padding=num_tokens,
    )
    state.pcp_manager = PCPManager(
        pcp_world_size=_PCP_SIZE,
        pcp_rank=pcp_rank,
        device=state.device,
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=_MAX_NUM_TOKENS,
    )
    return state.pcp_manager.partition_batch(
        global_batch,
        BatchExecutionDescriptor(
            cg_mode=(
                CUDAGraphMode.NONE if padded_tokens is None else CUDAGraphMode.PIECEWISE
            ),
            num_tokens=num_tokens if padded_tokens is None else padded_tokens,
            num_reqs=num_reqs,
        ),
    )


def test_pcp_state_stages_the_window_globally_and_scatters_rank_local_rows(
    tmp_path, monkeypatch
) -> None:
    """PCP=2 gives a rank the head and the tail chunk of each prefill
    (DualChunkSwap). The window is planned and consumed on the whole prompt,
    then every rank-local prompt row takes its global row; decode and padding
    rows keep their rank-local embedding."""
    state, stage = _pcp_state(tmp_path, prompt_rows=8)

    # Rows 0-3 of the prompt: rank 0 holds chunk 0 (row 0) and chunk 3 (row 3).
    local = _pcp_local_batch(
        state, 0, [("r1", 8, 0, 4)], padded_tokens=None, monkeypatch=monkeypatch
    )
    state.prepare_inputs_embeds({}, local, None)
    assert local.req_ids == ["r1", "r1"]
    assert stage.consumed == 4
    assert state.remote_inputs_embeds[:2].tolist() == [[100.0, 101.0], [106.0, 107.0]]

    # Rows 4-7 plus a decode of r2, padded to 5 rows. Decodes come first on
    # the rank; r2's row keeps its own token embedding (token id 5).
    local = _pcp_local_batch(
        state,
        0,
        [("r1", 8, 4, 4), ("r2", 4, 4, 1)],
        padded_tokens=5,
        monkeypatch=monkeypatch,
    )
    state.prepare_inputs_embeds({}, local, None)
    assert local.req_ids == ["r2", "r1", "r1"]
    assert stage.consumed == 8
    global_prompt_embeds = state.global_prompt_embeds
    assert global_prompt_embeds is not None
    assert global_prompt_embeds[:4].tolist() == [
        [108.0, 109.0],
        [110.0, 111.0],
        [112.0, 113.0],
        [114.0, 115.0],
    ]
    assert state.remote_inputs_embeds[:5].tolist() == [
        [5.0, 5.0],
        [108.0, 109.0],
        [114.0, 115.0],
        [0.0, 0.0],
        [0.0, 0.0],
    ]


def test_pcp_state_fails_fast_when_the_stage_left_the_planned_window(
    tmp_path, monkeypatch
) -> None:
    """The stage position is checked against the global window: a stage that
    ran ahead of what the scheduler planned is an error, not a silent shift."""
    state, stage = _pcp_state(tmp_path, prompt_rows=8)
    stage.consumed = 1
    local = _pcp_local_batch(
        state, 0, [("r1", 8, 0, 4)], padded_tokens=None, monkeypatch=monkeypatch
    )

    with pytest.raises(RuntimeError, match="stage position mismatch"):
        state.prepare_inputs_embeds({}, local, None)
