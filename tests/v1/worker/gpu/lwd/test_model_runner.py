# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import numpy as np
import pytest
import torch
from transformers import PreTrainedConfig

from vllm.config import (
    CUDAGraphMode,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.model import ModelConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.distributed.parallel_state import (
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.lwd.model_runner import (
    LwdCloudModelRunnerV2,
    _validate_lwd_v2_config,
)
from vllm.v1.worker.gpu.lwd.model_state import LwdCloudModelState
from vllm.v1.worker.gpu.lwd.mtp_speculator import LwdCloudMTPSpeculator
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.worker_base import WorkerBase


class _EmbeddingModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_input_ids_arg: torch.Tensor | None = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.embed_input_ids_arg = input_ids
        return input_ids.to(torch.bfloat16).unsqueeze(-1).repeat(1, 2)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * 2


class _CustomStateModel(_EmbeddingModel):
    def get_model_state_cls(self) -> type[DefaultModelState]:
        return DefaultModelState


class _PromptStage:
    def __init__(self, received: int, hidden_size: int = 2) -> None:
        self.received = received
        self.hidden_size = hidden_size
        self.host = torch.zeros(received * hidden_size, dtype=torch.bfloat16)
        self.consumed = 0

    def take_req(self, req_id: str) -> "_PromptStage":
        return self

    def segment_for(self, req_id: str, n_rows: int) -> tuple[int, int, int]:
        return self.consumed * self.hidden_size, n_rows * self.hidden_size, 0

    def consume(self, req_id: str, n_rows: int) -> None:
        self.consumed += n_rows

    def consumed_rows(self, req_id: str) -> int:
        return self.consumed

    def recv_rows(self, req_id: str) -> int:
        return self.received

    def rewind_consumed(self, req_id: str, to_rows: int) -> bool:
        if to_rows < 0 or to_rows > self.consumed:
            raise ValueError("rewind target outside consumed rows")
        self.consumed = to_rows
        return True

    def skip_consumed(self, req_id: str, to_rows: int) -> bool:
        if to_rows < self.consumed or to_rows > self.received:
            raise ValueError("skip target outside arrival window")
        self.consumed = to_rows
        return True


def _model_config(tmp_path, model_type: str = "qwen3") -> ModelConfig:
    config_cls = type("_TestConfig", (PreTrainedConfig,), {"model_type": model_type})
    hf_config = config_cls(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=2,
        vocab_size=8,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
    )
    hf_config.save_pretrained(tmp_path)
    return ModelConfig(model=str(tmp_path), enable_prompt_embeds=True, max_model_len=16)


def _new_request_output(req_id: str, computed: int) -> SchedulerOutput:
    prompt_token_ids = [0, 1, 2, 3]
    new_request = NewRequestData(
        req_id=req_id,
        prompt_token_ids=prompt_token_ids,
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        block_ids=([],),
        num_computed_tokens=computed,
        lora_request=None,
        prefill_token_ids=prompt_token_ids,
    )
    return SchedulerOutput(
        scheduled_new_reqs=[new_request],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={req_id: 2},
        total_num_scheduled_tokens=2,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def _dspark_config(tmp_path) -> VllmConfig:
    speculative_config = SpeculativeConfig(
        method="draft_model",
        target_model_config=_model_config(tmp_path),
        target_parallel_config=ParallelConfig(),
        model=str(tmp_path),
        num_speculative_tokens=2,
    )
    speculative_config.method = "dspark"
    return VllmConfig(
        model_config=_model_config(tmp_path),
        speculative_config=speculative_config,
    )


@pytest.fixture
def distributed_runtime(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "29519")
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(backend="gloo")
        initialize_model_parallel()
        yield
        destroy_model_parallel()


def test_lwd_v2_rejects_deferred_context_parallelism() -> None:
    config = VllmConfig()
    config.parallel_config.prefill_context_parallel_size = 2

    with pytest.raises(ValueError, match="PCP support is deferred"):
        _validate_lwd_v2_config(config)


def test_lwd_v2_rejects_batch_sharded_sampling() -> None:
    config = VllmConfig()
    config.parallel_config.enable_batch_sharded_sampling = True

    with pytest.raises(ValueError, match="batch-sharded sampling"):
        _validate_lwd_v2_config(config)


def test_lwd_v2_engram_allows_eager(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    config.model_config.hf_text_config.engram_layer_ids = [1]
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE

    _validate_lwd_v2_config(config)


@pytest.mark.parametrize("mode", [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
def test_lwd_v2_engram_allows_cudagraphs(tmp_path, mode: CUDAGraphMode) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    config.model_config.hf_text_config.engram_layer_ids = [1]
    config.compilation_config.cudagraph_mode = mode

    _validate_lwd_v2_config(config)


def test_lwd_v2_allows_eager_dspark(tmp_path) -> None:
    config = _dspark_config(tmp_path)
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE

    _validate_lwd_v2_config(config)


def test_lwd_v2_dspark_allows_cudagraphs(tmp_path) -> None:
    config = _dspark_config(tmp_path)
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL

    _validate_lwd_v2_config(config)


def test_lwd_v2_rejects_dspark_adaptive_verification(tmp_path) -> None:
    config = _dspark_config(tmp_path)
    config.speculative_config.enable_adaptive_verification = True

    with pytest.raises(ValueError, match="adaptive verification is deferred"):
        _validate_lwd_v2_config(config)


def test_lwd_runner_selects_default_lwd_state(tmp_path, distributed_runtime) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    runner = LwdCloudModelRunnerV2(config, torch.device("cpu"))
    runner.model = _EmbeddingModel()

    state = runner.create_model_state()

    assert type(state) is LwdCloudModelState


def test_lwd_runner_maps_custom_default_state(tmp_path, distributed_runtime) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    runner = LwdCloudModelRunnerV2(config, torch.device("cpu"))
    runner.model = _CustomStateModel()

    state = runner.create_model_state()

    assert type(state) is LwdCloudModelState


def test_lwd_runner_selects_lwd_mtp_speculator(tmp_path, distributed_runtime) -> None:
    speculative_config = SpeculativeConfig(
        method="draft_model",
        target_model_config=_model_config(tmp_path),
        target_parallel_config=ParallelConfig(),
        model=str(tmp_path),
        num_speculative_tokens=1,
    )
    speculative_config.method = "mtp"
    config = VllmConfig(
        model_config=_model_config(tmp_path),
        speculative_config=speculative_config,
    )

    runner = LwdCloudModelRunnerV2(config, torch.device("cpu"))

    assert isinstance(runner.speculator, LwdCloudMTPSpeculator)


def test_lwd_runner_binds_prompt_stage_with_torch_global_rank(
    tmp_path, distributed_runtime
) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    runner = LwdCloudModelRunnerV2(config, torch.device("cpu"))
    runner.model = _EmbeddingModel()
    runner.worker = WorkerBase(
        vllm_config=config,
        local_rank=0,
        rank=7,
        distributed_init_method="",
    )

    runner.load_model(model=runner.model)

    assert runner.model_state.lwd_input_assembler._local_rank == 0


@pytest.mark.parametrize(
    ("consumed", "computed"),
    [(3, 0), (1, 2)],
    ids=["preemption-rewind", "prefix-readmission-skip"],
)
def test_lwd_runner_aligns_resumed_new_request(
    tmp_path, distributed_runtime, consumed: int, computed: int
) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    runner = LwdCloudModelRunnerV2(config, torch.device("cpu"))
    runner.model = _EmbeddingModel()
    runner.worker = WorkerBase(
        vllm_config=config,
        local_rank=0,
        rank=0,
        distributed_init_method="",
    )
    runner.load_model(model=runner.model)
    stage = _PromptStage(received=4)
    runner.model_state.bind_lwd_prompt_stage(stage, runner._lwd_request_connection)
    scheduler_output = _new_request_output("r1", computed)

    stage.consume("r1", consumed)
    runner.req_states.add_request(
        req_id="r1",
        prompt_len=4,
        all_token_ids=[0, 1, 2, 3],
        num_computed_tokens=computed,
        max_tokens=1,
    )
    runner.update_requests(scheduler_output)

    assert stage.consumed_rows("r1") == computed


def test_lwd_resume_uses_prompt_boundary_for_remote_rows(
    tmp_path, distributed_runtime
) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    runner = LwdCloudModelRunnerV2(config, torch.device("cpu"))
    runner.model = _EmbeddingModel()
    runner.worker = WorkerBase(
        vllm_config=config,
        local_rank=0,
        rank=0,
        distributed_init_method="",
    )
    runner.load_model(model=runner.model)
    stage = _PromptStage(received=4)
    stage.host.copy_(torch.arange(1, 9, dtype=torch.bfloat16))
    runner.model_state.bind_lwd_prompt_stage(stage, runner._lwd_request_connection)
    runner.req_states.add_request(
        req_id="r1",
        prompt_len=4,
        all_token_ids=[0, 1, 2, 3, 7],
        num_computed_tokens=0,
        max_tokens=1,
    )
    req_index = runner.req_states.req_id_to_index["r1"]
    batch = InputBatch.make_dummy(1, 4, runner.input_buffers)
    batch = replace(
        batch,
        req_ids=["r1"],
        idx_mapping=torch.tensor([req_index]),
        idx_mapping_np=np.array([req_index], dtype=np.intp),
        num_scheduled_tokens=np.array([4], dtype=np.int32),
        query_start_loc=torch.tensor([0, 4]),
        query_start_loc_np=np.array([0, 4], dtype=np.int32),
        seq_lens=torch.tensor([4]),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        prefill_len_np=np.array([5], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([0], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        has_prefill=True,
    )

    inputs_embeds = runner.model_state.prepare_inputs_embeds(
        {}, batch, runner.req_states
    )

    assert inputs_embeds.view(4, 2).tolist() == stage.host.view(4, 2).tolist()
    assert stage.consumed_rows("r1") == 4
    assert runner.model_state.next_prompt_embeds[req_index].tolist() == [0.0, 0.0]
    # Prompt rows are masked in a private copy, so the batch's ids stay intact.
    assert (
        runner.model_state.model.embed_input_ids_arg.data_ptr()
        != batch.input_ids.data_ptr()
    )

    next_step = SchedulerOutput.make_empty()
    next_step.scheduled_cached_reqs = CachedRequestData(
        req_ids=["r1"],
        resumed_req_ids=set(),
        new_token_ids=[],
        all_token_ids={},
        new_block_ids=[None],
        num_computed_tokens=[4],
        num_output_tokens=[1],
    )
    next_step.num_scheduled_tokens = {"r1": 1}
    next_step.total_num_scheduled_tokens = 1
    runner.update_requests(next_step)
    runner.input_buffers.input_ids[0] = 7
    batch = replace(
        batch,
        num_scheduled_tokens=np.array([1], dtype=np.int32),
        num_tokens=1,
        num_tokens_after_padding=1,
        query_start_loc=torch.tensor([0, 1]),
        query_start_loc_np=np.array([0, 1], dtype=np.int32),
        seq_lens=torch.tensor([5]),
        num_computed_tokens_np=np.array([4], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([4], dtype=np.int32),
    )

    inputs_embeds = runner.model_state.prepare_inputs_embeds(
        {}, batch, runner.req_states
    )

    assert inputs_embeds.tolist() == [[7.0, 7.0]]
    assert stage.consumed_rows("r1") == 4
    # Decode has no prompt rows: the batch's ids go to the embedding as-is.
    assert (
        runner.model_state.model.embed_input_ids_arg.data_ptr()
        == batch.input_ids.data_ptr()
    )
