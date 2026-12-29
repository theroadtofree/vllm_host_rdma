# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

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
from vllm.config.engram import model_has_engram_layers
from vllm.config.model import ModelConfig
from vllm.config.multimodal import MultiModalConfig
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
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.lwd import model_runner as lwd_model_runner_module
from vllm.v1.worker.gpu.lwd.model_runner import (
    LwdCloudModelRunnerV2,
    _validate_lwd_v2_config,
)
from vllm.v1.worker.gpu.lwd.model_state import LwdCloudModelState
from vllm.v1.worker.gpu.lwd.mtp_speculator import LwdCloudMTPSpeculator
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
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


def test_lwd_v2_allows_pcp_for_text_models(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    config.parallel_config.prefill_context_parallel_size = 2

    _validate_lwd_v2_config(config)


def test_lwd_v2_pcp_rejects_dspark(tmp_path) -> None:
    """DSpark with PCP is not analysed for LWD yet; standard MTP is."""
    config = _dspark_config(tmp_path)
    config.parallel_config.prefill_context_parallel_size = 2

    with pytest.raises(ValueError, match="DSpark with PCP is deferred"):
        _validate_lwd_v2_config(config)


def test_lwd_v2_pcp_rejects_dynamic_membership(tmp_path) -> None:
    """Dynamic membership picks the early-recv endpoint by TP rank alone, which
    under PCP names the TP0 rank of every PCP group: not analysed for LWD."""
    config = VllmConfig(model_config=_model_config(tmp_path))
    config.parallel_config.prefill_context_parallel_size = 2
    topology = SimpleNamespace(dynamic_membership=True)
    config.lwd_config = SimpleNamespace(topology=topology)

    with pytest.raises(
        ValueError, match="dynamic membership with cloud PCP is deferred"
    ):
        _validate_lwd_v2_config(config)

    topology.dynamic_membership = False
    _validate_lwd_v2_config(config)


def _multimodal_pcp_config(tmp_path, *, language_model_only: bool) -> VllmConfig:
    config = VllmConfig(model_config=_model_config(tmp_path))
    config.model_config.multimodal_config = MultiModalConfig(
        language_model_only=language_model_only
    )
    config.parallel_config.prefill_context_parallel_size = 2
    return config


def test_lwd_v2_pcp_rejects_multimodal_inputs(tmp_path) -> None:
    config = _multimodal_pcp_config(tmp_path, language_model_only=False)

    with pytest.raises(ValueError, match="language-model-only"):
        _validate_lwd_v2_config(config)


def test_lwd_v2_pcp_allows_a_multimodal_model_run_as_language_model(
    tmp_path,
) -> None:
    # --language-model-only sets every modality limit to 0: the model has no
    # way to receive an MM input under PCP.
    config = _multimodal_pcp_config(tmp_path, language_model_only=True)

    _validate_lwd_v2_config(config)


def test_lwd_v2_pcp_allows_engram_layers(tmp_path) -> None:
    """V4.1 under PCP: the Ascend cloud hashes its rank-local rows and takes
    the edge's prompt hashes per rank, so Engram layers are no longer a
    reason to reject the configuration. Qwen4-Exp is the text-only model
    `model_has_engram_layers` recognizes with the fewest config fields."""
    config_cls = type(
        "_TestEngramConfig", (PreTrainedConfig,), {"model_type": "qwen4_exp"}
    )
    hf_config = config_cls(
        architectures=["Qwen4ExpForCausalLM"],
        hidden_size=2,
        vocab_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        text_config={"num_hidden_layers": 1, "ple_layer_ids": [1], "eos_token_id": 2},
    )
    hf_config.save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), enable_prompt_embeds=True, max_model_len=16
        )
    )
    config.parallel_config.prefill_context_parallel_size = 2
    assert model_has_engram_layers(config.model_config)

    _validate_lwd_v2_config(config)


def test_lwd_sample_collects_down_payload_on_the_pcp0_tp0_rank_only(
    monkeypatch,
) -> None:
    """Under PCP every PCP rank restores the global hidden states. Only
    (PCP 0, TP 0), the rank the executor reports and the endpoint sends from,
    collects the DOWN payload; the other ranks still sample."""
    pcp_group = SimpleNamespace(rank_in_group=1)
    monkeypatch.setattr(lwd_model_runner_module, "get_pcp_group", lambda: pcp_group)
    monkeypatch.setattr(
        lwd_model_runner_module,
        "get_tp_group",
        lambda: SimpleNamespace(rank_in_group=0),
    )
    native_sample = mock.Mock(return_value=(None, None, None))
    monkeypatch.setattr(GPUModelRunner, "sample", native_sample)
    runner = LwdCloudModelRunnerV2.__new__(LwdCloudModelRunnerV2)
    runner.vllm_config = SimpleNamespace(lwd_config=None)
    runner.model_state = mock.Mock()
    runner.model_state.take_lwd_sample_logits.return_value = None
    runner._lwd_pending_down_payload = "collected earlier"
    batch = InputBatch.make_dummy(1, 2, InputBuffers(1, 2, torch.device("cpu")))

    # The TP0 rank of another PCP slice samples and leaves the payload alone.
    runner.sample(torch.zeros(2, 1), batch, None)
    native_sample.assert_called_once()
    runner.model_state.clear_lwd_sample_logits.assert_not_called()
    assert runner._lwd_pending_down_payload == "collected earlier"

    # (PCP 0, TP 0) collects: it clears the captured logits first.
    pcp_group.rank_in_group = 0
    runner.sample(torch.zeros(2, 1), batch, None)
    runner.model_state.clear_lwd_sample_logits.assert_called_once()
    assert runner._lwd_pending_down_payload is None


@pytest.mark.parametrize("with_draft", [False, True], ids=["plain", "spec"])
def test_lwd_v2_structured_sampling_preserves_raw_logits(
    with_draft: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_logits = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.batch_sharder = None
    runner.model_state = SimpleNamespace(compute_sample_logits=lambda _: raw_logits)
    runner.structured_outputs_worker = mock.Mock()
    runner.structured_outputs_worker.apply_grammar_bitmask.side_effect = (
        lambda logits, *args: logits.fill_(float("-inf"))
    )
    runner.sampler = mock.Mock(
        return_value=SimpleNamespace(num_sampled=None, num_rejected=None)
    )
    runner.rejection_sampler = None
    runner.speculator = None
    input_batch = SimpleNamespace(
        logits_indices=torch.tensor([0, 1]),
        num_reqs=1 if with_draft else 2,
        num_draft_tokens=0,
    )
    grammar_output = SimpleNamespace(
        structured_output_request_ids=["structured"],
        grammar_bitmask=np.full((1, 1), -1, dtype=np.int32),
        num_acceptable_drafts=[0],
    )
    if with_draft:
        input_batch.num_draft_tokens = 1
        input_batch.req_ids = ["structured"]
        input_batch.num_draft_tokens_per_req = np.array([1], dtype=np.int32)
        input_batch.expanded_local_pos = torch.tensor([0, 1])
        input_batch.cu_num_logits = torch.tensor([0, 2])
        runner.rejection_sampler = runner.sampler
        runner.speculator = SimpleNamespace(draft_logits=torch.zeros(1, 6))
        monkeypatch.setattr(
            "vllm.utils.torch_utils.is_pin_memory_available", lambda: False
        )

    runner.sample(torch.zeros(2, 6), input_batch, grammar_output)

    torch.testing.assert_close(
        raw_logits, torch.arange(12, dtype=torch.float32).reshape(2, 6)
    )
    sampled_logits = runner.sampler.call_args.args[0]
    assert sampled_logits is not raw_logits
    assert torch.isneginf(sampled_logits).all()


def test_lwd_v2_plain_sampling_reuses_raw_logits() -> None:
    raw_logits = torch.arange(6, dtype=torch.float32).reshape(1, 6)
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.batch_sharder = None
    runner.model_state = SimpleNamespace(compute_sample_logits=lambda _: raw_logits)
    runner.sampler = mock.Mock(
        return_value=SimpleNamespace(num_sampled=None, num_rejected=None)
    )
    runner.rejection_sampler = None
    runner.speculator = None
    input_batch = SimpleNamespace(
        logits_indices=torch.tensor([0]), num_reqs=1, num_draft_tokens=0
    )

    runner.sample(torch.zeros(1, 6), input_batch, None)

    assert runner.sampler.call_args.args[0] is raw_logits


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
    assert config.speculative_config is not None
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
