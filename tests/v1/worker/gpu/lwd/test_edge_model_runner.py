# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from transformers import PreTrainedConfig

from vllm.config import (
    DeviceConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.models.lwd.lwd_edge_model import LwdEdgeModel
from vllm.model_executor.models.lwd.lwd_edge_model_loader import LwdEdgeModelLoader
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor
from vllm.v1.worker.gpu.lwd.edge_model_runner import LwdEdgeGPUModelRunnerV2
from vllm.v1.worker.lwd_edge.lwd_edge_gpu_model_runner import LwdEdgeGPUModelRunner
from vllm.v1.worker.lwd_edge.lwd_edge_worker import (
    LwdEdgeWorker,
    _resolve_lwd_edge_model_runner_cls,
)

pytestmark = pytest.mark.skip_global_cleanup


class _Qwen3Config(PreTrainedConfig):
    model_type = "qwen3"


class _LinearHead(torch.nn.Linear):
    def __init__(self) -> None:
        super().__init__(4, 8, bias=False)
        self.quant_method = UnquantizedEmbeddingMethod()
        self.tp_size = 1


@pytest.fixture
def single_rank(tmp_path: Path) -> Iterator[None]:
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{tmp_path / 'store'}",
            local_rank=-1,
            backend="gloo",
        )
        ensure_model_parallel_initialized(1, 1)
        yield
        destroy_model_parallel()
        destroy_distributed_environment()


def _vllm_config(tmp_path: Path) -> VllmConfig:
    hf_config = _Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=4,
        vocab_size=8,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
    )
    hf_config.save_pretrained(tmp_path)
    model_config = ModelConfig(model=str(tmp_path), max_model_len=16)
    return VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=SchedulerConfig(
            max_model_len=16,
            is_encoder_decoder=False,
            async_scheduling=False,
        ),
    )


def _load_tiny_model(
    self: LwdEdgeModelLoader,
    vllm_config: VllmConfig,
    model_config: ModelConfig,
) -> LwdEdgeModel:
    del self, model_config
    with set_current_vllm_config(vllm_config):
        return LwdEdgeModel(
            embed_tokens=torch.nn.Embedding(8, 4),
            lm_head=_LinearHead(),
            vocab_size=8,
        )


def _runner(tmp_path: Path) -> LwdEdgeGPUModelRunnerV2:
    with patch(
        "torch.cuda.Stream",
        lambda device=None: torch.Stream(device="cpu"),
    ):
        return LwdEdgeGPUModelRunnerV2(_vllm_config(tmp_path), torch.device("cpu"))


@pytest.mark.parametrize("load_dummy_weights", [False, True])
def test_v2_loads_edge_model_without_native_model_state(
    tmp_path: Path,
    single_rank: None,
    monkeypatch: pytest.MonkeyPatch,
    load_dummy_weights: bool,
) -> None:
    runner = _runner(tmp_path)
    monkeypatch.setattr(LwdEdgeModelLoader, "load_model", _load_tiny_model)
    monkeypatch.setattr(
        "vllm.utils.mem_utils.current_platform.get_current_memory_usage",
        lambda device=None: 0,
    )

    runner.load_model(load_dummy_weights=load_dummy_weights)

    assert isinstance(runner.model, LwdEdgeModel)
    assert runner.load_config.load_format == ("dummy" if load_dummy_weights else "auto")
    assert not hasattr(runner, "model_state")
    assert runner.sampler is None
    assert runner.get_supported_tasks() == ("generate",)
    assert runner.get_kv_cache_spec() == {}
    assert runner.runner_kind == "v2"


def test_v2_accepts_empty_kv_and_rejects_allocated_tensors(
    tmp_path: Path, single_rank: None
) -> None:
    runner = _runner(tmp_path)
    empty = KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    nonempty = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[
            KVCacheTensor(size=16, layers=["layer"], layer_stride=16, block_stride=16)
        ],
        kv_cache_groups=[],
    )

    runner.initialize_kv_cache(empty, is_profiling=False)
    assert runner.kv_cache_config is empty
    assert runner.kv_caches == []
    with pytest.raises(ValueError, match="empty KV"):
        runner.initialize_kv_cache(nonempty, is_profiling=True)


def test_worker_selects_matching_native_runner_version() -> None:
    v1_cls = _resolve_lwd_edge_model_runner_cls(False)
    v2_cls = _resolve_lwd_edge_model_runner_cls(True)

    assert v1_cls is LwdEdgeGPUModelRunner
    assert v1_cls.runner_kind == "v1"
    assert v2_cls is LwdEdgeGPUModelRunnerV2
    assert v2_cls.runner_kind == "v2"


def test_worker_reports_actual_v2_runner_kind(
    tmp_path: Path, single_rank: None
) -> None:
    runner = _runner(tmp_path)
    with patch("vllm.v1.worker.gpu_worker.HAS_TRITON", True):
        worker = LwdEdgeWorker(
            runner.vllm_config,
            local_rank=0,
            rank=0,
            distributed_init_method="file:///unused",
        )
    worker.model_runner = runner

    assert worker.lwd_model_runner_kind() == "v2"
