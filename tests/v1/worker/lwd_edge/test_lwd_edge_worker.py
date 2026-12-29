# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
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
from vllm.config.lwd import LwdConfig, LwdTopology
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.models.lwd.lwd_edge_model import LwdEdgeModel
from vllm.model_executor.models.lwd.lwd_edge_model_loader import LwdEdgeModelLoader
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.lwd_edge.lwd_edge_gpu_model_runner import LwdEdgeGPUModelRunner
from vllm.v1.worker.lwd_edge.lwd_edge_worker import LwdEdgeWorker

pytestmark = pytest.mark.skip_global_cleanup


class _Qwen3Config(PreTrainedConfig):
    model_type = "qwen3"


class _LinearHead(torch.nn.Linear):
    def __init__(self) -> None:
        super().__init__(4, 8, bias=False)
        self.quant_method = UnquantizedEmbeddingMethod()
        self.tp_size = 1


class _UnpinnedCpuGpuBuffer(CpuGpuBuffer):
    def __init__(self, *size: int | torch.SymInt, **kwargs: object) -> None:
        super().__init__(*size, pin_memory=False, **kwargs)


def _runner(tmp_path: Path) -> LwdEdgeGPUModelRunner:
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
    vllm_config = VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=SchedulerConfig(
            max_model_len=16,
            is_encoder_decoder=False,
            async_scheduling=False,
        ),
    )
    with (
        patch("vllm.utils.torch_utils.is_pin_memory_available", return_value=False),
        patch("vllm.v1.worker.gpu_model_runner.PIN_MEMORY", False),
        patch("vllm.v1.worker.gpu_input_batch.PIN_MEMORY", False),
        patch(
            "vllm.v1.worker.gpu_model_runner.CpuGpuBuffer",
            _UnpinnedCpuGpuBuffer,
        ),
        patch(
            "vllm.v1.utils.CpuGpuBuffer.copy_to_gpu",
            lambda self, n=None: self.gpu,
        ),
    ):
        return LwdEdgeGPUModelRunner(vllm_config, torch.device("cpu"))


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


@pytest.mark.parametrize("load_dummy_weights", [False, True])
def test_v1_load_model_uses_edge_loader_and_dummy_contract(
    tmp_path: Path,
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
    assert runner.get_supported_tasks() == ("generate",)
    assert runner.get_kv_cache_spec() == {}
    assert runner.runner_kind == "v1"


def _edge_config() -> LwdConfig:
    topology = LwdTopology.from_dict(
        {
            "deployment": {
                "scene": "edge_share",
                "edges_num": 1,
                "clouds_num": 1,
                "data_plane_comm": "host",
            },
            "feature_ctrl": {
                "scramble": {
                    "enable": False,
                    "custom_factor": None,
                },
            },
            "edges": [
                {
                    "id": 0,
                    "api": {"rpc_port": "10.0.0.1:8100"},
                    "dp": [{"dp_idx": 0, "addr": "10.0.0.1"}],
                }
            ],
            "clouds": [
                {
                    "id": 0,
                    "dp": [
                        {
                            "dp_idx": 0,
                            "addr": "10.0.0.2",
                            "ctrl_port": 5550,
                            "data_port": 5560,
                        }
                    ],
                }
            ],
            "instance_links": [{"edge": 0, "cloud": 0}],
        }
    )
    return LwdConfig.from_topology("test.yaml", "edge", 0, topology)


def test_cuda_auto_worker_selects_lwd_edge_only_for_edge_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "vllm._C_stable_libtorch",
        ModuleType("vllm._C_stable_libtorch"),
    )
    from vllm.platforms.cuda import CudaPlatformBase

    edge_config = VllmConfig(
        lwd_config=_edge_config(),
        device_config=DeviceConfig(device="cpu"),
    )
    native_config = VllmConfig(device_config=DeviceConfig(device="cpu"))

    CudaPlatformBase.check_and_update_config(edge_config)
    CudaPlatformBase.check_and_update_config(native_config)

    assert edge_config.parallel_config.worker_cls == (
        "vllm.v1.worker.lwd_edge.lwd_edge_worker.LwdEdgeWorker"
    )
    assert native_config.parallel_config.worker_cls == (
        "vllm.v1.worker.gpu_worker.Worker"
    )


def test_worker_reports_actual_v1_runner_kind(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    with patch("vllm.v1.worker.gpu_worker.HAS_TRITON", True):
        worker = LwdEdgeWorker(
            runner.vllm_config,
            local_rank=0,
            rank=0,
            distributed_init_method="file:///unused",
        )
    worker.model_runner = runner

    assert worker.lwd_model_runner_kind() == "v1"
