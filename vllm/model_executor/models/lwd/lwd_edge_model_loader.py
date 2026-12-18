# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model loader that constructs only the LWD edge module surface."""

from __future__ import annotations

from collections.abc import Callable

import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.utils.mem_utils import DeviceMemoryProfiler

from .deepseek_v4 import build_deepseek_v4_edge_model, build_deepseek_v41_edge_model
from .glm import build_glm5_next_edge_model, build_glm_moe_dsa_edge_model
from .glm5next import build_glm5next_edge_model
from .qwen3_5 import build_qwen35_edge_model

LwdEdgeBuilder = Callable[[VllmConfig], torch.nn.Module]
_BUILDERS: dict[str, LwdEdgeBuilder] = {
    "DeepseekV4ForCausalLM": build_deepseek_v4_edge_model,
    "DeepseekV4ForConditionalGeneration": build_deepseek_v4_edge_model,
    "DeepseekV41ForCausalLM": build_deepseek_v41_edge_model,
    "GlmMoeDsaForCausalLM": build_glm_moe_dsa_edge_model,
    "Glm5NextForCausalLM": build_glm5_next_edge_model,
    "Glm5NextForConditionalGeneration": build_glm5next_edge_model,
    "Qwen3_5ForConditionalGeneration": build_qwen35_edge_model,
}


class LwdEdgeModelLoader(BaseModelLoader):
    """Delegate weight IO while replacing full-model construction."""

    def __init__(self, load_config: LoadConfig, vllm_config: VllmConfig) -> None:
        super().__init__(load_config)
        self._delegate = get_model_loader(load_config)
        self._vllm_config = vllm_config

    def create_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str = "",
    ) -> torch.nn.Module:
        del prefix
        architecture = model_config.architecture
        try:
            builder = _BUILDERS[architecture]
        except KeyError:
            raise ValueError(
                f"No dedicated LWD edge builder for {architecture}"
            ) from None
        return builder(vllm_config)

    def download_model(self, model_config: ModelConfig) -> None:
        self._delegate.download_model(model_config)

    def load_weights(self, model: torch.nn.Module, model_config: ModelConfig) -> None:
        self._delegate.load_weights(model, model_config)


def load_lwd_edge_model(
    vllm_config: VllmConfig,
    load_dummy_weights: bool = False,
    model: torch.nn.Module | None = None,
) -> tuple[torch.nn.Module, int]:
    load_config = vllm_config.load_config
    if model is None and load_dummy_weights:
        load_config.load_format = "dummy"
    loader = LwdEdgeModelLoader(load_config, vllm_config)
    with DeviceMemoryProfiler() as memory:
        if model is None:
            model = loader.load_model(
                vllm_config=vllm_config,
                model_config=vllm_config.model_config,
            )
    return model, memory.consumed_memory
