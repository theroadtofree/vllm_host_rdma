# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4-family dedicated edge builders."""

from __future__ import annotations

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.models.deepseek_v4.common.vision import DeepseekV4Aligner, DeepseekV4ViT
from vllm.models.deepseek_v4.common.vl_model import (
    DeepseekV4ForConditionalGeneration,
    _make_deepseek_v4_vl_weights_mapper,
)
from vllm.models.deepseek_v4.nvidia.model import _make_deepseek_v4_weights_mapper
from vllm.models.deepseek_v41.nvidia.model import _linear_scale_param_name
from vllm.models.deepseek_v41.nvidia.model import (
    _make_deepseek_v4_weights_mapper as _make_deepseek_v41_weights_mapper,
)
from vllm.models.deepseek_v41.nvidia.vl_model import (
    DeepseekV41ForCausalLM,
)
from vllm.models.deepseek_v41.nvidia.vl_model import (
    _make_deepseek_v4_vl_weights_mapper as _make_deepseek_v41_vl_weights_mapper,
)

from .lwd_edge_model import LwdEdgeModel


def _build_deepseek_edge_language_model(
    vllm_config: VllmConfig,
    hf_to_vllm_mapper: WeightsMapper,
    prefix: str = "",
) -> LwdEdgeModel:
    config = vllm_config.model_config.hf_config
    quant_config = vllm_config.quant_config
    embed_tokens = VocabParallelEmbedding(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=maybe_prefix(prefix, "model.embed_tokens"),
    )
    lm_head = ParallelLMHead(
        config.vocab_size,
        config.hidden_size,
        prefix=maybe_prefix(prefix, "lm_head"),
    )
    return LwdEdgeModel(
        embed_tokens=embed_tokens,
        lm_head=lm_head,
        vocab_size=config.vocab_size,
        hf_to_vllm_mapper=hf_to_vllm_mapper,
    )


def _build_deepseek_v4_language_model(
    vllm_config: VllmConfig, prefix: str = ""
) -> LwdEdgeModel:
    config = vllm_config.model_config.hf_config
    expert_dtype = getattr(config, "expert_dtype", "fp4")
    return _build_deepseek_edge_language_model(
        vllm_config,
        _make_deepseek_v4_weights_mapper(expert_dtype),
        prefix,
    )


def _build_deepseek_v41_language_model(
    vllm_config: VllmConfig, prefix: str = ""
) -> LwdEdgeModel:
    config = vllm_config.model_config.hf_config
    expert_dtype = getattr(config, "expert_dtype", "fp4")
    return _build_deepseek_edge_language_model(
        vllm_config,
        _make_deepseek_v41_weights_mapper(
            expert_dtype,
            _linear_scale_param_name(vllm_config, expert_dtype),
        ),
        prefix,
    )


class LwdDeepseekV4EdgeModel(DeepseekV4ForConditionalGeneration):
    """Reuse native multimodal behavior without constructing decoder layers."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        model_config = vllm_config.model_config
        config = model_config.hf_config
        self.config = config
        self.multimodal_config = model_config.multimodal_config
        assert self.multimodal_config is not None

        image_enabled = (
            config.vision_n_layers > 0
            and self.multimodal_config.get_limit_per_prompt("image") > 0
        )
        with self._mark_tower_model(vllm_config, {"image"}):
            self.vision: DeepseekV4ViT | None = None
            self.aligner: DeepseekV4Aligner | None = None
            self.image_start: nn.Parameter | None = None
            self.image_end: nn.Parameter | None = None
            self.image_newline: nn.Parameter | None = None
            self.image_pad: nn.Parameter | None = None
            if image_enabled:
                self.vision = DeepseekV4ViT(config)
                self.aligner = DeepseekV4Aligner(config)
                for name in (
                    "image_start",
                    "image_end",
                    "image_newline",
                    "image_pad",
                ):
                    setattr(
                        self,
                        name,
                        nn.Parameter(
                            torch.empty(config.hidden_size, dtype=torch.float32)
                        ),
                    )
                self.vision.to(dtype=model_config.dtype)
                self.aligner.to(dtype=model_config.dtype)

        with self._mark_language_model(vllm_config):
            self.language_model = _build_deepseek_v4_language_model(
                vllm_config, maybe_prefix(prefix, "language_model")
            )
        text_mapper = self.language_model.hf_to_vllm_mapper
        self.language_model.hf_to_vllm_mapper = WeightsMapper()
        self.hf_to_vllm_mapper = _make_deepseek_v4_vl_weights_mapper(
            text_mapper, image_enabled
        )
        self._weights_finalized = False


class LwdDeepseekV41EdgeModel(DeepseekV41ForCausalLM):
    """Reuse native multimodal behavior without constructing decoder layers."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        model_config = vllm_config.model_config
        config = model_config.hf_config
        self.config = config
        self.multimodal_config = model_config.multimodal_config
        assert self.multimodal_config is not None

        with self._mark_tower_model(vllm_config, {"image"}):
            self.use_data_parallel = is_vit_use_data_parallel(config.vision_n_heads)
            self.vision = DeepseekV4ViT(config)
            self.aligner = DeepseekV4Aligner(config)
            self.image_start = nn.Parameter(
                torch.empty(config.hidden_size, dtype=torch.float32)
            )
            self.image_end = nn.Parameter(
                torch.empty(config.hidden_size, dtype=torch.float32)
            )
            self.image_newline = nn.Parameter(
                torch.empty(config.hidden_size, dtype=torch.float32)
            )
            self.vision.to(dtype=model_config.dtype)
            self.aligner.to(dtype=model_config.dtype)

        with self._mark_language_model(vllm_config):
            self.language_model = _build_deepseek_v41_language_model(
                vllm_config, maybe_prefix(prefix, "language_model")
            )
        self.language_model.hf_to_vllm_mapper = WeightsMapper()
        expert_dtype = getattr(config, "expert_dtype", "fp4")
        self.hf_to_vllm_mapper = _make_deepseek_v41_vl_weights_mapper(
            expert_dtype, _linear_scale_param_name(vllm_config, expert_dtype)
        )


def build_deepseek_v4_edge_model(
    vllm_config: VllmConfig,
) -> LwdDeepseekV4EdgeModel | LwdEdgeModel:
    if getattr(vllm_config.model_config.hf_config, "vision_n_layers", 0) == 0:
        return _build_deepseek_v4_language_model(vllm_config)
    return LwdDeepseekV4EdgeModel(vllm_config=vllm_config)


def build_deepseek_v41_edge_model(
    vllm_config: VllmConfig,
) -> LwdDeepseekV41EdgeModel:
    return LwdDeepseekV41EdgeModel(vllm_config=vllm_config)
