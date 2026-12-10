# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash multimodal model surface for LWD edge execution."""

from __future__ import annotations

from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.glm5next.common.model import (
    _VISION_RMS_NORM_EPS,
    Glm5NextForConditionalGeneration,
)
from vllm.models.glm5next.common.multimodal import Glm5NextVisionTransformer

from .lwd_edge_model import LwdEdgeModel


class LwdGlm5NextEdgeModel(Glm5NextForConditionalGeneration):
    """Reuse native multimodal behavior without constructing decoder layers."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        multimodal_config = vllm_config.model_config.multimodal_config
        assert multimodal_config is not None
        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = (
            multimodal_config.is_multimodal_pruning_enabled()
        )

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Glm5NextVisionTransformer(
                config.text_config,
                config.vision_config,
                norm_eps=_VISION_RMS_NORM_EPS,
                quant_config=None,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            text_config = config.text_config
            embed_tokens = VocabParallelEmbedding(
                text_config.vocab_size,
                text_config.hidden_size,
                prefix=maybe_prefix(prefix, "language_model.model.embed_tokens"),
            )
            lm_head = ParallelLMHead(
                text_config.vocab_size,
                text_config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "language_model.lm_head"),
            )
            self.language_model = LwdEdgeModel(
                embed_tokens=embed_tokens,
                lm_head=lm_head,
                vocab_size=text_config.vocab_size,
            )


def build_glm5next_edge_model(vllm_config: VllmConfig) -> LwdGlm5NextEdgeModel:
    return LwdGlm5NextEdgeModel(vllm_config=vllm_config)
