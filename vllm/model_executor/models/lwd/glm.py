# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM dedicated edge builders.

The edge of GLM-5.2/5.3 (``glm_moe_dsa``) and of the text-only GLM-5.3-Flash
checkpoint (``glm5_next``) needs the token embedding and the output head
only. Both name them the way DeepSeek does. The multimodal GLM-5.3-Flash
checkpoint is built by ``glm5next``, with its vision tower.
"""

from __future__ import annotations

from vllm.config import VllmConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix

from .lwd_edge_model import LwdEdgeModel

# Some checkpoints carry the rotation of a draft model's input as a flat
# top-level tensor. It is the cloud's draft that uses it, and the edge has no
# draft: dropped here the way the NPU edge drops it.
_GLM_MOE_DSA_MAPPER = WeightsMapper(orig_to_new_prefix={"rot.": None})


def build_glm_moe_dsa_edge_model(vllm_config: VllmConfig) -> LwdEdgeModel:
    """The edge of GLM-5.2/5.3, with the embedding and the output head built
    the way its decoder builds them."""
    config = vllm_config.model_config.hf_config
    quant_config = vllm_config.quant_config
    embed_tokens = VocabParallelEmbedding(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=maybe_prefix("", "model.embed_tokens"),
    )
    lm_head = ParallelLMHead(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=maybe_prefix("", "lm_head"),
    )
    return LwdEdgeModel(
        embed_tokens=embed_tokens,
        lm_head=lm_head,
        vocab_size=config.vocab_size,
        hf_to_vllm_mapper=_GLM_MOE_DSA_MAPPER,
    )


def build_glm5_next_edge_model(vllm_config: VllmConfig) -> LwdEdgeModel:
    """The edge of the text-only GLM-5.3-Flash checkpoint."""
    config = vllm_config.model_config.hf_text_config
    embed_tokens = VocabParallelEmbedding(
        config.vocab_size,
        config.hidden_size,
        prefix=maybe_prefix("", "model.embed_tokens"),
    )
    lm_head = ParallelLMHead(
        config.vocab_size,
        config.hidden_size,
        quant_config=vllm_config.quant_config,
        prefix=maybe_prefix("", "lm_head"),
    )
    return LwdEdgeModel(
        embed_tokens=embed_tokens,
        lm_head=lm_head,
        vocab_size=config.vocab_size,
    )
