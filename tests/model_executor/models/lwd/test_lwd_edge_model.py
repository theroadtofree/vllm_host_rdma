# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
import torch
from transformers import PreTrainedConfig

from vllm.config import DeviceConfig, ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.models.lwd.lwd_edge_model import LwdEdgeModel
from vllm.model_executor.models.lwd.lwd_edge_model_loader import LwdEdgeModelLoader

pytestmark = pytest.mark.skip_global_cleanup


class _LinearHead(torch.nn.Linear):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=False)
        self.quant_method = UnquantizedEmbeddingMethod()
        self.tp_size = 1


class _UnsupportedConfig(PreTrainedConfig):
    model_type = "qwen3"


def test_edge_model_embeds_and_replays_without_decoder() -> None:
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        model = LwdEdgeModel(
            embed_tokens=torch.nn.Embedding(8, 4),
            lm_head=_LinearHead(4, 8),
            vocab_size=8,
        )
    embed_weight = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    head_weight = torch.arange(100, 132, dtype=torch.float32).reshape(8, 4)

    loaded = model.load_weights(
        [
            ("model.embed_tokens.weight", embed_weight),
            ("lm_head.weight", head_weight),
        ]
    )
    embeddings = model.embed_input_ids(torch.tensor([1, 3]))
    logits = model.compute_logits(embeddings)

    assert loaded == {"model.embed_tokens.weight", "lm_head.weight"}
    assert "forward" not in type(model).__dict__
    assert not any("layers" in name for name, _ in model.named_modules())
    assert torch.equal(embeddings, embed_weight[[1, 3]])
    assert torch.equal(logits, torch.nn.functional.linear(embeddings, head_weight))


def test_loader_rejects_architecture_without_dedicated_builder(
    tmp_path: Path,
) -> None:
    hf_config = _UnsupportedConfig(architectures=["Qwen3ForCausalLM"])
    hf_config.save_pretrained(tmp_path)
    model_config = ModelConfig(model=str(tmp_path), max_model_len=16)
    vllm_config = VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device="cpu"),
    )
    loader = LwdEdgeModelLoader(vllm_config.load_config, vllm_config)

    with pytest.raises(ValueError, match="No dedicated LWD edge builder"):
        loader.create_model(vllm_config, model_config)
