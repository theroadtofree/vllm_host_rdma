# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from vllm.config.model import ModelConfig
from vllm.config.reasoning import ReasoningConfig


class PlaintextRejectingTokenizer:
    def __init__(self, *, bindings=None, qwen3_reasoning_ids=None):
        self.parser_terminal_bindings = bindings or {}
        self.qwen3_reasoning_token_ids = qwen3_reasoning_ids or {}

    def get_vocab(self):
        return {}

    def encode(self, text, **kwargs):
        raise ValueError("expected a mixed-input-v1 envelope")


@pytest.fixture
def mixed_model_config(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "max_position_embeddings": 128,
                "vocab_size": 256,
            }
        )
    )
    return ModelConfig(model=str(tmp_path), tokenizer_mode="mixed_bytes")


@pytest.mark.parametrize("parser_name", ["qwen3", "mixed_qwen3"])
def test_mixed_reasoning_ids_come_from_parser_bindings(
    monkeypatch, mixed_model_config, parser_name
):
    tokenizer = PlaintextRejectingTokenizer(
        bindings={
            "configs": {
                "qwen3": {
                    "token_id_terminals": {"THINK_START": 11},
                    "token_id_terminal_sequences": {"THINK_END": [[12, 13]]},
                }
            }
        }
    )
    monkeypatch.setattr(
        "vllm.config.reasoning.cached_tokenizer_from_config",
        lambda model_config: tokenizer,
    )
    config = ReasoningConfig(reasoning_parser=parser_name)

    config.initialize_token_ids(mixed_model_config)

    assert config.enabled
    assert config.reasoning_start_token_ids == [11]
    assert config.reasoning_end_token_ids == [12, 13]
    assert config.natural_reasoning_end_token_ids == [12, 13]


def test_mixed_reasoning_ids_use_qwen3_fallback(monkeypatch, mixed_model_config):
    tokenizer = PlaintextRejectingTokenizer(
        qwen3_reasoning_ids={"think_start": 21, "think_end": [22, 23]}
    )
    monkeypatch.setattr(
        "vllm.config.reasoning.cached_tokenizer_from_config",
        lambda model_config: tokenizer,
    )
    config = ReasoningConfig(reasoning_parser="qwen3")

    config.initialize_token_ids(mixed_model_config)

    assert config.enabled
    assert config.reasoning_start_token_ids == [21]
    assert config.reasoning_end_token_ids == [22, 23]
    assert config.natural_reasoning_end_token_ids == [22, 23]


def test_mixed_reasoning_rejects_custom_plaintext_markers(
    monkeypatch, mixed_model_config
):
    tokenizer = PlaintextRejectingTokenizer(
        qwen3_reasoning_ids={"think_start": 21, "think_end": 22}
    )
    monkeypatch.setattr(
        "vllm.config.reasoning.cached_tokenizer_from_config",
        lambda model_config: tokenizer,
    )
    config = ReasoningConfig(reasoning_parser="qwen3", reasoning_start_str="<custom>")

    with pytest.raises(ValueError, match="custom reasoning start/end strings"):
        config.initialize_token_ids(mixed_model_config)


def test_mixed_reasoning_requires_deployment_bindings(monkeypatch, mixed_model_config):
    tokenizer = PlaintextRejectingTokenizer()
    monkeypatch.setattr(
        "vllm.config.reasoning.cached_tokenizer_from_config",
        lambda model_config: tokenizer,
    )
    config = ReasoningConfig(reasoning_parser="deepseek_v41")

    with pytest.raises(ValueError, match="requires a mixed deployment"):
        config.initialize_token_ids(mixed_model_config)
