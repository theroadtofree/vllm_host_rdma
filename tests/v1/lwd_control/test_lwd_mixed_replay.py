# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from vllm.v1.lwd_control.lwd_mixed.lwd_replay import LwdMixedReplay

if importlib.util.find_spec("torch") is None:
    package = ModuleType("vllm.v1.structured_output")
    package.__path__ = [
        str(Path(__file__).resolve().parents[3] / "vllm/v1/structured_output")
    ]
    sys.modules["vllm.v1.structured_output"] = package

lwd_replay = importlib.import_module("vllm.v1.lwd_control.lwd_mixed.lwd_replay")


@dataclass
class _StructuredOutputsConfig:
    reasoning_parser: str


def _replay(reasoning_parser: str) -> LwdMixedReplay:
    replay = object.__new__(lwd_replay.LwdMixedReplay)
    replay.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: 248320),
        structured_outputs_config=_StructuredOutputsConfig(reasoning_parser),
    )
    replay._tokenizer = SimpleNamespace(mixed=object())
    replay._backends = {}
    return replay


def _capture_backend(monkeypatch, backend_name: str) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    class Backend:
        def __init__(self, config, tokenizer, vocab_size):
            captured.update(config=config, tokenizer=tokenizer, vocab_size=vocab_size)

    class_name = "XgrammarBackend" if backend_name == "xgrammar" else "GuidanceBackend"
    module_name = f"vllm.v1.structured_output.backend_{backend_name}"
    backend_module = ModuleType(module_name)
    setattr(backend_module, class_name, Backend)
    monkeypatch.setitem(sys.modules, module_name, backend_module)
    return captured


@pytest.mark.parametrize("backend_name", ["xgrammar", "guidance"])
def test_replay_maps_native_qwen_parser_without_mutating_engine_config(
    monkeypatch, backend_name
):
    replay = _replay("qwen3")
    engine_config = replay.vllm_config
    captured = _capture_backend(monkeypatch, backend_name)

    replay._backend(backend_name)

    replay_config = captured["config"]
    assert replay_config is not engine_config
    assert replay_config.structured_outputs_config.reasoning_parser == "mixed_qwen3"
    assert engine_config.structured_outputs_config.reasoning_parser == "qwen3"
    assert captured["vocab_size"] == 248320


def test_replay_preserves_already_mixed_parser_config(monkeypatch):
    replay = _replay("mixed_qwen3")
    captured = _capture_backend(monkeypatch, "xgrammar")

    replay._backend("xgrammar")

    assert captured["config"] is replay.vllm_config


def test_replay_uses_only_accepted_speculative_prefix():
    assert lwd_replay.align_replay_codes([-1, -2, -3, -4], 3, 3) == [
        -1,
        -2,
        -3,
    ]


@pytest.mark.parametrize(
    ("raw_token_count", "codes", "accepted"),
    [
        (3, [-1, -2], 3),
        (2, [-1, -2, -3], 3),
        (3, [-1, -2, -3], -1),
    ],
)
def test_replay_rejects_inconsistent_accepted_counts(raw_token_count, codes, accepted):
    with pytest.raises(lwd_replay.LwdMixedReplayError, match="counts differ"):
        lwd_replay.align_replay_codes(codes, raw_token_count, accepted)


def test_replay_without_accepted_metadata_uses_recovered_token_count():
    assert lwd_replay.align_replay_codes([-1, -2, -3, -4], 3, None) == [
        -1,
        -2,
        -3,
    ]
