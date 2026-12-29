# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import copy
import os
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from vllm import envs
from vllm.config.lwd.mixed import resolve_lwd_mixed_assets
from vllm.v1.structured_output.backend_types import (
    StructuredOutputBackend,
    StructuredOutputGrammar,
    StructuredOutputOptions,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.tokenizers import TokenizerLike
    from vllm.v1.lwd_control.lwd_mixed.lwd_trusted_planner import LwdPlannedGrammar
    from vllm.v1.request import Request

LWD_REPLAY_INVALID = -(1 << 31)


class LwdMixedReplayError(ValueError):
    """The cloud replay code and the request-local grammar disagree."""


def align_replay_codes(
    codes: list[int], raw_token_count: int, accepted_token_count: int | None
) -> list[int]:
    accepted = raw_token_count if accepted_token_count is None else accepted_token_count
    if accepted < 0 or raw_token_count != accepted or len(codes) < accepted:
        raise LwdMixedReplayError("replay code and token counts differ")
    return codes[:accepted]


def decode_replay_code(
    bitmask: np.ndarray,
    *,
    raw_token_id: int,
    replay_code: int,
    vocab_size: int,
) -> int:
    """Decode a raw-logits rank or a signed allowed-token ordinal."""
    if bitmask.ndim != 2 or bitmask.shape[0] != 1:
        raise LwdMixedReplayError("replay requires exactly one grammar bitmask row")
    bits = np.unpackbits(
        np.asarray(bitmask[0], dtype=np.int32).view(np.uint8), bitorder="little"
    )[:vocab_size]
    if replay_code >= 0:
        if not 0 <= raw_token_id < vocab_size:
            raise LwdMixedReplayError("raw-logits replay produced an invalid token")
        if not np.all(bits):
            raise LwdMixedReplayError(
                "raw-logits rank was used with a constrained grammar mask"
            )
        return raw_token_id
    if replay_code == LWD_REPLAY_INVALID:
        raise LwdMixedReplayError("cloud sampled a token outside the allowed set")
    ordinal = -replay_code - 1
    allowed = np.flatnonzero(bits)
    if ordinal >= len(allowed):
        raise LwdMixedReplayError(
            f"allowed-token ordinal {ordinal} is outside a set of {len(allowed)}"
        )
    return int(allowed[ordinal])


class LwdMixedReplay:
    """Own the two edge backends and compile one matcher per request."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        lwd_config = vllm_config.lwd_config
        if lwd_config is None:
            raise ValueError("mixed replay requires LWD config")
        model_config = vllm_config.model_config
        assets = resolve_lwd_mixed_assets(
            model_config.model,
            model_config.tokenizer or model_config.model,
            role=lwd_config.role,
            enabled=lwd_config.topology.feature_ctrl.mixed_structured_output,
        )
        if assets is None:
            raise ValueError("mixed structured outputs are disabled on this edge")
        self.vllm_config = vllm_config
        self._deployment_directory = assets.deployment
        self._tokenizer: TokenizerLike | None = None
        self._backends: dict[str, StructuredOutputBackend] = {}
        # The deployment manifest is verified again while loading the tokenizer.
        from mixed_tokenizer.deployment import verify_deployment

        profile_id = verify_deployment(self._deployment_directory)["profile_id"]
        artifact_directory = (
            Path(envs.VLLM_CACHE_ROOT)
            / "lwd_mixed_structured_output"
            / profile_id
            / "edge"
        )
        artifact_directory.mkdir(parents=True, exist_ok=True)
        os.environ["MIXED_GRAMMAR_DIRECTORY"] = str(artifact_directory)

    def _backend(self, name: str) -> StructuredOutputBackend:
        backend = self._backends.get(name)
        if backend is not None:
            return backend
        if self._tokenizer is None:
            from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

            self._tokenizer = MixedVllmTokenizer.from_pretrained(
                self._deployment_directory
            )
        vocab_size = self.vllm_config.model_config.get_vocab_size()
        backend_vllm_config = self.vllm_config
        structured_outputs_config = backend_vllm_config.structured_outputs_config
        if structured_outputs_config.reasoning_parser == "qwen3":
            backend_vllm_config = copy.copy(backend_vllm_config)
            backend_vllm_config.structured_outputs_config = replace(
                structured_outputs_config, reasoning_parser="mixed_qwen3"
            )
        if name == "xgrammar":
            from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

            backend = XgrammarBackend(backend_vllm_config, self._tokenizer, vocab_size)
        elif name == "guidance":
            from vllm.v1.structured_output.backend_guidance import GuidanceBackend

            backend = GuidanceBackend(backend_vllm_config, self._tokenizer, vocab_size)
        else:
            raise ValueError(f"unsupported mixed replay backend: {name}")
        self._backends[name] = backend
        return backend

    def compile(
        self, request: Request, planned: LwdPlannedGrammar
    ) -> StructuredOutputGrammar:
        params = request.sampling_params
        stop_token_ids = None if params is None else params.all_stop_token_ids
        return self._backend(planned.backend).compile_grammar(
            StructuredOutputOptions.SERIALIZED_GRAMMAR,
            planned.handle,
            stop_token_ids=stop_token_ids,
        )

    def close(self) -> None:
        for backend in self._backends.values():
            backend.destroy()
        self._backends.clear()
