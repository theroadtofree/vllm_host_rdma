# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config.reasoning import ReasoningConfig
    from vllm.tokenizers import TokenizerLike


def _as_token_ids(value: int | list[int]) -> list[int]:
    return [value] if isinstance(value, int) else list(value)


def _terminal_token_ids(binding: dict, role: str) -> list[int] | None:
    token_id = (binding.get("token_id_terminals") or {}).get(role)
    if token_id is not None:
        return [token_id]
    aliases = (binding.get("token_id_terminal_sequences") or {}).get(role) or []
    return _as_token_ids(aliases[0]) if aliases else None


def initialize_mixed_reasoning_token_ids(
    config: ReasoningConfig, tokenizer: TokenizerLike
) -> None:
    if config.reasoning_start_str or config.reasoning_end_str:
        raise ValueError(
            "mixed deployments do not support custom reasoning start/end strings; "
            "drop --reasoning-start-str / --reasoning-end-str on the cloud side"
        )

    parser_name = config.reasoning_parser
    family = parser_name.removeprefix("mixed_")
    bindings = getattr(tokenizer, "parser_terminal_bindings", None) or {}
    binding = bindings.get("configs", {}).get(family) if family else None
    if binding is not None:
        start_ids = _terminal_token_ids(binding, "THINK_START")
        end_ids = _terminal_token_ids(binding, "THINK_END")
        if start_ids is None or end_ids is None:
            raise ValueError(
                f"{parser_name!r} binding lacks THINK_START/THINK_END token IDs"
            )
    else:
        reasoning_ids = getattr(tokenizer, "qwen3_reasoning_token_ids", None) or None
        if reasoning_ids is None:
            raise ValueError(
                "--reasoning-parser requires a mixed deployment built with parser "
                "bindings (rebuild via build_tokenizer_deployment with "
                "parser_terminal_bindings, or qwen3_reasoning_ids for Qwen3), or "
                "remove --reasoning-parser on the cloud side"
            )
        if family not in ("", "qwen3"):
            raise ValueError(
                "the mixed deployment binds Qwen3 reasoning roles; "
                f"--reasoning-parser {parser_name!r} is unsupported with it"
            )
        start_ids = _as_token_ids(reasoning_ids["think_start"])
        end_ids = _as_token_ids(reasoning_ids["think_end"])

    config._reasoning_start_token_ids = start_ids
    config._reasoning_end_token_ids = end_ids
    config._natural_reasoning_end_token_ids = end_ids
    config._enabled = True
