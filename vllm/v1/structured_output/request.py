# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import dataclasses
import functools
import json
import time
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, cast

from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.structured_output.backend_types import (
    StructuredOutputGrammar,
    StructuredOutputKey,
    StructuredOutputOptions,
)

if TYPE_CHECKING:
    from vllm.reasoning import ReasoningParser


class StructuredOutputRequestCancelled(Exception):
    """The request was finished and its grammar result is no longer usable."""


class StructuredOutputGrammarWaitTimeout(TimeoutError):
    """The scheduler's bounded wait for grammar readiness expired."""


def _close_grammar(grammar: object) -> None:
    if grammar is None or isinstance(grammar, Exception):
        return
    close = getattr(grammar, "close", None)
    if close is not None:
        with contextlib.suppress(Exception):
            close()


def _discard_completed_grammar(future: Future) -> None:
    if future.cancelled():
        return
    try:
        grammar = future.result()
    except Exception:
        return
    _close_grammar(grammar)


@dataclasses.dataclass
class StructuredOutputRequest:
    params: StructuredOutputsParams
    _grammar: (
        Future[StructuredOutputGrammar] | StructuredOutputGrammar | Exception | None
    ) = None
    reasoning_ended: bool | None = None
    reasoning_parser_kwargs: dict[str, Any] | None = None
    # Cached per request; do not share reasoning parsers across requests because
    # their behavior can depend on reasoning_parser_kwargs.
    reasoner: "ReasoningParser | None" = None
    # Implicit reasoning-end tokens the grammar rejects as the first content
    # token; masked while the request reasons. Computed on first use.
    masked_reasoning_end_ids: tuple[int, ...] | None = None
    _cancelled: bool = dataclasses.field(default=False, init=False, repr=False)
    _cancel_reason: Exception | None = dataclasses.field(
        default=None, init=False, repr=False
    )
    _grammar_wait_deadline: float | None = dataclasses.field(
        default=None, init=False, repr=False
    )
    _remote_grammar: bool = dataclasses.field(default=False, init=False, repr=False)
    _remote_grammar_ready: bool = dataclasses.field(
        default=False, init=False, repr=False
    )
    _replay_grammar: StructuredOutputGrammar | None = dataclasses.field(
        default=None, init=False, repr=False
    )

    @staticmethod
    def from_sampling_params(
        sampling_params: SamplingParams | None,
    ) -> "StructuredOutputRequest | None":
        if sampling_params is None:
            return None
        params = sampling_params.structured_outputs
        if not params or params.all_constraints_none():
            return None
        return StructuredOutputRequest(params=params)

    def _check_grammar_completion(self) -> bool:
        if self._cancelled:
            return True
        if self._remote_grammar:
            return self._remote_grammar_ready or isinstance(self._grammar, Exception)
        if isinstance(self._grammar, Future):
            if not self._grammar.done():
                return False
            try:
                self._grammar = self._grammar.result()
            except Exception as e:
                self._grammar = e
        if self._grammar is not None and not isinstance(self._grammar, Exception):
            poll_ready = getattr(self._grammar, "poll_ready", None)
            if poll_ready is not None:
                try:
                    if not poll_ready():
                        return False
                except Exception as e:
                    self._grammar = e
        return True

    @property
    def uses_remote_grammar(self) -> bool:
        return self._remote_grammar

    def wait_for_remote_grammar(
        self, timeout_s: float, *, now: float | None = None
    ) -> None:
        if self._grammar is not None:
            raise ValueError("a local grammar is already assigned")
        self._remote_grammar = True
        self.arm_grammar_wait_deadline(timeout_s, now=now)

    def mark_remote_grammar_ready(self) -> bool:
        if not self._remote_grammar or self._cancelled:
            return False
        self._remote_grammar_ready = True
        return True

    def fail_remote_grammar(self, error: Exception) -> bool:
        if not self._remote_grammar or self._cancelled:
            return False
        self._grammar = error
        _close_grammar(self._replay_grammar)
        self._replay_grammar = None
        return True

    def arm_grammar_wait_deadline(
        self, timeout_s: float, *, now: float | None = None
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("grammar wait timeout must be positive")
        current = time.monotonic() if now is None else now
        self._grammar_wait_deadline = current + timeout_s

    def expire_grammar_wait_if_due(self, *, now: float | None = None) -> bool:
        if self._cancelled or self._grammar_wait_deadline is None:
            return False
        if self._check_grammar_completion():
            return False
        current = time.monotonic() if now is None else now
        if current < self._grammar_wait_deadline:
            return False
        self.cancel(StructuredOutputGrammarWaitTimeout("grammar wait deadline expired"))
        return True

    def cancel(self, reason: Exception | None = None) -> None:
        if self._cancelled:
            return
        self._cancelled = True
        self._cancel_reason = reason or StructuredOutputRequestCancelled()
        grammar = self._grammar
        if isinstance(grammar, Future):
            grammar.cancel()
            grammar.add_done_callback(_discard_completed_grammar)
        else:
            _close_grammar(grammar)
        _close_grammar(self._replay_grammar)
        self._replay_grammar = None

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def is_grammar_ready(self) -> bool:
        return self._check_grammar_completion()

    @property
    def grammar(self) -> StructuredOutputGrammar | Exception | None:
        if self._cancelled:
            return self._cancel_reason or StructuredOutputRequestCancelled()
        if not self._check_grammar_completion():
            return None
        return cast(StructuredOutputGrammar | Exception | None, self._grammar)

    @grammar.setter
    def grammar(
        self, grammar: StructuredOutputGrammar | Future[StructuredOutputGrammar]
    ) -> None:
        if self._cancelled:
            if isinstance(grammar, Future):
                grammar.cancel()
                grammar.add_done_callback(_discard_completed_grammar)
            else:
                _close_grammar(grammar)
            return
        self._grammar = grammar

    @property
    def replay_grammar(self) -> StructuredOutputGrammar | None:
        return None if self._cancelled else self._replay_grammar

    @replay_grammar.setter
    def replay_grammar(self, grammar: StructuredOutputGrammar) -> None:
        if self._cancelled:
            _close_grammar(grammar)
            return
        if self._replay_grammar is not grammar:
            _close_grammar(self._replay_grammar)
        self._replay_grammar = grammar

    @functools.cached_property
    def structured_output_key(self) -> StructuredOutputKey:
        return get_structured_output_key(self.params)


def get_structured_output_key(params: StructuredOutputsParams) -> StructuredOutputKey:
    if params.serialized_grammar_handle is not None:
        return (
            StructuredOutputOptions.SERIALIZED_GRAMMAR,
            params.serialized_grammar_handle,
        )
    if params.json is not None:
        if not isinstance(params.json, str):
            json_str = json.dumps(params.json)
        else:
            json_str = params.json
        return StructuredOutputOptions.JSON, json_str
    if params.json_object:
        return StructuredOutputOptions.JSON_OBJECT, ""
    if params.regex is not None:
        return StructuredOutputOptions.REGEX, params.regex
    if params.choice is not None:
        if not isinstance(params.choice, str):
            json_str = json.dumps(params.choice)
        else:
            json_str = params.choice
        return StructuredOutputOptions.CHOICE, json_str
    if params.grammar is not None:
        return StructuredOutputOptions.GRAMMAR, params.grammar
    if params.structural_tag is not None:
        return StructuredOutputOptions.STRUCTURAL_TAG, params.structural_tag
    raise ValueError("No valid structured output parameter found")
