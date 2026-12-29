# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for StructuredOutputRequest grammar-future polling."""

from concurrent.futures import Future

from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.v1.structured_output.request import (
    StructuredOutputRequest,
    StructuredOutputRequestCancelled,
    get_structured_output_key,
)


def _request_with_future(fut: Future) -> StructuredOutputRequest:
    req = StructuredOutputRequest(params=StructuredOutputsParams(regex="a+"))
    req.grammar = fut
    return req


def test_pending_grammar_future_is_not_ready():
    req = _request_with_future(Future())
    assert not req.is_grammar_ready
    assert req.grammar is None


def test_serialized_handle_is_the_structured_output_key():
    handle = "mgram_" + "ab" * 32
    params = StructuredOutputsParams(serialized_grammar_handle=handle)

    assert get_structured_output_key(params) == (
        StructuredOutputOptions.SERIALIZED_GRAMMAR,
        handle,
    )


def test_cancelled_grammar_future_is_request_local():
    req = _request_with_future(Future())

    req.cancel()

    assert req.cancelled
    assert isinstance(req.grammar, StructuredOutputRequestCancelled)


def test_grammar_wait_deadline_expires_once():
    req = _request_with_future(Future())
    req.arm_grammar_wait_deadline(1.0, now=10.0)

    assert not req.expire_grammar_wait_if_due(now=10.5)
    assert req.expire_grammar_wait_if_due(now=11.0)
    assert not req.expire_grammar_wait_if_due(now=12.0)


def test_grammar_compile_raising_timeout_error_is_a_failure():
    """A compile that raised TimeoutError must be treated as a failed compile,
    not as still-compiling (#53130)."""
    fut: Future = Future()
    fut.set_exception(TimeoutError("compiler timed out"))
    req = _request_with_future(fut)
    assert req.is_grammar_ready
    assert isinstance(req.grammar, TimeoutError)


def test_remote_grammar_ready_has_no_local_grammar():
    req = StructuredOutputRequest(params=StructuredOutputsParams(regex="a+"))

    req.wait_for_remote_grammar(1.0, now=10.0)

    assert not req.is_grammar_ready
    assert req.grammar is None
    assert not req.expire_grammar_wait_if_due(now=10.5)
    assert req.mark_remote_grammar_ready()
    assert req.is_grammar_ready
    assert req.grammar is None


def test_late_remote_grammar_status_does_not_revive_cancelled_request():
    req = StructuredOutputRequest(params=StructuredOutputsParams(regex="a+"))
    req.wait_for_remote_grammar(1.0, now=10.0)
    req.cancel()

    assert not req.mark_remote_grammar_ready()
    assert not req.fail_remote_grammar(ValueError("late failure"))
    assert isinstance(req.grammar, StructuredOutputRequestCancelled)


def test_remote_grammar_failure_is_visible_to_native_error_path():
    req = StructuredOutputRequest(params=StructuredOutputsParams(regex="a+"))
    req.wait_for_remote_grammar(1.0, now=10.0)

    assert req.fail_remote_grammar(ValueError("locked_backend=guidance"))
    assert req.is_grammar_ready
    assert isinstance(req.grammar, ValueError)
    assert "locked_backend=guidance" in str(req.grammar)


def test_replay_grammar_is_independent_and_closed_on_cancel():
    class ClosableGrammar:
        closed = False

        def close(self):
            self.closed = True

    req = StructuredOutputRequest(params=StructuredOutputsParams(regex="a+"))
    req.wait_for_remote_grammar(1.0, now=10.0)
    replay = ClosableGrammar()

    req.replay_grammar = replay

    assert req.replay_grammar is replay
    assert req.grammar is None
    assert not req.is_grammar_ready
    assert req.mark_remote_grammar_ready()
    assert req.is_grammar_ready

    req.cancel()

    assert replay.closed
    assert req.replay_grammar is None
