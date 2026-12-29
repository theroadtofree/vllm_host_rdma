# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
    LwdEdgeEngineCore,
)
from vllm.v1.lwd_control.control_scheduler.lwd_base_engine import LwdBaseEngineCore


@pytest.mark.parametrize(
    ("sampling", "message"),
    [
        (SamplingParams(logprobs=0), "logprobs"),
        (SamplingParams(logit_bias={1: 1.0}), "logit_bias"),
        (SamplingParams(allowed_token_ids=[1]), "allowed_token_ids"),
    ],
)
def test_rejected_edge_request_does_not_block_next_request(
    sampling, message, monkeypatch
):
    engine = object.__new__(LwdEdgeEngineCore)
    preprocess = Mock()
    monkeypatch.setattr(LwdBaseEngineCore, "preprocess_add_request", preprocess)
    rejected = Mock(spec=EngineCoreRequest, sampling_params=sampling)
    with pytest.raises(VLLMValidationError, match=message):
        engine.preprocess_add_request(rejected)
    preprocess.assert_not_called()

    valid = Mock(spec=EngineCoreRequest, sampling_params=SamplingParams())
    assert engine.preprocess_add_request(valid) is preprocess.return_value
    preprocess.assert_called_once_with(valid)


def test_mixed_edge_preprocess_waits_for_cloud_without_local_compilation():
    engine = object.__new__(LwdEdgeEngineCore)
    engine.lwd_config = SimpleNamespace(
        topology=SimpleNamespace(
            feature_ctrl=SimpleNamespace(
                mixed_structured_output=True, mixed_grammar_wait_timeout_s=7.0
            )
        )
    )
    engine.mm_receiver_cache = None
    engine.request_block_hasher = None
    engine.structured_output_manager = Mock()
    request = EngineCoreRequest(
        request_id="mixed-request",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(
            structured_outputs=StructuredOutputsParams(regex="a+")
        ),
        pooling_params=None,
        arrival_time=1.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )

    processed, wave = engine.preprocess_add_request(request)

    assert processed.request_id == "mixed-request"
    assert processed.structured_output_request is not None
    assert processed.structured_output_request.uses_remote_grammar
    assert processed.structured_output_request.grammar is None
    assert not processed.structured_output_request.is_grammar_ready
    engine.structured_output_manager.grammar_init.assert_not_called()
    assert wave == 0
