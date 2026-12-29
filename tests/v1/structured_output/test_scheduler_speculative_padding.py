# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.structured_output import utils as structured_output_utils
from vllm.v1.structured_output.utils import (
    apply_grammar_bitmask,
    strip_speculative_padding,
)
from vllm.v1.worker.gpu.input_batch import InputBatch


def test_strips_trailing_padding():
    assert strip_speculative_padding([3, 4, -1, -1]) == [3, 4]


def test_empty_when_leading_padding():
    assert strip_speculative_padding([-1, -1]) == []


def test_passthrough_without_padding():
    assert strip_speculative_padding([3, 4]) == [3, 4]


def test_truncates_at_first_sentinel():
    assert strip_speculative_padding([3, -1, 4]) == [3]


def _cpu_input_batch(req_ids: list[str], vocab_size: int) -> InputBatch:
    num_reqs = len(req_ids)
    return InputBatch(
        req_ids=req_ids,
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs,
        idx_mapping=torch.arange(num_reqs, dtype=torch.int32),
        idx_mapping_np=np.arange(num_reqs, dtype=np.int32),
        expanded_idx_mapping=torch.arange(num_reqs, dtype=torch.int32),
        expanded_local_pos=torch.zeros(num_reqs, dtype=torch.int32),
        num_scheduled_tokens=np.ones(num_reqs, dtype=np.int32),
        num_tokens=num_reqs,
        num_tokens_after_padding=num_reqs,
        num_draft_tokens=0,
        num_draft_tokens_per_req=np.zeros(num_reqs, dtype=np.int32),
        query_start_loc=torch.arange(num_reqs + 1, dtype=torch.int32),
        query_start_loc_np=np.arange(num_reqs + 1, dtype=np.int32),
        seq_lens=torch.ones(num_reqs, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.ones(num_reqs, dtype=torch.int32),
        dcp_local_seq_lens=None,
        num_computed_tokens_np=np.zeros(num_reqs, dtype=np.int32),
        prefill_len_np=np.zeros(num_reqs, dtype=np.int32),
        num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),
        is_prefilling_np=np.zeros(num_reqs, dtype=np.bool_),
        has_prefill=False,
        decode_graph_eligible=True,
        input_ids=torch.zeros(num_reqs, dtype=torch.int32),
        positions=torch.zeros(num_reqs, dtype=torch.int64),
        is_padding=torch.zeros(num_reqs, dtype=torch.bool),
        logits_indices=torch.arange(num_reqs, dtype=torch.int64),
        cu_num_logits=torch.arange(num_reqs + 1, dtype=torch.int32),
        cu_num_logits_np=np.arange(num_reqs + 1, dtype=np.int32),
        has_structured_output_reqs=True,
        prompt_lens=None,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_mixed_bitmask_uses_signed_bits_and_preserves_plain_rows(dtype, monkeypatch):
    monkeypatch.setattr(structured_output_utils, "PIN_MEMORY", False)
    vocab_size = 65
    req_ids = ["plain-0", "grammar-0", "plain-1", "grammar-1"]
    bitmask = np.zeros((2, 3), dtype=np.int32)
    bitmask.view(np.uint32)[0, 0] = 0x80000001
    bitmask[1, :2] = -1
    bitmask.view(np.uint32)[1, 2] = 1
    logits = torch.arange(len(req_ids) * vocab_size, dtype=torch.float32).reshape(
        len(req_ids), vocab_size
    )
    original = logits.clone().to(dtype)
    logits = original.clone()
    apply_grammar_bitmask(
        SchedulerOutput.make_empty(),
        GrammarOutput(
            structured_output_request_ids=["grammar-1", "grammar-0"],
            grammar_bitmask=bitmask,
            use_xgrammar_apply=False,
        ),
        _cpu_input_batch(req_ids, vocab_size),
        logits,
    )

    assert logits.dtype == dtype
    assert torch.equal(logits[[0, 2]], original[[0, 2]])
    assert not torch.isneginf(logits[1]).any()
    assert not torch.isneginf(logits[3, [0, 31]]).any()
    assert torch.isneginf(logits[3, 1:31]).all()
    assert torch.isneginf(logits[3, 32:]).all()


def test_mixed_bitmask_rejects_short_vocabulary_coverage(monkeypatch):
    monkeypatch.setattr(structured_output_utils, "PIN_MEMORY", False)
    logits = torch.zeros(1, 33)
    with pytest.raises(ValueError, match="does not cover"):
        apply_grammar_bitmask(
            SchedulerOutput.make_empty(),
            GrammarOutput(
                structured_output_request_ids=["grammar"],
                grammar_bitmask=np.full((1, 1), -1, dtype=np.int32),
                use_xgrammar_apply=False,
            ),
            _cpu_input_batch(["grammar"], 33),
            logits,
        )
