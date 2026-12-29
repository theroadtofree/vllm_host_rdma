# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.lwd.down_payload import LwdDownBatch, LwdDownPayloadBuilder
from vllm.v1.worker.gpu.lwd.pinned_staging import LwdPinnedStaging
from vllm.v1.worker.gpu.lwd.token_rank import LwdTokenRankEncoder


class _RecordingEvent:
    def __init__(self) -> None:
        self.synchronize_calls = 0
        self.record_calls = 0

    def synchronize(self) -> None:
        self.synchronize_calls += 1

    def record(self) -> None:
        self.record_calls += 1


@pytest.fixture
def recording_events(monkeypatch: pytest.MonkeyPatch) -> list[_RecordingEvent]:
    events = []

    def make_event() -> _RecordingEvent:
        event = _RecordingEvent()
        events.append(event)
        return event

    monkeypatch.setattr(torch, "Event", make_event)
    return events


def test_rank_encoder_uses_logit_then_token_id_order() -> None:
    encoder = LwdTokenRankEncoder()
    logits = torch.tensor([[4.0, 4.0, 4.0]]).repeat(3, 1)
    selected = torch.tensor([1, 2, -1])

    ranks = encoder.encode(logits, selected)

    assert ranks.tolist() == [1, 2, 0]


def test_rank_encoder_uses_allowed_ordinal_for_constrained_rows() -> None:
    encoder = LwdTokenRankEncoder()
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]]).repeat(4, 1)
    selected = torch.tensor([0, 2, 1, -1])
    allowed = torch.tensor([[0b0101], [0b0101], [0b0101], [0b0101]], dtype=torch.int32)

    codes = encoder.encode(logits, selected, allowed_bitmask=allowed)

    assert codes.tolist() == [-1, -2, torch.iinfo(torch.int32).min, 0]


def test_rank_encoder_materializes_mask_words_for_npu_shift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_rshift = torch.Tensor.__rshift__

    def npu_rshift(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if left.ndim == 3 and left.shape[-1] == 1 and right.numel() == 32:
            raise RuntimeError("NPU right shift does not broadcast RHS")
        return original_rshift(left, right)

    monkeypatch.setattr(torch.Tensor, "__rshift__", npu_rshift)
    codes = LwdTokenRankEncoder().encode(
        torch.tensor([[3.0, 2.0, 1.0, 0.0]]),
        torch.tensor([2]),
        allowed_bitmask=torch.tensor([[0b0101]], dtype=torch.int32),
    )

    assert codes.tolist() == [-2]


def test_rank_encoder_keeps_raw_rank_for_full_mask() -> None:
    encoder = LwdTokenRankEncoder()
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])

    codes = encoder.encode(
        logits,
        torch.tensor([2]),
        allowed_bitmask=torch.tensor([[-1]], dtype=torch.int32),
    )

    assert codes.tolist() == [2]


def test_pinned_staging_reuses_capacity() -> None:
    staging = LwdPinnedStaging(dtype=torch.int64, min_capacity=4, device="cpu")
    first = staging.stage_to_device(np.array([1, 2]), 2)
    second = staging.stage_to_device(np.array([3, 4]), 2)

    assert first.tolist() == [1, 2]
    assert second.tolist() == [3, 4]
    assert first.data_ptr() != second.data_ptr()


def test_plain_down_payload_preserves_valid_request_layout() -> None:
    builder = LwdDownPayloadBuilder(torch.device("cpu"))
    batch = LwdDownBatch(
        sample_hidden_states=torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        logits=torch.tensor(
            [[0.0, 3.0, 1.0], [0.0, 2.0, 1.0], [0.0, 1.0, 2.0]],
            dtype=torch.float32,
        ),
        sampled_token_ids=torch.tensor([[1], [2], [2]]),
        req_ids=["a", "b", "c"],
        valid_rows=np.array([True, False, True]),
    )

    payload = builder.build(batch)

    assert payload is not None
    assert payload.hidden.tolist() == [[1.0, 2.0], [5.0, 6.0]]
    assert payload.meta_dev.tolist() == [0, 0, 1, 1, 1, 1]
    assert payload.seg_lens_host is None
    assert payload.req_ids == ["a", "c"]


def test_spec_down_payload_truncates_rejected_rows() -> None:
    builder = LwdDownPayloadBuilder(torch.device("cpu"))
    batch = LwdDownBatch(
        sample_hidden_states=torch.arange(12, dtype=torch.float32).view(4, 3),
        logits=torch.tensor(
            [
                [0.0, 3.0, 1.0, 2.0],
                [0.0, 3.0, 1.0, 2.0],
                [0.0, 2.0, 1.0, 3.0],
                [0.0, 2.0, 1.0, 3.0],
            ]
        ),
        sampled_token_ids=torch.tensor([[1, 2, -1], [3, 2, -1]]),
        req_ids=["a", "b"],
        valid_rows=np.array([True, True]),
        num_draft_tokens_per_req=np.array([2, 1], dtype=np.int32),
    )

    payload = builder.build(batch)

    assert payload is not None
    assert payload.hidden.shape == (4, 3)
    assert payload.meta_dev.tolist() == [0, 2, 0, 0, 2, 1]
    assert payload.seg_lens_host == [3, 1]
    assert payload.req_ids == ["a", "b"]


def test_down_payload_returns_none_without_valid_requests() -> None:
    builder = LwdDownPayloadBuilder(torch.device("cpu"))
    batch = LwdDownBatch(
        sample_hidden_states=torch.empty((1, 2)),
        logits=torch.empty((1, 3)),
        sampled_token_ids=torch.tensor([[1]]),
        req_ids=["a"],
        valid_rows=np.array([False]),
    )

    assert builder.build(batch) is None


def test_plain_down_payload_mixes_raw_and_allowed_ordinal_rows(
    recording_events: list[_RecordingEvent],
) -> None:
    from vllm.v1.worker.gpu.lwd.down_payload import LwdDownGrammar

    builder = LwdDownPayloadBuilder(torch.device("cpu"))
    batch = LwdDownBatch(
        sample_hidden_states=torch.arange(4, dtype=torch.float32).view(2, 2),
        logits=torch.tensor([[3.0, 2.0, 1.0, 0.0]]).repeat(2, 1),
        sampled_token_ids=torch.tensor([[2], [2]]),
        req_ids=["plain", "constrained"],
        valid_rows=np.array([True, True]),
        grammar=LwdDownGrammar(
            bitmask=torch.tensor([[0b0101]], dtype=torch.int32),
            req_ids=("constrained",),
            mask_stride=1,
        ),
    )

    payload = builder.build(batch)

    assert payload is not None
    assert payload.meta_dev.tolist() == [2, -2, 1, 1, 1, 1]


def test_spec_down_payload_maps_fixed_stride_grammar_rows(
    recording_events: list[_RecordingEvent],
) -> None:
    from vllm.v1.worker.gpu.lwd.down_payload import LwdDownGrammar

    builder = LwdDownPayloadBuilder(torch.device("cpu"))
    batch = LwdDownBatch(
        sample_hidden_states=torch.arange(12, dtype=torch.float32).view(6, 2),
        logits=torch.tensor([[3.0, 2.0, 1.0, 0.0]]).repeat(6, 1),
        sampled_token_ids=torch.tensor([[0, 2], [2, 0], [2, 3]]),
        req_ids=["plain", "g0", "g1"],
        valid_rows=np.array([True, True, True]),
        num_draft_tokens_per_req=np.array([1, 1, 1], dtype=np.int32),
        grammar=LwdDownGrammar(
            bitmask=torch.tensor(
                [[0b0101], [0b1010], [0b0110], [0b1001]], dtype=torch.int32
            ),
            req_ids=("g1", "g0"),
            mask_stride=2,
        ),
    )

    payload = builder.build(batch)

    assert payload is not None
    assert payload.meta_dev.tolist() == [0, 2, -2, -1, -2, -2, 2, 2, 2]


def test_spec_down_payload_masks_unwritten_sampled_tail() -> None:
    builder = LwdDownPayloadBuilder(torch.device("cpu"))
    sampled_token_ids = torch.tensor([[1, 99, 2], [3, 2, -1]])
    batch = LwdDownBatch(
        sample_hidden_states=torch.arange(12, dtype=torch.float32).view(4, 3),
        logits=torch.tensor(
            [
                [0.0, 3.0, 1.0, 2.0],
                [0.0, 3.0, 1.0, 2.0],
                [0.0, 2.0, 1.0, 3.0],
                [0.0, 2.0, 1.0, 3.0],
            ]
        ),
        sampled_token_ids=sampled_token_ids,
        req_ids=["a", "b"],
        valid_rows=np.array([True, True]),
        num_draft_tokens_per_req=np.array([2, 1], dtype=np.int32),
        num_sampled_tokens=torch.tensor([1, 2], dtype=torch.int32),
    )

    payload = builder.build(batch)

    assert payload is not None
    assert payload.meta_dev.tolist() == [0, 0, 0, 0, 1, 1]
    assert payload.seg_lens_host == [3, 1]
    assert sampled_token_ids.tolist() == [[1, 99, 2], [3, 2, -1]]


def test_pinned_staging_synchronizes_each_slot_before_reuse(
    recording_events: list[_RecordingEvent],
) -> None:
    staging = LwdPinnedStaging(
        dtype=torch.int64,
        min_capacity=2,
        depth=2,
        device="cpu",
    )
    staging.stage_to_device(np.array([1, 2]), 2)
    staging.stage_to_device(np.array([3, 4]), 2)
    assert [event.synchronize_calls for event in recording_events] == [0, 0]

    third = staging.stage_to_device(np.array([5, 6]), 2)
    fourth = staging.stage_to_device(np.array([7, 8]), 2)

    assert third.tolist() == [5, 6]
    assert fourth.tolist() == [7, 8]
    assert [event.synchronize_calls for event in recording_events] == [1, 1]
    assert [event.record_calls for event in recording_events] == [2, 2]


def test_pinned_staging_synchronizes_old_slots_before_growth(
    recording_events: list[_RecordingEvent],
) -> None:
    staging = LwdPinnedStaging(
        dtype=torch.int64,
        min_capacity=2,
        depth=2,
        device="cpu",
    )
    staging.stage_to_device(np.array([1, 2]), 2)
    staging.stage_to_device(np.array([3, 4]), 2)

    grown = staging.stage_to_device(np.array([5, 6, 7]), 3)

    assert grown.tolist() == [5, 6, 7]
    assert [event.synchronize_calls for event in recording_events[:2]] == [1, 1]
    assert len(recording_events) == 3


def test_spec_down_payloads_merge_step_indices_into_one_h2d(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = LwdDownPayloadBuilder(torch.device("cpu"))
    staged_sources = []

    def record_staging(src: np.ndarray, n: int) -> torch.Tensor:
        staged_sources.append(src.copy())
        return torch.from_numpy(src.copy())

    monkeypatch.setattr(builder._index_staging, "stage_to_device", record_staging)
    batch_a = LwdDownBatch(
        sample_hidden_states=torch.arange(8, dtype=torch.float32).view(4, 2),
        logits=torch.tensor([[0.0, 3.0, 1.0, 2.0]]).repeat(4, 1),
        sampled_token_ids=torch.tensor([[1, 2, -1], [3, 2, -1]]),
        req_ids=["a", "b"],
        valid_rows=np.array([True, False]),
        num_draft_tokens_per_req=np.array([2, 1], dtype=np.int32),
    )
    batch_b = batch_a._replace(valid_rows=np.array([False, True]))

    payloads = builder.build_many([batch_a, batch_b])

    assert len(staged_sources) == 1
    assert staged_sources[0].size == 16
    assert len(payloads) == 2
    assert payloads[0].hidden.tolist() == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
    assert payloads[1].hidden.tolist() == [[6.0, 7.0]]
    assert payloads[0].meta_dev.tolist() == [0, 2, 0, 2]
    assert payloads[1].meta_dev.tolist() == [0, 1]
    assert payloads[0].seg_lens_host == [3]
    assert payloads[1].seg_lens_host == [1]
    assert payloads[0].req_ids == ["a"]
    assert payloads[1].req_ids == ["b"]
    assert payloads[0].ready_event is payloads[1].ready_event
