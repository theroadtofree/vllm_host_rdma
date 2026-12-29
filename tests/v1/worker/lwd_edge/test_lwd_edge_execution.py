# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import PreTrainedConfig

from vllm.config import ModelConfig
from vllm.distributed.lwd.lwd_data_plane import LwdDataPlane
from vllm.distributed.lwd.lwd_transfer_future import LwdTransferFuture
from vllm.distributed.lwd.lwd_types import LwdTransferRequest
from vllm.v1.core.sched.output import LwdUnembedBatch
from vllm.v1.worker.lwd_edge.lwd_edge_execution import (
    LwdEdgeExecutionMixin,
    select_token_batch,
)

pytestmark = pytest.mark.skip_global_cleanup


def test_rank_replay_uses_stable_token_id_order_for_equal_logits() -> None:
    logits = torch.tensor([[1.0, 1.0, 0.0], [0.0, 2.0, 2.0]])

    assert select_token_batch(logits, [0, 1]) == [0, 2]
    assert select_token_batch(logits, [1, 0]) == [1, 1]


def test_rank_replay_leaves_negative_ordinal_as_placeholder() -> None:
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]]).repeat(3, 1)

    assert select_token_batch(logits, [-1, 0, torch.iinfo(torch.int32).min]) == [
        -1,
        0,
        -1,
    ]


class _ReceiveEvent:
    def __init__(self) -> None:
        self.ready = False

    def query(self) -> bool:
        self.ready = True
        return True


class _EdgeDataPlane(LwdDataPlane):
    def __init__(self, event: _ReceiveEvent) -> None:
        super().__init__()
        self.event = event
        self.tensor = torch.tensor([[1.0, 3.0], [2.0, 4.0]])

    def submit_recv(self, request: LwdTransferRequest) -> LwdTransferFuture:
        return LwdTransferFuture(
            request,
            [],
            self.event,
            tensor=self.tensor,
        )


class _EdgeWorker:
    def __init__(self, comm_service: LwdDataPlane) -> None:
        self.comm_service = comm_service


class _EdgeModel(torch.nn.Module):
    def __init__(self, event: _ReceiveEvent) -> None:
        super().__init__()
        self.event = event

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert self.event.ready, "receive buffer was read before completion"
        return hidden_states


class _EdgeRunner(LwdEdgeExecutionMixin):
    def __init__(self, model_config: ModelConfig, event: _ReceiveEvent) -> None:
        self.model_config = model_config
        self.worker = _EdgeWorker(_EdgeDataPlane(event))
        self.model = _EdgeModel(event)
        self._lwd_up_send_inflight = {}
        self._lwd_up_send_watermarks = {}
        self._lwd_host_comm = True

    def get_model(self) -> torch.nn.Module:
        return self.model


class _Qwen3Config(PreTrainedConfig):
    model_type = "qwen3"


def _model_config(tmp_path: Path) -> ModelConfig:
    hf_config = _Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=2,
        vocab_size=8,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
    )
    hf_config.model_type = "qwen3"
    hf_config.save_pretrained(tmp_path)
    return ModelConfig(model=str(tmp_path), max_model_len=16)


def test_unembed_waits_for_receive_completion_before_lm_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = _ReceiveEvent()
    runner = _EdgeRunner(_model_config(tmp_path), event)
    batch = LwdUnembedBatch(
        req_ids=["request-a"],
        num_accept_tokens=[2],
        recv_num_elements=4,
        top_id_ths=[[0, 0]],
    )
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    monkeypatch.setattr(
        torch.accelerator, "current_stream", lambda: torch.Stream(device="cpu")
    )

    output = runner.execute_lwd_unembed(0, batch)

    assert event.ready
    assert output.sampled_token_ids == [[1, 1]]


def test_zero_row_unembed_skips_transport_and_lm_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A terminal ERROR C2E has no DOWN frame and needs no model execution."""
    event = _ReceiveEvent()
    runner = _EdgeRunner(_model_config(tmp_path), event)
    monkeypatch.setattr(
        runner,
        "get_model",
        lambda: pytest.fail("zero-row UNEMBED must not run lm_head"),
    )
    worker = runner.worker
    assert worker is not None
    monkeypatch.setattr(
        worker.comm_service,
        "submit_recv",
        lambda request: pytest.fail("zero-row UNEMBED must not submit DOWN receive"),
    )
    batch = LwdUnembedBatch(
        req_ids=["request-a"],
        num_accept_tokens=[0],
        recv_num_elements=0,
        top_id_ths=[[]],
    )

    output = runner.execute_lwd_unembed(-1, batch)

    assert output.req_ids == ["request-a"]
    assert output.req_id_to_index == {"request-a": 0}
    assert output.sampled_token_ids == [[]]
    assert not event.ready


def test_zero_element_frame_with_real_seqno_still_receives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HCCL zero-element DOWN frames still need their matched irecv."""
    event = _ReceiveEvent()
    runner = _EdgeRunner(_model_config(tmp_path), event)
    worker = runner.worker
    assert isinstance(worker, _EdgeWorker)
    data_plane = worker.comm_service
    assert isinstance(data_plane, _EdgeDataPlane)
    data_plane.tensor = torch.empty((0, 2))
    batch = LwdUnembedBatch(
        req_ids=["request-a"],
        num_accept_tokens=[0],
        recv_num_elements=0,
        top_id_ths=[[]],
    )
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    monkeypatch.setattr(
        torch.accelerator, "current_stream", lambda: torch.Stream(device="cpu")
    )

    output = runner.execute_lwd_unembed(0, batch)

    assert event.ready
    assert output.req_ids == ["request-a"]
    assert output.sampled_token_ids == [[]]
