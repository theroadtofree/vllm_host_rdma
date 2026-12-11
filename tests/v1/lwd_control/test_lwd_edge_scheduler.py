# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""LwdEdgeScheduler 覆写契约测试: 覆写方法必须与原生 Scheduler 调用点的
返回元数一致, 锁死上游 sync 后覆写漏改的回归形态 (5 元组解包失败)。"""

from __future__ import annotations

from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_scheduler import (
    LwdEdgeScheduler,
)
from vllm.v1.request import Request


def _mm_request() -> Request:
    return Request(
        "mm-req",
        prompt_token_ids=[1] * 600,
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="image-hash",
                mm_position=PlaceholderRange(offset=10, length=576),
            )
        ],
    )


def test_encoder_passthrough_matches_native_unpacking() -> None:
    """Regression: upstream #59942 extended the native call site to unpack
    five values (duplicate_encoder_inputs); the edge passthrough kept
    returning a 4-tuple, so every multimodal prefill crashed the engine
    core with "not enough values to unpack (expected 5, got 4)"."""
    request = _mm_request()
    assert request.has_encoder_inputs

    scheduler = object.__new__(LwdEdgeScheduler)
    (
        encoder_inputs_to_schedule,
        num_new_tokens,
        new_encoder_compute_budget,
        external_load_encoder_input,
        duplicate_encoder_inputs,
    ) = scheduler._try_schedule_encoder_inputs(
        request, 0, 600, 1024, shift_computed_tokens=1
    )

    assert encoder_inputs_to_schedule == []
    assert num_new_tokens == 600
    assert new_encoder_compute_budget == 1024
    assert external_load_encoder_input == []
    assert duplicate_encoder_inputs == []


def test_update_from_output_tolerates_a_retired_connection_watermark() -> None:
    """Kill-first scale-in regression: the worker's UP-send books clear
    with the data-plane retirement, but a watermark report built before it
    can still carry a retired connection's id once — the account lookup
    must drop it, not kill the engine (a live incident: the first request
    after a 2e2c -> 2e1c shrink crashed the engine core with a KeyError
    on the retired id)."""
    from types import SimpleNamespace

    from vllm.config.lwd.topology import LwdConnectionId
    from vllm.v1.lwd_control.control_edge_scheduler.lwd_cloud_dp_account import (
        LwdCloudDpAccount,
    )

    scheduler = object.__new__(LwdEdgeScheduler)
    removed = LwdConnectionId(0, 1, 0)
    live = LwdConnectionId(0, 0, 0)
    scheduler._lwd_accounts = {live: LwdCloudDpAccount(live)}
    scheduler._lwd_announced_refills = {(removed, 3), (live, 4), (live, 99)}
    # The bare engine under test carries no admission metadata machinery.
    scheduler._lwd_release_expired_admission_metadata = lambda: None
    model_runner_output = SimpleNamespace(
        lwd_up_send_watermarks={removed: 3, live: 4}
    )

    # No KeyError: the retired id's watermark drops, its refill announcement
    # leaves with it, and the live account's watermark applies (prunes the
    # announcement its watermark covers, keeps the one above it).
    assert (
        scheduler.update_from_output(SimpleNamespace(), model_runner_output) == {}
    )
    assert scheduler._lwd_announced_refills == {(live, 99)}
