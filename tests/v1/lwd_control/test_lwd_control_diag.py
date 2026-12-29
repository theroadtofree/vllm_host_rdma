# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""LwdControlDiag 测试: Spec 观测累计。"""

from __future__ import annotations

from types import SimpleNamespace

from vllm.v1.lwd_control.lwd_control_diag import LwdControlDiag


def test_spec_observation_accumulates_native_formula():
    """Spec 观测按原生口径累计:draft += len(spec_ids),
    accepted += len(generated) - 1;未知/已终结请求跳过。"""
    diag = LwdControlDiag()
    scheduler_output = SimpleNamespace(
        scheduled_spec_decode_tokens={"a": [1, 2, 3], "gone": [9], "fin": [9]}
    )
    model_output = SimpleNamespace(
        sampled_token_ids=[[0, 4, 5, 6]],
        req_id_to_index={"a": 0},
    )
    requests = {
        "a": SimpleNamespace(is_finished=lambda: False),
        "fin": SimpleNamespace(is_finished=lambda: True),
    }
    diag.observe_spec_acceptance(scheduler_output, model_output, requests)
    # a: draft 3, accepted = len([0,4,5,6]) - 1 = 3;gone 未知/fin 已终结不计
    assert diag._spec_draft_tokens == 3
    assert diag._spec_accepted == 3
    # 无 spec token 的步:零开销返回
    diag.observe_spec_acceptance(
        SimpleNamespace(scheduled_spec_decode_tokens={}), model_output, requests
    )
    assert diag._spec_draft_tokens == 3
