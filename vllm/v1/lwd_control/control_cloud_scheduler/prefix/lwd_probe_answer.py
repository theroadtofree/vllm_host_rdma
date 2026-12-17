# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Answer one prefix probe command.

Shared by the engine-thread fallback (:class:`LwdCloudControlProcessor`) and
the off-thread :class:`LwdProbeResponder`, so the two paths cannot drift apart.
"""

from __future__ import annotations

import time
from typing import Any

from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_control.lwd_comm.lwd_prefix import LwdPrefixManifest


def lwd_answer_probe(command: dict[str, Any], query: Any) -> dict[str, Any]:
    """Reply event of one probe command.

    Shared by the engine-thread fallback and the off-thread responder so the
    two paths cannot drift apart.
    """
    manifest: LwdPrefixManifest = command["manifest"]
    reply_key = command["reply_key"]
    engine_index = command["engine_index"]
    t_take = time.monotonic()
    t_cmd = command.get("t_cmd")
    cmd_wait_ms = (t_take - t_cmd) * 1000.0 if t_cmd is not None else -1.0
    deadline = command.get("deadline")
    if deadline is not None and t_take >= deadline:
        event: dict[str, Any] = {
            "type": "probe",
            "request_id": reply_key,
            "engine_index": engine_index,
            "ok": False,
            "error": "probe command expired",
        }
    else:
        try:
            result = query.peek(manifest)
            lwd_logger.info(
                "[LWD][perf][cloud] probe_consumed req=%s "
                "cmd_wait_ms=%.1f probe_ms=%.1f",
                manifest.request_id,
                cmd_wait_ms,
                (time.monotonic() - t_take) * 1000.0,
            )
            event = {
                "type": "probe",
                "request_id": reply_key,
                "engine_index": engine_index,
                "ok": True,
                "result": result,
            }
        except Exception as exc:  # noqa: BLE001
            lwd_logger.exception("[LWD][ctrl] probe failed")
            event = {
                "type": "probe",
                "request_id": reply_key,
                "engine_index": engine_index,
                "ok": False,
                "error": str(exc),
            }
    return event
