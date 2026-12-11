# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The idle-engine liveness driver: the control-plane IO thread queues ONE
sweep tick when a silence verdict is due, the engine thread (the single
writer) runs the sweep.

The step head only sweeps while the engine works, so this chain is what
judges a killed cloud on an idle edge — the verdict, its logs and the
teardown — instead of waiting for the next request. The engine is faked
with `object.__new__` (the real one needs a full torch/NPU assembly this
CPU-only suite cannot construct); only the driver's three dependencies —
the monitor, the debounce flag and the input queue — are seeded.
"""

from __future__ import annotations

import queue
import time
from typing import Any

import pytest

from vllm.config.lwd.topology import LwdConnectionId
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.lwd_control.control_edge_scheduler import (
    lwd_edge_engine,
    lwd_heartbeat,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
    LwdEdgeEngineCore,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_heartbeat import (
    LwdHeartbeatMonitor,
)
from vllm.v1.lwd_control.control_scheduler import lwd_base_engine

CONNECTION = LwdConnectionId(0, 0, 0)


def _idle_engine(*connections: LwdConnectionId) -> Any:
    engine: Any = object.__new__(LwdEdgeEngineCore)
    engine.input_queue = queue.Queue()
    engine._lwd_heartbeat = LwdHeartbeatMonitor(10.0, 1.0)
    engine._lwd_sweep_tick_queued = False
    for connection in connections:
        engine._lwd_heartbeat.note_adopted(connection)
    return engine


def _stale(engine: Any) -> None:
    """30 s without cloud activity: a verdict is due right now."""
    engine._lwd_heartbeat._hello_last[CONNECTION] = time.monotonic() - 30.0


def test_the_io_tick_queues_nothing_while_the_cloud_is_alive() -> None:
    engine = _idle_engine(CONNECTION)
    engine._lwd_on_control_io_tick()
    assert engine.input_queue.empty()
    assert not engine._lwd_sweep_tick_queued


def test_a_due_verdict_wakes_the_idle_engine_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notified: list = []
    monkeypatch.setattr(
        lwd_heartbeat,
        "notify_cloud_restarted",
        lambda cloud_id, dp_idx, reason: notified.append((cloud_id, dp_idx, reason)),
    )
    engine = _idle_engine(CONNECTION)
    _stale(engine)

    # IO thread, first tick: one sweep tick queued, flag set — and the
    # debounce blocks a second one until the engine handles it.
    engine._lwd_on_control_io_tick()
    assert engine._lwd_sweep_tick_queued
    engine._lwd_on_control_io_tick()
    assert engine.input_queue.qsize() == 1

    request_type, request = engine.input_queue.get_nowait()
    assert request_type == EngineCoreRequestType.WAKEUP
    assert request is lwd_edge_engine._LWD_HEARTBEAT_SWEEP_TICK

    # Engine thread handles the tick: verdict landed, teardown fired, flag
    # cleared — and a further IO tick stays quiet (nothing NEWLY silent).
    engine._handle_client_request(request_type, request)
    assert engine._lwd_heartbeat.frozen_silent_routes() == frozenset({CONNECTION})
    assert notified and "no cloud activity" in notified[0][2]
    assert not engine._lwd_sweep_tick_queued
    engine._lwd_on_control_io_tick()
    assert engine.input_queue.empty()


def test_a_rate_limited_sweep_requeues_on_the_next_io_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lwd_heartbeat, "notify_cloud_restarted", lambda *args: None
    )
    engine = _idle_engine(CONNECTION)
    _stale(engine)
    engine._lwd_on_control_io_tick()
    request_type, request = engine.input_queue.get_nowait()

    # A step-head sweep ran under one second ago: the tick's sweep no-ops,
    # the flag is cleared anyway, the verdict stays pending...
    engine._lwd_heartbeat._last_sweep = time.monotonic()
    engine._handle_client_request(request_type, request)
    assert not engine._lwd_sweep_tick_queued
    assert engine._lwd_heartbeat.pending_silence()
    # ...so the NEXT IO tick re-queues instead of waiting for traffic.
    engine._lwd_on_control_io_tick()
    assert engine.input_queue.qsize() == 1


def test_the_listener_forwards_the_tick_and_contains_a_raising_hook() -> None:
    engine = _idle_engine()
    calls: list = []
    engine._lwd_on_control_io_tick = lambda: calls.append(1)  # type: ignore[method-assign]
    lwd_base_engine._LwdEngineListener(engine).on_tick()
    assert calls == [1]

    def boom() -> None:
        raise RuntimeError("tick hook boom")

    # A raising hook must not kill the IO thread's tick loop.
    engine._lwd_on_control_io_tick = boom  # type: ignore[method-assign]
    lwd_base_engine._LwdEngineListener(engine).on_tick()
    assert calls == [1]
