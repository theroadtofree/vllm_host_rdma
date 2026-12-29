# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
import queue
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config.lwd import LwdConnectionId
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_engine import (
    LwdCloudEngineCoreMixin,
)
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_ledger import (
    LwdCloudLedger,
)
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_scheduler import (
    LwdCloudScheduler,
    _LwdRefillPending,
)
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_prefix_cache import (
    LwdPrefixReservations,
)
from vllm.v1.lwd_control.control_scheduler.lwd_base_engine import LwdBaseEngineCore
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LwdAbortNotify,
    LwdExtra,
    LwdRequestNotify,
)
from vllm.v1.request import RequestStatus

_CONNECTION = LwdConnectionId(0, 0, 0)


def _cloud_engine() -> LwdCloudEngineCoreMixin:
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine._lwd_prefix_enabled = True
    # Retirement (abort) touches these two scheduler maps; a bare
    # SimpleNamespace would raise AttributeError inside retire_request.
    engine.scheduler = SimpleNamespace(lwd_recv_rows={}, pending_c2e=[])
    engine._lwd_ledger = LwdCloudLedger(engine.scheduler)
    # A legitimate ADD always follows a RequestNotify that registered the route.
    engine._lwd_ledger.request_routes["r"] = object()
    engine._lwd_send_prefix_ready = Mock()
    engine._lwd_engine_index = 0
    engine.cloud_control_event_queue = queue.Queue()
    return engine


def _generation_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[LwdCloudEngineCoreMixin, list]:
    """Real RequestNotify/Abort/retire methods with request construction stubbed."""
    engine = _cloud_engine()
    engine.lwd_config = SimpleNamespace(instance_id=0)
    engine.engines_running = False
    engine.scheduler.requests = {"r": object()}
    engine.scheduler._lwd_refill_gate = set()
    engine.scheduler._lwd_refill_pending = {}
    engine.scheduler.lwd_prefix_reservations = Mock()
    engine._lwd_ledger.request_routes["r"] = LwdPeer(0, 0)
    engine.aborts_queue = queue.Queue()
    engine.input_queue = queue.Queue()
    sent = []
    monkeypatch.setattr(
        engine,
        "_lwd_send_until_queued",
        lambda peer, message: sent.append((peer, message)),
    )
    monkeypatch.setattr(
        LwdCloudEngineCoreMixin,
        "_lwd_build_request",
        lambda _self, notify, _extra: SimpleNamespace(
            request_id=notify.request_id,
            lwd_prefix_nonce=notify.prefix_nonce,
            use_structured_output=False,
        ),
    )
    return engine, sent


def test_add_request_reserves_before_native_add_then_replies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _cloud_engine()
    reservations = Mock()
    reservations.reserve.return_value = 32
    engine.scheduler.lwd_prefix_reservations = reservations
    request = SimpleNamespace(
        request_id="r", lwd_prefix_nonce=7, lwd_wire_hashes_adopted=True
    )
    added = []
    monkeypatch.setattr(
        LwdBaseEngineCore, "add_request", lambda _self, req, wave=0: added.append(req)
    )
    engine.add_request(request)

    reservations.reserve.assert_called_once_with(request)
    assert added == [request]
    engine._lwd_send_prefix_ready.assert_called_once_with("r", 32, 7)
    assert engine.cloud_control_event_queue.get_nowait() == {
        "type": "usage_start",
        "request_id": "r",
        "engine_index": 0,
        "prefix_nonce": 7,
    }


def test_add_request_without_prefix_cache_uses_native_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _cloud_engine()
    engine._lwd_prefix_enabled = False
    request = SimpleNamespace(
        request_id="r", lwd_prefix_nonce=7, lwd_wire_hashes_adopted=False
    )
    added = []
    monkeypatch.setattr(
        LwdBaseEngineCore, "add_request", lambda _self, req, wave=0: added.append(req)
    )

    engine.add_request(request)

    assert added == [request]
    engine._lwd_send_prefix_ready.assert_not_called()
    assert engine.cloud_control_event_queue.get_nowait()["prefix_nonce"] == 7


def test_add_request_without_prefix_cache_does_not_start_failed_add(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _cloud_engine()
    engine._lwd_prefix_enabled = False
    request = SimpleNamespace(request_id="r", lwd_prefix_nonce=7)
    monkeypatch.setattr(
        LwdBaseEngineCore,
        "add_request",
        Mock(side_effect=RuntimeError("native add failed")),
    )

    with pytest.raises(RuntimeError, match="native add failed"):
        engine.add_request(request)
    assert engine.cloud_control_event_queue.empty()


def test_coordination_poll_wakes_engine_for_remaining_commands() -> None:
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine._lwd_probe_query = Mock()
    processor = Mock()
    processor.poll.return_value = 32
    engine.cloud_control_processor = processor
    engine._lwd_control_processor = processor
    engine._lwd_coord_pending = queue.Queue()
    engine._lwd_coord_pending.put({"type": "probe"})
    engine.input_queue = queue.Queue()

    engine._lwd_poll_coordination()

    request_type, payload = engine.input_queue.get_nowait()
    assert request_type.name == "WAKEUP"
    assert payload is None


def test_reserve_failure_replies_error_without_native_add(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _cloud_engine()
    reservations = Mock()
    reservations.reserve.side_effect = RuntimeError("no blocks")
    engine.scheduler.lwd_prefix_reservations = reservations
    request = SimpleNamespace(
        request_id="r", lwd_prefix_nonce=7, lwd_wire_hashes_adopted=True
    )
    native_add = Mock()
    monkeypatch.setattr(LwdBaseEngineCore, "add_request", native_add)

    engine.add_request(request)

    native_add.assert_not_called()
    engine._lwd_send_prefix_ready.assert_called_once_with("r", 0, 7, error="no blocks")
    assert engine.cloud_control_event_queue.empty()


def test_active_duplicate_replies_error_without_native_add(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _cloud_engine()
    engine.scheduler.requests = {"r": object()}
    engine.scheduler.lwd_prefix_reservations = Mock()
    request = SimpleNamespace(
        request_id="r", lwd_prefix_nonce=7, lwd_wire_hashes_adopted=True
    )
    native_add = Mock()
    monkeypatch.setattr(LwdBaseEngineCore, "add_request", native_add)

    engine.add_request(request)

    native_add.assert_not_called()
    engine.scheduler.lwd_prefix_reservations.reserve.assert_not_called()
    engine._lwd_send_prefix_ready.assert_called_once_with(
        "r", 0, 7, error="duplicate active request id"
    )


def test_request_build_adopts_wire_hashes_and_skip_reading() -> None:
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine.request_block_hasher = Mock(return_value=[])
    engine._lwd_hash_block_size = 2
    engine.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_hidden_size=lambda: 8,
            dtype=torch.float32,
        )
    )
    notify = LwdRequestNotify(
        "r",
        4,
        block_hashes=[b"h0", b"h1"],
        prefix_nonce=7,
        skip_reading_prefix_cache=True,
    )

    request = engine._lwd_build_request(notify, LwdExtra())

    assert request.block_hashes == [b"h0", b"h1"]
    assert request.lwd_wire_hashes_adopted
    assert request.lwd_prefix_nonce == 7
    assert request.skip_reading_prefix_cache


@pytest.mark.parametrize("wire_hashes", [[], [b"h0"]])
def test_request_build_never_hashes_meta_embeds_on_wire_chain_mismatch(
    wire_hashes: list[bytes],
) -> None:
    """A missing/partial edge chain must not fall back to local hashing.

    The cloud request owns a meta prompt-embeds placeholder, so the local
    hasher raises ``Cannot copy out of meta tensor`` (seen under concurrent
    gateway/probe requests whose chain length differs from the cloud block
    count).  Admission must fail closed through ``lwd_wire_hashes_adopted``
    instead.
    """
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine.request_block_hasher = Mock(
        side_effect=AssertionError("local hasher read placeholder input")
    )
    engine._lwd_hash_block_size = 2
    engine.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_hidden_size=lambda: 8,
            dtype=torch.float32,
        )
    )
    notify = LwdRequestNotify(
        "r",
        4,
        block_hashes=wire_hashes,
        prefix_nonce=7,
    )

    request = engine._lwd_build_request(notify, LwdExtra())

    assert request.block_hashes == wire_hashes
    assert not request.lwd_wire_hashes_adopted
    engine.request_block_hasher.assert_not_called()


@pytest.mark.parametrize("prompt_tokens", [3, 4])
def test_decode_never_hashes_or_caches_output_blocks(prompt_tokens: int) -> None:
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine.request_block_hasher = Mock(
        side_effect=AssertionError("local hasher read placeholder input")
    )
    engine._lwd_hash_block_size = 2
    engine.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_hidden_size=lambda: 8,
            dtype=torch.float32,
        )
    )
    wire_hashes = [f"h{i}".encode() for i in range(prompt_tokens // 2)]
    request = engine._lwd_build_request(
        LwdRequestNotify(
            "r",
            prompt_tokens,
            block_hashes=wire_hashes,
            prefix_nonce=7,
        ),
        LwdExtra(),
    )
    assert request.block_hashes == wire_hashes
    assert request.shared_prefix_boundary == 0

    request.append_output_token_ids([11, 12, 13])

    assert request.num_output_tokens == 3
    assert request.block_hashes == wire_hashes
    engine.request_block_hasher.assert_not_called()

    coordinator = Mock()
    coordinator.get_num_blocks_to_allocate.return_value = 0
    coordinator.allocate_new_blocks.return_value = ([],)
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.max_model_len = 100
    manager.lwd_prefix_caching = True
    manager.retained_hit_group_ids = ()
    manager.empty_kv_cache_blocks = KVCacheBlocks(((),))
    manager.coordinator = coordinator
    manager.block_pool = SimpleNamespace(get_num_free_blocks=lambda: 100)
    manager.watermark_blocks = 0

    new_blocks = manager.allocate_slots(
        request,
        request.num_tokens,
        has_scheduled_reqs=False,
    )

    assert new_blocks is not None
    coordinator.cache_blocks.assert_called_once_with(request, prompt_tokens)


@pytest.mark.parametrize("prompt_tokens", [3, 4])
def test_async_output_update_never_hashes_or_caches_output_blocks(
    prompt_tokens: int,
) -> None:
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine.request_block_hasher = Mock(
        side_effect=AssertionError("local hasher read placeholder input")
    )
    engine._lwd_hash_block_size = 2
    engine.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_hidden_size=lambda: 8,
            dtype=torch.float32,
        )
    )
    wire_hashes = [f"h{i}".encode() for i in range(prompt_tokens // 2)]
    request = engine._lwd_build_request(
        LwdRequestNotify("r", prompt_tokens, block_hashes=wire_hashes), LwdExtra()
    )
    request.status = RequestStatus.RUNNING
    output_token_ids = [11, 12, 13]
    request.num_computed_tokens = request.num_tokens + len(output_token_ids)
    request.num_output_placeholders = len(output_token_ids)

    manager = KVCacheManager.__new__(KVCacheManager)
    manager.enable_caching = True
    manager.lwd_prefix_caching = True
    manager.coordinator = Mock()
    scheduler = object.__new__(AsyncScheduler)
    scheduler.max_model_len = 100
    scheduler.kv_cache_manager = manager

    new_token_ids, stopped = scheduler._update_request_with_output(
        request, output_token_ids
    )

    assert new_token_ids == output_token_ids
    assert not stopped
    assert request.block_hashes == wire_hashes
    engine.request_block_hasher.assert_not_called()
    manager.coordinator.cache_blocks.assert_called_once_with(request, prompt_tokens)


@pytest.mark.parametrize(
    ("done", "expected_args"),
    [
        (("refill_done", "r", 0), ("r", 0)),
        (("refill_done", "r", 7), ("r", 7)),
    ],
)
def test_refill_done_bypasses_watermark_recording(
    monkeypatch: pytest.MonkeyPatch,
    done: tuple[object, ...],
    expected_args: tuple[object, ...],
) -> None:
    class DoneMq:
        def __init__(self) -> None:
            self.items = [done]

        def dequeue(self, timeout: int) -> tuple[object, ...]:
            if self.items:
                return self.items.pop(0)
            raise TimeoutError

    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine._lwd_done_mqs = {_CONNECTION: DoneMq()}
    engine.scheduler = SimpleNamespace(lwd_refill_done=Mock())
    from vllm_ascend.worker.lwd_cloud_model import lwd_pre_recv

    record = Mock()
    monkeypatch.setattr(lwd_pre_recv, "record_irecv_completions", record)

    engine._lwd_drain_irecv_completions()

    engine.scheduler.lwd_refill_done.assert_called_once_with(*expected_args)
    record.assert_not_called()


def test_send_refill_carries_generation() -> None:
    engine = object.__new__(LwdCloudEngineCoreMixin)
    peer = object()
    engine._lwd_ledger = LwdCloudLedger(SimpleNamespace())
    engine._lwd_ledger.request_routes = {"r": peer}
    engine._lwd_send_until_queued = Mock()

    engine._lwd_send_refill("r", 16, 32, 7)

    actual_peer, notify = engine._lwd_send_until_queued.call_args.args
    assert actual_peer is peer
    assert (notify.request_id, notify.prefix_nonce) == ("r", 7)


def test_prefix_with_kv_connector_fails_before_startup() -> None:
    config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        kv_transfer_config=SimpleNamespace(),
    )

    with pytest.raises(ValueError, match="external hits bypass.*READY"):
        LwdCloudEngineCoreMixin(vllm_config=config, lwd_dp_size=1)


def test_stale_add_after_abort_is_dropped_without_scheduling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Abort retiring the generation before the ADD is consumed must not
    resurrect the request: no native add, no READY, no reservation, no raise."""
    engine = _cloud_engine()
    engine._lwd_ledger.request_routes.pop("r")
    engine._lwd_ledger.retired_routes["r"] = object()
    engine._lwd_ledger.retire_pending_add("r", 7)
    reservations = Mock()
    engine.scheduler.lwd_prefix_reservations = reservations
    request = SimpleNamespace(
        request_id="r", lwd_prefix_nonce=7, lwd_wire_hashes_adopted=True
    )
    native_add = Mock()
    monkeypatch.setattr(LwdBaseEngineCore, "add_request", native_add)

    engine.add_request(request)

    native_add.assert_not_called()
    reservations.reserve.assert_not_called()
    engine._lwd_send_prefix_ready.assert_not_called()
    assert engine.cloud_control_event_queue.empty()
    # The tombstone is consumed exactly once.
    assert engine._lwd_ledger.retired_pending_add == {}


def test_add_without_route_or_tombstone_fails_fast() -> None:
    """An ADD that never followed RequestNotify is a wiring bug, not a race."""
    engine = _cloud_engine()
    engine._lwd_ledger.request_routes.pop("r")
    request = SimpleNamespace(
        request_id="r", lwd_prefix_nonce=7, lwd_wire_hashes_adopted=True
    )

    with pytest.raises(RuntimeError, match="ADD without a request route"):
        engine.add_request(request)


def test_new_generation_after_abort_is_admitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A different nonce is a fresh generation and must still be admitted."""
    engine = _cloud_engine()
    reservations = Mock()
    reservations.reserve.return_value = 32
    engine.scheduler.lwd_prefix_reservations = reservations
    engine._lwd_ledger.retire_pending_add("r", 6)
    request = SimpleNamespace(
        request_id="r", lwd_prefix_nonce=7, lwd_wire_hashes_adopted=True
    )
    added = []
    monkeypatch.setattr(
        LwdBaseEngineCore, "add_request", lambda _self, req, wave=0: added.append(req)
    )

    engine.add_request(request)

    assert added == [request]
    engine._lwd_send_prefix_ready.assert_called_once_with("r", 32, 7)
    # A fresh generation releases the stale tombstone on its way in.
    assert engine._lwd_ledger.retired_pending_add == {}


def test_send_prefix_ready_without_route_does_not_raise() -> None:
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine._lwd_ledger = LwdCloudLedger(SimpleNamespace())

    engine._lwd_send_prefix_ready("gone", 0, 7, error="boom")


def test_send_refill_without_route_does_not_raise() -> None:
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine._lwd_ledger = LwdCloudLedger(SimpleNamespace())

    engine._lwd_send_refill("gone", 16, 32, 7)


def test_abort_before_queued_add_drops_stale_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end of the race: RequestNotify registered the route, AbortNotify
    is processed first, then the queued ADD must be dropped silently."""
    engine = _cloud_engine()
    engine.scheduler.requests = {}
    engine.scheduler._lwd_refill_gate = set()
    engine.scheduler._lwd_refill_pending = {}
    engine.scheduler.lwd_prefix_reservations = Mock()
    engine.aborts_queue = queue.Queue()
    engine.input_queue = queue.Queue()
    engine._lwd_ledger.request_nonces["r"] = 7
    request = SimpleNamespace(
        request_id="r", lwd_prefix_nonce=7, lwd_wire_hashes_adopted=True
    )
    native_add = Mock()
    monkeypatch.setattr(LwdBaseEngineCore, "add_request", native_add)

    engine._lwd_handle_abort_notify(LwdAbortNotify("r", prefix_nonce=7))
    assert engine._lwd_ledger.retired_pending_add == {"r": 7}

    engine.add_request(request)

    native_add.assert_not_called()
    engine._lwd_send_prefix_ready.assert_not_called()
    assert engine._lwd_ledger.retired_pending_add == {}


def test_abort_overtakes_queued_add(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FIFO-faithful race reproduction.

    RequestNotify and AbortNotify both land on the IO thread first. Processing
    RequestNotify appends its ADD to the queue tail, so the abort is consumed
    before that ADD; the abort retires the route and the late ADD must be
    dropped silently instead of resurrecting the cancelled generation.
    """
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine._lwd_prefix_enabled = True
    engine.lwd_config = SimpleNamespace(instance_id=0)
    engine.engines_running = False
    engine.scheduler = SimpleNamespace(
        requests={},
        _lwd_refill_gate=set(),
        _lwd_refill_pending={},
        lwd_recv_rows={},
        pending_c2e=[],
        lwd_prefix_reservations=Mock(),
    )
    engine.scheduler.lwd_prefix_reservations.reserve.return_value = 32
    engine._lwd_ledger = LwdCloudLedger(engine.scheduler)
    engine._lwd_engine_index = 0
    engine.cloud_control_event_queue = queue.Queue()
    engine.aborts_queue = queue.Queue()
    engine.input_queue = queue.Queue()
    engine._lwd_send_prefix_ready = Mock()
    # This case pins queue ordering and route retirement, not request building.
    monkeypatch.setattr(
        LwdCloudEngineCoreMixin,
        "_lwd_build_request",
        lambda _self, notify, extra: SimpleNamespace(
            request_id=notify.request_id,
            lwd_prefix_nonce=notify.prefix_nonce,
            lwd_wire_hashes_adopted=True,
            use_structured_output=False,
        ),
    )
    added: list[object] = []
    monkeypatch.setattr(
        LwdBaseEngineCore,
        "add_request",
        lambda _self, req, wave=0: added.append(req),
    )

    peer = LwdPeer(0, 0)
    engine.input_queue.put_nowait(
        (
            EngineCoreRequestType.WAKEUP,
            (peer, LwdRequestNotify("r", 4, prefix_nonce=7), LwdExtra()),
        )
    )
    engine.input_queue.put_nowait(
        (
            EngineCoreRequestType.WAKEUP,
            (peer, LwdAbortNotify("r", prefix_nonce=7), LwdExtra()),
        )
    )

    # Drain in FIFO order exactly as the engine thread would: RequestNotify
    # appends its ADD behind the queued abort, so the abort runs first.
    while not engine.input_queue.empty():
        request_type, payload = engine.input_queue.get_nowait()
        if request_type == EngineCoreRequestType.WAKEUP:
            engine._lwd_handle_edge_message(*payload)
        elif request_type == EngineCoreRequestType.ADD:
            engine.add_request(payload[0], payload[1])

    assert added == []
    engine._lwd_send_prefix_ready.assert_not_called()
    assert engine._lwd_ledger.retired_pending_add == {}


def test_zero_nonce_replaces_old_generation_and_drives_retire_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, sent = _generation_engine(monkeypatch)
    engine._lwd_ledger.request_nonces["r"] = 7

    engine._lwd_handle_request_notify(
        LwdRequestNotify("r", 4, prefix_nonce=0), LwdExtra()
    )
    engine._lwd_retire_connection_requests(_CONNECTION)

    assert sent[0][1].prefix_nonces == [0]


def test_stale_abort_cannot_retire_known_zero_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _sent = _generation_engine(monkeypatch)
    engine._lwd_handle_request_notify(
        LwdRequestNotify("r", 4, prefix_nonce=0), LwdExtra()
    )

    engine._lwd_handle_abort_notify(LwdAbortNotify("r", prefix_nonce=7))

    assert engine._lwd_ledger.request_nonces["r"] == 0
    assert "r" in engine._lwd_ledger.request_routes
    assert engine.aborts_queue.empty()


def test_zero_abort_retires_the_current_zero_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _sent = _generation_engine(monkeypatch)
    engine._lwd_handle_request_notify(
        LwdRequestNotify("r", 4, prefix_nonce=0), LwdExtra()
    )

    engine._lwd_handle_abort_notify(LwdAbortNotify("r", prefix_nonce=0))

    assert "r" not in engine._lwd_ledger.request_routes
    assert engine.aborts_queue.get_nowait() == ["r"]


def _speculative_request(predicted: int) -> SimpleNamespace:
    """A request whose edge enqueued at its probe hit without waiting for READY."""
    return SimpleNamespace(
        request_id="r",
        lwd_prefix_nonce=7,
        lwd_wire_hashes_adopted=True,
        lwd_prefix_speculative=True,
        lwd_prefix_start=predicted,
        block_hashes=[b"h0", b"h1", b"h2", b"h3"],
        num_prompt_tokens=4106,
    )


def _speculative_engine(
    reserved: int, replay_tokens: int = 0
) -> tuple[LwdCloudEngineCoreMixin, Mock, Mock]:
    engine = _cloud_engine()
    reservations = Mock()
    reservations.reserve.return_value = reserved
    engine.scheduler.lwd_prefix_reservations = reservations
    engine.scheduler.connector = None
    engine.scheduler.prefix_replay_tokens = replay_tokens
    engine.scheduler.lwd_request_refill = Mock()
    return engine, reservations, engine.scheduler.lwd_request_refill


def _silence_speculative_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(LwdBaseEngineCore, "add_request", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_engine.lwd_logger",
        Mock(),
    )


@pytest.mark.parametrize(
    ("reserved", "replay_tokens", "expected_refill"),
    [
        (1024, 0, (1024, 3584, 1024)),
        (1024, 64, (960, 3520, 1024)),
        # A hit just below the probe hit still needs the replay window the
        # batch starts from, which lies below the edge's own first row.
        (3552, 64, (3488, 3520, 3552)),
    ],
)
def test_speculative_shortfall_refills_rows_below_the_edge_start(
    monkeypatch: pytest.MonkeyPatch,
    reserved: int,
    replay_tokens: int,
    expected_refill: tuple[int, int, int],
) -> None:
    engine, reservations, refill = _speculative_engine(reserved, replay_tokens)
    _silence_speculative_logs(monkeypatch)
    request = _speculative_request(predicted=3584)

    engine.add_request(request)

    reservations.release.assert_not_called()
    engine._lwd_send_prefix_ready.assert_called_once_with("r", reserved, 7)
    # Both ends step back by the replay window: the native batch starts at
    # hit - R, so the refill runs from f(reserved) up to the edge's first row
    # f(probe hit).
    refill.assert_called_once_with(request, *expected_refill)


@pytest.mark.parametrize("replay_tokens", [0, 64])
def test_speculative_larger_reservation_is_truncated_to_the_edge_start(
    monkeypatch: pytest.MonkeyPatch, replay_tokens: int
) -> None:
    engine, reservations, refill = _speculative_engine(4096, replay_tokens)
    groups = object()
    reservations.snapshot.return_value = ([groups], 4096, 0)
    truncated = object()
    reservations.truncate.return_value = truncated
    _silence_speculative_logs(monkeypatch)
    request = _speculative_request(predicted=3584)

    engine.add_request(request)

    reservations.snapshot.assert_called_once_with(request)
    reservations.release.assert_called_once_with("r")
    reservations.reserve_hit.assert_called_once_with(request, truncated, 3584, 0)
    assert request.lwd_resume_cap_tokens == 3584
    refill.assert_not_called()
    engine._lwd_send_prefix_ready.assert_called_once_with("r", 3584, 7)


def test_speculative_zero_edge_start_is_truncated_to_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A probe miss (wire start 0) must not be scheduled from a larger
    reservation: the edge streams from row 0, so the cloud starts there too."""
    engine, reservations, refill = _speculative_engine(2688)
    groups = object()
    reservations.snapshot.return_value = ([groups], 2688, 0)
    truncated = object()
    reservations.truncate.return_value = truncated
    _silence_speculative_logs(monkeypatch)
    request = _speculative_request(predicted=0)

    engine.add_request(request)

    reservations.release.assert_called_once_with("r")
    reservations.reserve_hit.assert_called_once_with(request, truncated, 0, 0)
    assert request.lwd_resume_cap_tokens == 0
    refill.assert_not_called()
    engine._lwd_send_prefix_ready.assert_called_once_with("r", 0, 7)


@pytest.mark.parametrize("replay_tokens", [0, 64])
def test_speculative_matching_hit_needs_no_correction(
    monkeypatch: pytest.MonkeyPatch, replay_tokens: int
) -> None:
    engine, reservations, refill = _speculative_engine(3584, replay_tokens)
    _silence_speculative_logs(monkeypatch)

    engine.add_request(_speculative_request(predicted=3584))

    reservations.release.assert_not_called()
    refill.assert_not_called()
    engine._lwd_send_prefix_ready.assert_called_once_with("r", 3584, 7)


def test_waiting_edge_keeps_the_reservation_authoritative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, reservations, refill = _speculative_engine(reserved=1024)
    _silence_speculative_logs(monkeypatch)
    request = _speculative_request(predicted=3584)
    request.lwd_prefix_speculative = False

    engine.add_request(request)

    reservations.release.assert_not_called()
    refill.assert_not_called()
    engine._lwd_send_prefix_ready.assert_called_once_with("r", 1024, 7)


def test_lwd_request_refill_gates_the_generation_and_asks_the_edge() -> None:
    scheduler = object.__new__(LwdCloudScheduler)
    scheduler._lwd_refill_gate = set()
    scheduler._lwd_refill_pending = {}
    sender = Mock()
    scheduler.lwd_refill_sender = sender
    request = SimpleNamespace(request_id="r", lwd_prefix_nonce=7)

    scheduler.lwd_request_refill(request, 1024, 3584, 1024)

    assert scheduler._lwd_refill_gate == {"r"}
    assert scheduler._lwd_refill_pending == {"r": _LwdRefillPending(1024, 7)}
    sender.assert_called_once_with("r", 1024, 3584, 7)

    scheduler.lwd_refill_sender = None
    with pytest.raises(RuntimeError, match="refill channel is not wired"):
        scheduler.lwd_request_refill(request, 0, 512, 0)


def _refill_deadline_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[LwdCloudEngineCoreMixin, list]:
    """One gated generation with the real abort path; only the transport is stubbed."""
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine.lwd_config = SimpleNamespace(
        topology=SimpleNamespace(dynamic_membership=False), instance_id=0
    )
    engine.scheduler = SimpleNamespace(
        requests={"r": object()},
        lwd_recv_rows={},
        pending_c2e=[],
        _lwd_refill_gate={"r"},
        _lwd_refill_pending={"r": _LwdRefillPending(1024, 7)},
        _lwd_refill_deadlines={"r": time.monotonic() - 1.0},
        lwd_prefix_reservations=Mock(),
    )
    engine._lwd_ledger = LwdCloudLedger(engine.scheduler)
    engine._lwd_ledger.request_routes["r"] = LwdPeer(0, 0)
    engine._lwd_ledger.request_nonces["r"] = 7
    engine._lwd_ledger.request_epochs["r"] = 0
    engine._lwd_connection_epochs = {_CONNECTION: 0}
    engine._lwd_negotiation_waiters = {}
    engine._lwd_request_deadlines = {}
    engine._lwd_prompt_offsets = {}
    engine._lwd_up_progress = {}
    engine.aborts_queue = queue.Queue()
    engine.input_queue = queue.Queue()
    sent: list = []
    monkeypatch.setattr(
        engine,
        "_lwd_send_until_queued",
        lambda peer, message, **_kwargs: sent.append((peer, message)),
    )
    return engine, sent


def test_refill_deadline_aborts_the_gated_generation_and_frees_its_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, sent = _refill_deadline_engine(monkeypatch)

    engine._lwd_check_refill_deadlines(time.monotonic())

    assert engine.scheduler._lwd_refill_pending == {}
    assert engine.scheduler._lwd_refill_gate == set()
    assert engine.scheduler._lwd_refill_deadlines == {}
    engine.scheduler.lwd_prefix_reservations.release.assert_called_once_with("r")
    assert [message.req_ids for _peer, message in sent] == [["r"]]


def test_refill_deadline_waits_for_the_configured_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, sent = _refill_deadline_engine(monkeypatch)
    engine.scheduler._lwd_refill_deadlines["r"] = time.monotonic() + 60.0

    engine._lwd_check_refill_deadlines(time.monotonic())

    assert engine.scheduler._lwd_refill_pending == {"r": _LwdRefillPending(1024, 7)}
    engine.scheduler.lwd_prefix_reservations.release.assert_not_called()
    assert sent == []


def test_refill_deadline_drops_the_state_of_a_newer_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gate left by a retired generation must not lock the next request
    that reuses the id."""
    engine, sent = _refill_deadline_engine(monkeypatch)
    engine._lwd_ledger.request_nonces["r"] = 8

    engine._lwd_check_refill_deadlines(time.monotonic())

    assert engine.scheduler._lwd_refill_pending == {}
    assert engine.scheduler._lwd_refill_gate == set()
    assert engine.scheduler._lwd_refill_deadlines == {}
    engine.scheduler.lwd_prefix_reservations.release.assert_not_called()
    assert sent == []


def test_refill_deadline_is_recorded_and_cleared_when_the_rows_land() -> None:
    scheduler = object.__new__(LwdCloudScheduler)
    scheduler._lwd_refill_gate = set()
    scheduler._lwd_refill_pending = {}
    scheduler._lwd_refill_deadlines = {}
    scheduler.requests = {}
    scheduler.lwd_prefix_hits = {}
    scheduler.lwd_refill_sender = Mock()
    scheduler.lwd_refill_timeout_s = 30.0
    request = SimpleNamespace(request_id="r", lwd_prefix_nonce=7)

    scheduler.lwd_request_refill(request, 1024, 3584, 1024)

    assert 0.0 < scheduler._lwd_refill_deadlines["r"] - time.monotonic() <= 30.0

    scheduler.lwd_refill_done("r", 7)

    assert scheduler._lwd_refill_deadlines == {}


def _orphan_reservations() -> LwdPrefixReservations:
    block = SimpleNamespace(is_null=False)
    manager = SimpleNamespace(
        coordinator=Mock(), block_pool=Mock(), lwd_prefix_caching=False
    )
    manager.coordinator.find_longest_cache_hit.return_value = (([block],), 16, 0)
    manager.coordinator.single_type_managers = (SimpleNamespace(block_size=16),)
    reservations = LwdPrefixReservations(manager)
    reservations.reserve(
        SimpleNamespace(
            request_id="r",
            num_prompt_tokens=64,
            block_hashes=["a", "b"],
            skip_reading_prefix_cache=False,
        )
    )
    return reservations


def _orphan_engine(reservations: LwdPrefixReservations) -> LwdCloudEngineCoreMixin:
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine.scheduler = SimpleNamespace(
        requests={}, lwd_prefix_reservations=reservations
    )
    engine._lwd_ledger = LwdCloudLedger(engine.scheduler)
    engine._lwd_negotiation_waiters = {}
    engine._lwd_request_deadlines = {}
    return engine


def test_orphan_reservation_is_released_after_the_grace_period() -> None:
    reservations = _orphan_reservations()
    engine = _orphan_engine(reservations)

    engine._lwd_check_orphan_reservations(time.monotonic() + 31.0)

    assert not reservations.has("r")


def test_reservation_waits_for_the_grace_period() -> None:
    reservations = _orphan_reservations()
    engine = _orphan_engine(reservations)

    engine._lwd_check_orphan_reservations(time.monotonic())

    assert reservations.has("r")


def test_reservation_with_a_live_request_is_kept() -> None:
    reservations = _orphan_reservations()
    engine = _orphan_engine(reservations)
    engine.scheduler.requests = {"r": object()}

    engine._lwd_check_orphan_reservations(time.monotonic() + 31.0)

    assert reservations.has("r")


def test_reservation_behind_a_negotiation_waiter_is_kept() -> None:
    reservations = _orphan_reservations()
    engine = _orphan_engine(reservations)
    engine._lwd_negotiation_waiters = {"r": object()}

    engine._lwd_check_orphan_reservations(time.monotonic() + 31.0)

    assert reservations.has("r")


def test_reservation_behind_an_execution_deadline_is_kept() -> None:
    reservations = _orphan_reservations()
    engine = _orphan_engine(reservations)
    engine._lwd_request_deadlines = {"r": (time.monotonic() + 600.0, 7, 0)}

    engine._lwd_check_orphan_reservations(time.monotonic() + 31.0)

    assert reservations.has("r")


def _pressure_engine(
    reservations: LwdPrefixReservations | None, gate: set[str]
) -> LwdCloudEngineCoreMixin:
    engine = object.__new__(LwdCloudEngineCoreMixin)
    engine.scheduler = SimpleNamespace(
        requests={},
        lwd_prefix_reservations=reservations,
        _lwd_refill_gate=gate,
        _lwd_refill_pending={},
        _lwd_refill_deadlines={},
    )
    engine._lwd_negotiation_waiters = {}
    engine._lwd_request_deadlines = {}
    engine._lwd_last_reclaim_alert_s = 0.0
    return engine


def _pressure_reservations(count: int) -> LwdPrefixReservations:
    block = SimpleNamespace(is_null=False)
    manager = SimpleNamespace(
        coordinator=Mock(), block_pool=Mock(), lwd_prefix_caching=False
    )
    manager.coordinator.find_longest_cache_hit.return_value = (([block],), 16, 0)
    manager.coordinator.single_type_managers = (SimpleNamespace(block_size=16),)
    reservations = LwdPrefixReservations(manager)
    for index in range(count):
        reservations.reserve(
            SimpleNamespace(
                request_id=f"r{index}",
                num_prompt_tokens=64,
                block_hashes=["a", "b"],
                skip_reading_prefix_cache=False,
            )
        )
    return reservations


def test_reclaim_pressure_alerts_when_gated_refills_pile_up(
    lwd_records: list[logging.LogRecord],
) -> None:
    engine = _pressure_engine(None, {f"r{i}" for i in range(8)})

    engine._lwd_alert_reclaim_pressure(time.monotonic())

    assert any("reclaim pressure: stuck_gates=8" in r.getMessage() for r in lwd_records)


def test_reclaim_pressure_counts_unreferenced_reservations(
    lwd_records: list[logging.LogRecord],
) -> None:
    engine = _pressure_engine(_pressure_reservations(8), set())

    engine._lwd_alert_reclaim_pressure(time.monotonic())

    assert any("unreferenced_reservations=8" in r.getMessage() for r in lwd_records)


def test_reclaim_pressure_is_quiet_below_the_threshold(
    lwd_records: list[logging.LogRecord],
) -> None:
    engine = _pressure_engine(_pressure_reservations(1), {f"r{i}" for i in range(7)})

    engine._lwd_alert_reclaim_pressure(time.monotonic())

    assert not any("reclaim pressure" in r.getMessage() for r in lwd_records)


def test_reclaim_pressure_alert_is_rate_limited(
    lwd_records: list[logging.LogRecord],
) -> None:
    engine = _pressure_engine(None, {f"r{i}" for i in range(8)})
    now = time.monotonic()

    engine._lwd_alert_reclaim_pressure(now)
    engine._lwd_alert_reclaim_pressure(now + 1.0)

    assert sum("reclaim pressure" in r.getMessage() for r in lwd_records) == 1


def _gated_generation_engine(
    nonce: int = 5,
) -> tuple[LwdCloudEngineCoreMixin, SimpleNamespace]:
    """One request waiting on the refill gate of its own generation."""
    engine = object.__new__(LwdCloudEngineCoreMixin)
    scheduler = SimpleNamespace(
        _lwd_refill_gate={"r"},
        _lwd_refill_pending={"r": _LwdRefillPending(8, nonce)},
        _lwd_refill_deadlines={"r": time.monotonic() + 90.0},
    )
    engine.scheduler = scheduler
    engine._lwd_ledger = LwdCloudLedger(scheduler)
    engine._lwd_ledger.request_nonces["r"] = nonce
    return engine, scheduler


def test_a_duplicate_notify_keeps_the_refill_gate_of_its_generation() -> None:
    engine, scheduler = _gated_generation_engine(nonce=5)

    engine._lwd_reset_refill_state_for_generation("r", 5)

    assert scheduler._lwd_refill_gate == {"r"}
    assert "r" in scheduler._lwd_refill_pending


def test_a_new_generation_drops_the_previous_refill_gate() -> None:
    engine, scheduler = _gated_generation_engine(nonce=5)

    engine._lwd_reset_refill_state_for_generation("r", 6)

    assert scheduler._lwd_refill_gate == set()
    assert scheduler._lwd_refill_pending == {}
    assert scheduler._lwd_refill_deadlines == {}


def test_sweep_drops_a_gate_without_a_pending_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _sent = _refill_deadline_engine(monkeypatch)
    engine.scheduler._lwd_refill_pending = {}

    engine._lwd_check_refill_deadlines(time.monotonic())

    assert engine.scheduler._lwd_refill_gate == set()
    assert engine.scheduler._lwd_refill_deadlines == {}


def test_sweep_retries_when_the_abort_leaves_the_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _sent = _refill_deadline_engine(monkeypatch)
    monkeypatch.setattr(engine, "_lwd_abort_request_safely", lambda *args: None)
    now = time.monotonic()

    engine._lwd_check_refill_deadlines(now)

    # The request was not aborted, so it stays gated and retries slowly.
    assert engine.scheduler._lwd_refill_gate == {"r"}
    assert engine.scheduler._lwd_refill_pending != {}
    assert engine.scheduler._lwd_refill_deadlines["r"] > now


def test_sweep_drops_a_record_when_the_gate_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _sent = _refill_deadline_engine(monkeypatch)
    engine.scheduler._lwd_refill_gate = None

    engine._lwd_check_refill_deadlines(time.monotonic())

    assert engine.scheduler._lwd_refill_pending == {}
    assert engine.scheduler._lwd_refill_deadlines == {}
