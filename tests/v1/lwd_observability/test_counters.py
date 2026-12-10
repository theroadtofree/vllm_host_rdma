# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config.lwd import LwdConnectionId
from vllm.v1.lwd_observability.counters import LwdPeerCounters


@pytest.fixture
def connection() -> LwdConnectionId:
    return LwdConnectionId(edge_id=0, cloud_id=1, dp_idx=2)


def test_counters_are_independent_by_peer_and_direction(connection):
    counters = LwdPeerCounters()
    counters.count(connection, "UP", "RANGE_SENT")
    counters.count(connection, "UP", "SEND_POSTED")
    counters.count(connection, "UP", "SEND_DONE")
    counters.count(connection, "DOWN", "RECV_POSTED")
    counters.count(connection, "DOWN", "RECV_DONE")
    counters.count(connection, "UP", "SEND_FAILED")
    counters.count(connection, "UP", "SEND_ABORTED")
    counters.count(connection, "DOWN", "RECV_FAILED")
    counters.count(connection, "DOWN", "RECV_ABORTED")

    snapshot = {
        (item["connection"]["cloud_id"], item["channel"]): item
        for item in counters.snapshot()
    }
    up = snapshot[(1, "UP")]
    down = snapshot[(1, "DOWN")]
    assert up["range_sent_total"] == 1
    assert up["send_posted_total"] == 1
    assert up["send_done_total"] == 1
    assert up["send_failed_total"] == 1
    assert up["send_aborted_total"] == 1
    assert up["recv_done_total"] == 0
    assert down["recv_posted_total"] == 1
    assert down["recv_done_total"] == 1
    assert down["recv_failed_total"] == 1
    assert down["recv_aborted_total"] == 1
    assert down["send_done_total"] == 0


def test_data_seqno_only_advances_high_watermark(connection):
    counters = LwdPeerCounters()
    assert counters.count(connection, "UP", "SEND_POSTED", 7) is True
    assert counters.count(connection, "UP", "SEND_DONE", 7) is False
    assert counters.count(connection, "UP", "SEND_POSTED", 6) is False
    assert counters.count(connection, "UP", "SEND_FAILED", 8) is True
    assert counters.count(connection, "UP", "SEND_ABORTED", 9) is True
    assert counters.snapshot()[0]["last_data_seqno"] == 9


def test_counter_snapshot_is_isolated_from_later_updates(connection):
    counters = LwdPeerCounters()
    counters.count(connection, "UP", "SEND_POSTED")
    snapshot = counters.snapshot()
    counters.count(connection, "UP", "SEND_POSTED")

    assert snapshot[0]["send_posted_total"] == 1
    assert counters.snapshot()[0]["send_posted_total"] == 2
