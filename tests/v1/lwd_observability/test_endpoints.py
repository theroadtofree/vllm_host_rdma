# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from dataclasses import replace

from vllm.config.lwd.topology import (
    LwdConnectionId,
    LwdDP,
    LwdDPConnection,
    LwdObservabilityConfig,
)
from vllm.v1.lwd_observability.runtime import LwdObservability


def _connection(edge_id=0, cloud_id=1, dp_idx=0):
    return LwdDPConnection(
        connection_id=LwdConnectionId(edge_id, cloud_id, dp_idx),
        edge=LwdDP(dp_idx=dp_idx, addr="10.0.0.1", ctrl_port=5000),
        cloud=LwdDP(dp_idx=dp_idx, addr="10.0.0.2", ctrl_port=6000, worker_count=3),
    )


def test_worker_endpoints_include_all_peer_ranks_and_dedup_local():
    runtime = LwdObservability()
    runtime._config = LwdObservabilityConfig()
    local, peers = runtime._build_endpoints(
        (_connection(), _connection()), "edge", 0, worker_rank=2
    )

    assert len(local) == 1
    assert local[0]["port"] == 9000
    assert local[0]["worker_rank"] == 2
    assert len(peers) == 1
    assert peers[0]["worker_rank"] is None
    assert peers[0]["port"] == 7000
    assert peers[0]["instance_id"] == 1


def test_worker_identity_is_persisted_in_last_state(tmp_path):
    runtime = LwdObservability()
    runtime.configure(
        LwdObservabilityConfig(enabled=True, snapshot_directory=str(tmp_path)),
        role="cloud",
        instance_id=1,
        connections=(_connection(),),
        worker_rank=2,
    )
    try:
        state_path = next(tmp_path.glob("cloud-1-*/last_state.json"))
        state = json.loads(state_path.read_text())
        assert state["worker_rank"] == 2
        assert state["dp_indices"] == [0]
    finally:
        runtime.shutdown()


def test_idle_connections_are_persisted_with_zero_counters(tmp_path):
    runtime = LwdObservability()
    runtime.configure(
        LwdObservabilityConfig(enabled=True, snapshot_directory=str(tmp_path)),
        role="edge",
        instance_id=0,
        connections=(_connection(cloud_id=1), _connection(cloud_id=2)),
        watchdog_enabled=False,
    )
    try:
        state_path = next(tmp_path.glob("edge-0-*/last_state.json"))
        state = json.loads(state_path.read_text())
        counters = {
            (item["connection"]["cloud_id"], item["channel"]): item
            for item in state["counters"]
        }
        assert set(counters) == {(1, "UP"), (1, "DOWN"), (2, "UP"), (2, "DOWN")}
        idle = counters[(2, "UP")]
        assert idle["send_posted_total"] == 0
        assert idle["send_done_total"] == 0
        assert idle["recv_posted_total"] == 0
        assert idle["recv_done_total"] == 0
        assert idle["range_sent_total"] == 0
        assert idle["c2e_received_total"] == 0
        assert idle["last_data_seqno"] is None
        assert idle["last_progress_at_ns"] == 0
    finally:
        runtime.shutdown()


def test_edge_peer_state_port_enables_cloud_to_collect_edges():
    runtime = LwdObservability()
    runtime._config = LwdObservabilityConfig()
    connection = replace(
        _connection(), edge=LwdDP(dp_idx=0, addr="10.0.0.1", peer_state_port=5000)
    )
    local, peers = runtime._build_endpoints((connection,), "cloud", 1, worker_rank=None)
    assert local[0]["port"] == 7000
    assert [item["port"] for item in peers] == [5000]
    assert local[0]["host"] == "10.0.0.2"


def test_missing_ctrl_port_disables_only_peer_collection():
    runtime = LwdObservability()
    runtime._config = LwdObservabilityConfig()
    connection = replace(
        _connection(), edge=LwdDP(dp_idx=0, addr="10.0.0.1", ctrl_port=None)
    )
    local, peers = runtime._build_endpoints((connection,), "cloud", 1, worker_rank=None)
    assert local[0]["port"] == 7000
    assert peers == []
