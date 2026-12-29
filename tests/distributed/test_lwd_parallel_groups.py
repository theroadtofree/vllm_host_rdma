# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from typing import Any

import pytest

from vllm.config.lwd import LwdConfig, LwdConnectionId, LwdTopology
from vllm.distributed.lwd import (
    LwdChannelEndpoints,
    LwdParallelGroupsSpec,
    lwd_check_parallel_config,
)
from vllm.v1.lwd_control.lwd_comm.lwd_control_plane_factory import _lwd_validate_dp


def _instance(
    identity: int,
    ranks: list[list[int]],
    cloud: bool,
    addr: str | None = None,
    coordination: bool = False,
) -> dict[str, Any]:
    address = addr if addr is not None else f"10.{int(cloud)}.0.{identity + 1}"
    return {
        "id": identity,
        "dp": [
            {
                "dp_idx": index,
                "addr": address,
                "ranks": group,
                **({"ctrl_port": 5550 + index} if cloud else {}),
                **({"coord_port": 8150 + index} if cloud and coordination else {}),
            }
            for index, group in enumerate(ranks)
        ],
        **({"coordination": {"enabled": True}} if coordination else {}),
    }


def _topology(
    scene: str,
    edges: list[dict[str, Any]],
    clouds: list[dict[str, Any]],
    links: list[tuple[int, int]],
) -> LwdTopology:
    if scene == "edge_share":
        for edge in edges:
            if edge["id"] == 0:
                edge["api"] = {
                    "rpc_port": f"{edge['dp'][0]['addr']}:8100",
                }
                break
    world_size = len(
        {rank for dps in (*edges, *clouds) for dp in dps["dp"] for rank in dp["ranks"]}
    )
    return LwdTopology.from_dict(
        {
            "deployment": {
                "scene": scene,
                "hccl_world_size": world_size,
                "edges_num": len(edges),
                "clouds_num": len(clouds),
            },
            "feature_ctrl": {
                "scramble": {
                    "enable": False,
                    "custom_factor": None,
                },
            },
            "edges": edges,
            "clouds": clouds,
            "instance_links": [{"edge": e, "cloud": c} for e, c in links],
        }
    )


def test_single_pair_groups_each_side_and_pairs_the_first_ranks() -> None:
    spec = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [_instance(0, [[0, 1]], cloud=False)],
            [_instance(0, [[2, 3, 4, 5]], cloud=True)],
            [(0, 0)],
        )
    )

    assert spec.world_size == 6
    assert spec.tp_groups == ((0, 1), (2, 3, 4, 5))
    assert spec.singleton_groups == ((0,), (1,), (2,), (3,), (4,), (5,))
    # One DP per instance: DP groups degenerate to singletons and the EP
    # groups equal the TP groups, as before multi-DP.
    assert spec.dp_groups == spec.singleton_groups
    assert spec.ep_groups == spec.tp_groups
    assert spec.channel_endpoints == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 2),
    )
    assert spec.tp_group_of(4) == (2, 3, 4, 5)
    assert spec.channel_endpoints_of(2) == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 2),
    )
    assert spec.channel_endpoints_of(1) == ()


def test_single_pair_multi_dp_serves_every_cloud_dp_from_one_edge() -> None:
    spec = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [_instance(0, [[0], [0]], cloud=False)],
            [_instance(0, [[1, 2], [3, 4]], cloud=True)],
            [(0, 0)],
        )
    )

    assert spec.world_size == 5
    # The edge DPs share their ranks (one process), so the edge collapses to
    # one allocation; each cloud DP keeps its own.
    assert spec.tp_groups == ((0,), (1, 2), (3, 4))
    # Co-located cloud ranks across the DPs; edge ranks stay singletons.
    assert spec.dp_groups == ((0,), (1, 3), (2, 4))
    # Experts span every cloud rank of the instance (dp x tp, as natively).
    assert spec.ep_groups == ((0,), (1, 2, 3, 4))
    # One channel pair per DP connection, all held by the edge endpoint.
    assert spec.channel_endpoints == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 1),
        LwdChannelEndpoints(LwdConnectionId(0, 0, 1), 0, 3),
    )
    assert spec.channel_endpoints_of(0) == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 1),
        LwdChannelEndpoints(LwdConnectionId(0, 0, 1), 0, 3),
    )
    assert spec.channel_endpoints_of(3) == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 1), 0, 3),
    )
    assert spec.channel_endpoints_of(2) == ()


def test_edge_share_serves_each_cloud_from_the_shared_edge_rank() -> None:
    spec = LwdParallelGroupsSpec.from_topology(
        _topology(
            "edge_share",
            [
                _instance(0, [[0]], cloud=False, addr="10.0.0.1"),
                _instance(1, [[0]], cloud=False, addr="10.0.0.1"),
            ],
            [
                _instance(0, [[1]], cloud=True, addr="10.1.0.1"),
                _instance(1, [[2]], cloud=True, addr="10.1.0.2"),
            ],
            [(0, 0), (1, 1)],
        )
    )

    # The shared edge rank holds both one-to-one channels; each cloud keeps
    # its own leader-rank endpoint.
    assert spec.world_size == 3
    assert spec.channel_endpoints == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 1),
        LwdChannelEndpoints(LwdConnectionId(1, 1, 0), 0, 2),
    )
    assert spec.channel_endpoints_of(0) == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 1),
        LwdChannelEndpoints(LwdConnectionId(1, 1, 0), 0, 2),
    )
    assert spec.channel_endpoints_of(1) == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 1),
    )
    assert spec.channel_endpoints_of(2) == (
        LwdChannelEndpoints(LwdConnectionId(1, 1, 0), 0, 2),
    )


def test_full_mesh_cluster_connects_every_edge_to_every_cloud() -> None:
    spec = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [
                _instance(0, [[0]], cloud=False, coordination=True),
                _instance(1, [[1]], cloud=False, coordination=True),
            ],
            [
                _instance(0, [[2]], cloud=True, coordination=True),
                _instance(1, [[3]], cloud=True, coordination=True),
            ],
            [(0, 0), (0, 1), (1, 0), (1, 1)],
        )
    )

    # Every edge rank and cloud rank now holds the channels of several DP
    # connections, one pair per edge-cloud link.
    assert spec.world_size == 4
    assert spec.channel_endpoints == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 2),
        LwdChannelEndpoints(LwdConnectionId(0, 1, 0), 0, 3),
        LwdChannelEndpoints(LwdConnectionId(1, 0, 0), 1, 2),
        LwdChannelEndpoints(LwdConnectionId(1, 1, 0), 1, 3),
    )
    assert spec.channel_endpoints_of(0) == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 2),
        LwdChannelEndpoints(LwdConnectionId(0, 1, 0), 0, 3),
    )
    assert spec.channel_endpoints_of(2) == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 2),
        LwdChannelEndpoints(LwdConnectionId(1, 0, 0), 1, 2),
    )


def test_rank_outside_the_world_has_no_tp_group() -> None:
    spec = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [_instance(0, [[0]], cloud=False)],
            [_instance(0, [[1]], cloud=True)],
            [(0, 0)],
        )
    )

    with pytest.raises(ValueError, match="not in"):
        spec.tp_group_of(2)


def _with_pcp(instance: dict[str, Any], pcp_size: int) -> dict[str, Any]:
    instance["prefill_context_parallel_size"] = pcp_size
    return instance


def test_cloud_pcp_grid_splits_each_dp_into_tp_rows_and_pcp_columns() -> None:
    spec = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [_instance(0, [[0, 1]], cloud=False)],
            [_with_pcp(_instance(0, [[2, 3, 4, 5]], cloud=True), 2)],
            [(0, 0)],
        )
    )

    # Each PCP rank has the TP group of its grid row ...
    assert spec.tp_groups == ((0, 1), (2, 3), (4, 5))
    # ... and each TP position has the PCP group of its grid column; the
    # edge, which runs without PCP, keeps singletons.
    assert spec.pcp_groups == ((0,), (1,), (2, 4), (3, 5))
    assert spec.pcp_group_of(3) == (3, 5)
    assert spec.dp_groups == spec.singleton_groups
    # Experts are sharded over every rank of the instance, PCP included.
    assert spec.ep_groups == ((0, 1), (2, 3, 4, 5))
    assert spec.channel_endpoints == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 2),
    )


def test_pcp_keeps_co_located_dp_groups_by_grid_position() -> None:
    cloud = _with_pcp(_instance(0, [[1, 2, 3, 4], [5, 6, 7, 8]], cloud=True), 2)
    spec = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [_instance(0, [[0], [0]], cloud=False)],
            [cloud],
            [(0, 0)],
        )
    )

    assert spec.tp_groups == ((0,), (1, 2), (3, 4), (5, 6), (7, 8))
    assert spec.pcp_groups == ((0,), (1, 3), (2, 4), (5, 7), (6, 8))
    # DP groups still pair the same (pcp, tp) position of every DP, which is
    # what the native DP groups of a DP x PCP x TP layout hold.
    assert spec.dp_groups == ((0,), (1, 5), (2, 6), (3, 7), (4, 8))
    # The Engram groups add the PCP ranks: every rank at one TP position
    # holds the same shard of the table and maps the one host copy.
    assert spec.engram_dp_groups == ((0,), (1, 3, 5, 7), (2, 4, 6, 8))
    assert spec.channel_endpoints == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 1),
        LwdChannelEndpoints(LwdConnectionId(0, 0, 1), 0, 5),
    )


def test_pcp_ranks_of_one_tp_position_share_one_engram_table() -> None:
    """One cloud DP on a tp=2 x pcp=2 grid: the two PCP ranks of a TP position
    hold the same shard, so they map one host table instead of one each."""
    spec = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [_instance(0, [[0]], cloud=False)],
            [_with_pcp(_instance(0, [[1, 2, 3, 4]], cloud=True), 2)],
            [(0, 0)],
        )
    )

    assert spec.engram_dp_groups == ((0,), (1, 3), (2, 4))
    assert spec.engram_dp_group_of(4) == (2, 4)


def test_engram_groups_stay_per_grid_position_without_pcp() -> None:
    """At PCP=1 the groups are the ones every host had before: the DP replicas
    of one grid position, and singletons on a host with one DP."""
    two_replicas = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [_instance(0, [[0], [0]], cloud=False)],
            [_instance(0, [[1, 2, 3, 4], [5, 6, 7, 8]], cloud=True)],
            [(0, 0)],
        )
    )
    one_replica = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [_instance(0, [[0]], cloud=False)],
            [_instance(0, [[1, 2]], cloud=True)],
            [(0, 0)],
        )
    )

    assert two_replicas.engram_dp_groups == (
        (0,),
        (1, 5),
        (2, 6),
        (3, 7),
        (4, 8),
    )
    assert one_replica.engram_dp_groups == ((0,), (1,), (2,))


def test_pcp_engram_groups_do_not_cross_hosts() -> None:
    """Replicas on different hosts cannot share memory: each host keeps groups
    of its own, holding its PCP ranks only."""
    cloud = _with_pcp(_instance(0, [[1, 2, 3, 4], [5, 6, 7, 8]], cloud=True), 2)
    cloud["dp"][1]["addr"] = "10.1.0.2"

    spec = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [_instance(0, [[0], [0]], cloud=False)],
            [cloud],
            [(0, 0)],
        )
    )

    assert spec.engram_dp_groups == ((0,), (1, 3), (2, 4), (5, 7), (6, 8))


def test_every_edge_connection_lands_on_the_cloud_leader() -> None:
    """The V2 runner collects the DOWN payload on (PCP 0, TP 0) and the worker
    sends it from the endpoint, so the cloud endpoint is the leader rank of
    the DP whatever the edge id; it used to rotate by edge id."""
    spec = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [
                _instance(0, [[0]], cloud=False, coordination=True),
                _instance(1, [[1]], cloud=False, coordination=True),
            ],
            [_instance(0, [[2, 3]], cloud=True, coordination=True)],
            [(0, 0), (1, 0)],
        )
    )

    assert spec.channel_endpoints == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 2),
        LwdChannelEndpoints(LwdConnectionId(1, 0, 0), 1, 2),
    )


def test_two_edges_of_a_pcp_cloud_dp_both_land_on_its_leader() -> None:
    """A second edge moves no connection to another rank of the DP's grid: the
    runner collects the DOWN payload on (PCP 0, TP 0) only, and the UP windows
    of both connections are fanned out from that same rank."""
    spec = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [
                _instance(0, [[0]], cloud=False, coordination=True),
                _instance(1, [[1]], cloud=False, coordination=True),
            ],
            [_with_pcp(_instance(0, [[2, 3, 4, 5]], cloud=True, coordination=True), 2)],
            [(0, 0), (1, 0)],
        )
    )

    assert spec.tp_groups == ((0,), (1,), (2, 3), (4, 5))
    assert spec.pcp_groups == ((0,), (1,), (2, 4), (3, 5))
    assert spec.channel_endpoints == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 2),
        LwdChannelEndpoints(LwdConnectionId(1, 0, 0), 1, 2),
    )
    # The leader holds the cloud end of both channels; the other ranks of the
    # DP hold none.
    assert spec.channel_endpoints_of(2) == spec.channel_endpoints
    assert spec.channel_endpoints_of(3) == ()
    assert spec.channel_endpoints_of(4) == ()


def test_full_mesh_with_pcp_on_every_cloud_keeps_one_grid_per_cloud_dp() -> None:
    """Every cloud instance brings the [pcp, tp] grid of each of its DPs to the
    shared world, and every connection ends on the leader of its own cloud DP."""
    spec = LwdParallelGroupsSpec.from_topology(
        _topology(
            "lwd_cluster",
            [
                _instance(0, [[0]], cloud=False, coordination=True),
                _instance(1, [[1]], cloud=False, coordination=True),
            ],
            [
                _with_pcp(
                    _instance(0, [[2, 3, 4, 5]], cloud=True, coordination=True), 2
                ),
                _with_pcp(
                    _instance(1, [[6, 7, 8, 9]], cloud=True, coordination=True), 2
                ),
            ],
            [(0, 0), (0, 1), (1, 0), (1, 1)],
        )
    )

    assert spec.tp_groups == ((0,), (1,), (2, 3), (4, 5), (6, 7), (8, 9))
    assert spec.pcp_groups == ((0,), (1,), (2, 4), (3, 5), (6, 8), (7, 9))
    # Experts stay sharded within one cloud instance.
    assert spec.ep_groups == ((0,), (1,), (2, 3, 4, 5), (6, 7, 8, 9))
    assert spec.channel_endpoints == (
        LwdChannelEndpoints(LwdConnectionId(0, 0, 0), 0, 2),
        LwdChannelEndpoints(LwdConnectionId(0, 1, 0), 0, 6),
        LwdChannelEndpoints(LwdConnectionId(1, 0, 0), 1, 2),
        LwdChannelEndpoints(LwdConnectionId(1, 1, 0), 1, 6),
    )


def _pcp_device_config(
    role: str,
    *,
    topology_pcp: int,
    launch_pcp: int | None = None,
    launch_tp: int | None = None,
) -> Any:
    """Device layout of one edge (rank 0) and one cloud DP on a tp=2 x pcp
    grid; the launch sizes default to what the edge (PCP=1) and the cloud
    are started with."""
    cloud = _instance(0, [list(range(1, 1 + 2 * topology_pcp))], cloud=True)
    if topology_pcp != 1:
        _with_pcp(cloud, topology_pcp)
    topology = _topology(
        "lwd_cluster", [_instance(0, [[0]], cloud=False)], [cloud], [(0, 0)]
    )
    return SimpleNamespace(
        lwd_config=LwdConfig.from_topology("device_topology.yaml", role, 0, topology),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=(
                topology_pcp if launch_pcp is None else launch_pcp
            ),
            decode_context_parallel_size=1,
            enable_elastic_ep=False,
            data_parallel_size=1,
            tensor_parallel_size=launch_tp
            if launch_tp is not None
            else (1 if role == "edge" else 2),
        ),
        engram_config=None,
        model_config=None,
    )


def test_pcp_launch_matches_the_topology_on_both_sides() -> None:
    lwd_check_parallel_config(_pcp_device_config("cloud", topology_pcp=2))
    lwd_check_parallel_config(_pcp_device_config("edge", topology_pcp=2, launch_pcp=1))


def test_derived_draft_config_with_pcp_one_passes_the_config_check() -> None:
    """The Ascend replicated draft is built from a PCP=1 copy of the cloud
    config, which runs through `VllmConfig.__post_init__` again; only the
    launched PCP size is compared to the topology, at worker init."""
    lwd_check_parallel_config(_pcp_device_config("cloud", topology_pcp=2, launch_pcp=1))


def test_tensor_parallel_size_counts_tp_ranks_per_pcp_rank() -> None:
    """Four ranks per DP with PCP=2 are two TP ranks per PCP rank, not four."""
    with pytest.raises(ValueError, match="tensor parallel size 4 != 2 TP ranks"):
        lwd_check_parallel_config(
            _pcp_device_config("cloud", topology_pcp=2, launch_tp=4)
        )


def test_config_check_compares_a_cloud_launch_with_its_own_pcp_size() -> None:
    """Two clouds may declare different PCP sizes; a launch is checked against
    the grid of the cloud instance it starts, not against another one's."""
    topology = _topology(
        "lwd_cluster",
        [_instance(0, [[0]], cloud=False, coordination=True)],
        [
            _with_pcp(_instance(0, [[1, 2, 3, 4]], cloud=True, coordination=True), 4),
            _instance(1, [[5, 6]], cloud=True, coordination=True),
        ],
        [(0, 0), (0, 1)],
    )

    def launch(instance: int, pcp: int, tp: int) -> Any:
        return SimpleNamespace(
            lwd_config=LwdConfig.from_topology(
                "device_topology.yaml", "cloud", instance, topology
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                prefill_context_parallel_size=pcp,
                decode_context_parallel_size=1,
                enable_elastic_ep=False,
                data_parallel_size=1,
                tensor_parallel_size=tp,
            ),
            engram_config=None,
            model_config=None,
        )

    lwd_check_parallel_config(launch(0, pcp=4, tp=1))
    lwd_check_parallel_config(launch(1, pcp=1, tp=2))
    with pytest.raises(ValueError, match="tensor parallel size 1 != 2 TP ranks per DP"):
        lwd_check_parallel_config(launch(1, pcp=1, tp=1))


def test_pcp_cloud_with_engram_layers_needs_the_shared_table() -> None:
    """The check runs before Ascend resolves its default, which leaves sharing
    off at one DP: with the PCP ranks of a TP position in one Engram group the
    cloud is rejected until the flag is passed. Without PCP the group is a
    singleton and nothing is required."""
    model_config = SimpleNamespace(
        architecture="DeepseekV41ForCausalLM",
        hf_text_config=SimpleNamespace(engram_layer_ids=[1]),
    )
    config = _pcp_device_config("cloud", topology_pcp=2)
    config.model_config = model_config
    with pytest.raises(
        ValueError, match="2 ranks of cloud instance 0 share a host at one"
    ):
        lwd_check_parallel_config(config)

    config.engram_config = SimpleNamespace(
        dp_shared_memory=True, embedding_across_dp=False
    )
    lwd_check_parallel_config(config)

    without_pcp = _pcp_device_config("cloud", topology_pcp=1)
    without_pcp.model_config = model_config
    lwd_check_parallel_config(without_pcp)


@pytest.mark.parametrize(
    "side,enable,error",
    [
        (
            "edge",
            {"prefill_context_parallel_size": 2},
            "prefill context parallelism on the edge instance",
        ),
        ("cloud", {"decode_context_parallel_size": 2}, "decode context parallelism"),
    ],
)
def test_config_check_rejects_unsupported_context_parallelism(
    side: str, enable: dict[str, int], error: str
) -> None:
    """PCP belongs to the cloud; the edge and DCP stay rejected."""
    config = _pcp_device_config(side, topology_pcp=1 if side == "edge" else 2)
    for name, value in enable.items():
        setattr(config.parallel_config, name, value)

    with pytest.raises(NotImplementedError, match=error):
        lwd_check_parallel_config(config)


def _host_config(
    role: str,
    tensor_parallel_size: int,
    *,
    dp_count: int = 1,
    dp_size: int = 1,
) -> Any:
    """Host layout of one edge and one cloud, no ranks, the cloud listens."""
    topology = LwdTopology.from_dict(
        {
            "deployment": {
                "scene": "lwd_cluster",
                "edges_num": 1,
                "clouds_num": 1,
                "data_plane_comm": "host",
            },
            "feature_ctrl": {},
            "edges": [
                {
                    "id": 0,
                    "dp": [
                        {"dp_idx": index, "addr": "10.0.0.1"}
                        for index in range(dp_count)
                    ],
                }
            ],
            "clouds": [
                {
                    "id": 0,
                    "dp": [
                        {
                            "dp_idx": index,
                            "addr": "10.1.0.1",
                            "ctrl_port": 5550 + index,
                            "data_port": 7000 + index,
                        }
                        for index in range(dp_count)
                    ],
                }
            ],
            "instance_links": [{"edge": 0, "cloud": 0}],
        }
    )
    return SimpleNamespace(
        lwd_config=LwdConfig.from_topology("host_topology.yaml", role, 0, topology),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_elastic_ep=False,
            data_parallel_size=dp_size,
            tensor_parallel_size=tensor_parallel_size,
        ),
        engram_config=None,
        model_config=None,
    )


def _device_config(role: str, *, dp_count: int, dp_size: int) -> Any:
    """Device layout of one edge and one cloud: shared world, per-DP ranks."""
    topology = _topology(
        "lwd_cluster",
        [_instance(0, [[0]] * dp_count, cloud=False)],
        [_instance(0, [[index + 1] for index in range(dp_count)], cloud=True)],
        [(0, 0)],
    )
    return SimpleNamespace(
        lwd_config=LwdConfig.from_topology("device_topology.yaml", role, 0, topology),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_elastic_ep=False,
            data_parallel_size=dp_size,
            tensor_parallel_size=1,
        ),
        engram_config=None,
        model_config=None,
    )


def test_multi_dp_config_check_leaves_the_dp_layout_to_the_engine() -> None:
    """The config object must not enforce the DP layout.

    vLLM rebuilds derived configs after an independent non-MoE DP engine reset
    `data_parallel_size` to 1 (e.g. the MTP draft config), so a check on this
    object would reject a valid 2-DP launch. The role rule is enforced where
    the launch value still exists: the engine dispatch and the control plane.
    """
    lwd_check_parallel_config(_host_config("edge", 1, dp_count=2, dp_size=1))
    lwd_check_parallel_config(_host_config("cloud", 1, dp_count=2, dp_size=1))
    lwd_check_parallel_config(_device_config("edge", dp_count=2, dp_size=1))
    lwd_check_parallel_config(_device_config("cloud", dp_count=2, dp_size=1))


@pytest.mark.parametrize("host_comm", [True, False])
def test_control_plane_dp_rule_follows_the_role(host_comm: bool) -> None:
    """One rule for both data planes: edge=1, cloud=len(dp).

    The control plane receives the launch DP size, so it is the place that
    rejects an edge or cloud started with the wrong DP size regardless of the
    transport.
    """
    if host_comm:
        edge = _host_config("edge", 1, dp_count=2, dp_size=1).lwd_config
        cloud = _host_config("cloud", 1, dp_count=2, dp_size=1).lwd_config
    else:
        edge = _device_config("edge", dp_count=2, dp_size=1).lwd_config
        cloud = _device_config("cloud", dp_count=2, dp_size=1).lwd_config

    _lwd_validate_dp(edge, dp_rank=0, dp_size=1)
    _lwd_validate_dp(cloud, dp_rank=1, dp_size=2)
    with pytest.raises(ValueError, match="data parallel size 1"):
        _lwd_validate_dp(edge, dp_rank=0, dp_size=2)
    with pytest.raises(ValueError, match="data parallel size 1"):
        _lwd_validate_dp(cloud, dp_rank=0, dp_size=1)
