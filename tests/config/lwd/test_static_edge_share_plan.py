# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static edge_share plan activation and plan-update rules."""

from copy import deepcopy
from typing import Any

import pytest
from lwd_config_under_test import (
    LwdConfig,
    LwdTopology,
    LwdTopologyUpdateRejected,
    diff_static_edge_share_plan,
)


def _payload(pairs: list[tuple[int, int]]) -> dict[str, Any]:
    return {
        "deployment": {
            "scene": "edge_share",
            "edges_num": len(pairs),
            "clouds_num": len(pairs),
            "data_plane_comm": "host",
            "data_plane_host": {"deployment": "in_process"},
        },
        "feature_ctrl": {
            "scramble": {"enable": False, "custom_factor": None},
        },
        "edges": [
            {
                "id": edge,
                **({"api": {"rpc_port": "10.0.0.1:8100"}} if edge == 0 else {}),
                "dp": [{"dp_idx": 0, "addr": "10.0.0.1"}],
            }
            for edge, _ in pairs
        ],
        "clouds": [
            {
                "id": cloud,
                "coordination": {"enabled": True, "listen_host": "0.0.0.0"},
                "dp": [
                    {
                        "dp_idx": 0,
                        "addr": f"10.1.0.{cloud + 1}",
                        "ctrl_port": 5550,
                        "data_port": 7500 + cloud,
                        "coord_port": 8100 + cloud,
                    }
                ],
            }
            for _, cloud in pairs
        ],
        "instance_links": [{"edge": edge, "cloud": cloud} for edge, cloud in pairs],
    }


def _update(old: dict[str, Any], new: dict[str, Any]) -> Any:
    return diff_static_edge_share_plan(
        LwdTopology.from_dict(old), LwdTopology.from_dict(new)
    )


def _rejected(old: dict[str, Any], new: dict[str, Any]) -> str:
    verdict = _update(old, new)
    assert isinstance(verdict, LwdTopologyUpdateRejected)
    return verdict.reason


def test_static_host_in_process_requires_coord_port_on_every_cloud_dp() -> None:
    raw = _payload([(0, 0)])
    raw["clouds"][0]["dp"].append(
        {
            "dp_idx": 1,
            "addr": "10.1.0.9",
            "ctrl_port": 5560,
            "data_port": 7510,
        }
    )
    # The edge DP must have matching count, but no edge ctrl_port or coord_port.
    raw["edges"][0]["dp"].append({"dp_idx": 1, "addr": "10.0.0.2"})
    raw["clouds"][0]["dp"][0].pop("coord_port")
    with pytest.raises(ValueError, match=r"requires coord_port on cloud 0 dp 0"):
        LwdTopology.from_dict(raw)


def test_static_plan_requires_enabled_coordination_on_every_cloud() -> None:
    raw = _payload([(0, 0), (1, 1)])
    raw["clouds"][1]["coordination"]["enabled"] = False
    with pytest.raises(ValueError, match=r"requires enabled coordination on cloud 1"):
        LwdTopology.from_dict(raw)


def test_scope_excludes_sidecar_host_and_device_comm() -> None:
    sidecar = _payload([(0, 0)])
    sidecar["deployment"]["data_plane_host"]["deployment"] = "sidecar"
    sidecar["clouds"][0].pop("coordination")
    sidecar["clouds"][0]["dp"][0].pop("coord_port")
    topology = LwdTopology.from_dict(sidecar)
    assert not topology.is_static_edge_share_plan

    device = _payload([(0, 0)])
    device["deployment"]["data_plane_comm"] = "device"
    device["deployment"].pop("data_plane_host")
    device["clouds"][0].pop("coordination")
    device["clouds"][0]["dp"][0].pop("coord_port")
    device["clouds"][0]["dp"][0]["ranks"] = [1]
    device["deployment"]["hccl_world_size"] = 2
    device["edges"][0]["dp"][0]["ranks"] = [0]
    assert not LwdTopology.from_dict(device).is_static_edge_share_plan


def test_plan_mode_accepts_sparse_ids() -> None:
    topology = LwdTopology.from_dict(_payload([(0, 0), (3, 5)]))
    assert topology.is_static_edge_share_plan
    assert topology.allows_sparse_instance_ids


def test_plan_edge_ids_stay_within_the_frontend_band() -> None:
    with pytest.raises(ValueError, match="edge ids must be below"):
        LwdTopology.from_dict(_payload([(0, 0), (8, 8)]))


def test_plan_update_can_add_an_arbitrary_free_pair() -> None:
    verdict = _update(_payload([(0, 0)]), _payload([(0, 0), (5, 5)]))
    assert not isinstance(verdict, LwdTopologyUpdateRejected)
    assert [(link.edge, link.cloud) for link in verdict.added_links] == [(5, 5)]
    assert verdict.removed_links == ()
    assert verdict.new_topology.deployment.edges_num == 2


def test_plan_update_can_remove_a_middle_pair_but_not_edge_zero() -> None:
    verdict = _update(_payload([(0, 0), (1, 1)]), _payload([(0, 0)]))
    assert not isinstance(verdict, LwdTopologyUpdateRejected)
    assert [(link.edge, link.cloud) for link in verdict.removed_links] == [(1, 1)]
    assert verdict.added_links == ()

    raw = _payload([(1, 1), (2, 2)])
    with pytest.raises(ValueError, match="requires the primary edge 0"):
        LwdTopology.from_dict(raw)


def test_same_revision_may_delete_and_add_different_pairs() -> None:
    verdict = _update(_payload([(0, 0), (1, 1)]), _payload([(0, 0), (2, 2)]))
    assert not isinstance(verdict, LwdTopologyUpdateRejected)
    assert [(link.edge, link.cloud) for link in verdict.added_links] == [(2, 2)]
    assert [(link.edge, link.cloud) for link in verdict.removed_links] == [(1, 1)]


def test_reusing_an_id_requires_an_accepted_delete_revision() -> None:
    version_zero = _payload([(0, 0), (1, 1)])
    version_one = _payload([(0, 0)])
    version_two = _payload([(0, 0), (1, 1)])
    version_two["clouds"][1]["dp"][0]["addr"] = "10.1.0.99"

    assert not isinstance(_update(version_zero, version_one), LwdTopologyUpdateRejected)
    verdict = _update(version_one, version_two)
    assert not isinstance(verdict, LwdTopologyUpdateRejected)
    assert [(link.edge, link.cloud) for link in verdict.added_links] == [(1, 1)]


def test_reusing_an_id_in_the_removal_revision_is_a_modification() -> None:
    version_zero = _payload([(0, 0), (1, 1)])
    replacement = _payload([(0, 0), (1, 1)])
    replacement["clouds"][1]["dp"][0]["addr"] = "10.1.0.99"
    reason = _rejected(version_zero, replacement)
    assert "existing instance modified" in reason
    assert "cloud 1" in reason


def test_plan_update_rejects_a_new_crossing_link() -> None:
    old = _payload([(0, 0), (1, 1)])
    new = _payload([(0, 1), (2, 0)])
    reason = _rejected(old, new)
    assert "existing link removed" in reason


def test_plan_update_rejects_global_and_existing_instance_changes() -> None:
    old = _payload([(0, 0), (1, 1)])
    changed_qos = deepcopy(old)
    changed_qos["qos"] = {"data_plane": {"traffic_class": 100}}
    assert "qos" in _rejected(old, changed_qos)

    changed_gateway = deepcopy(old)
    changed_gateway["gateway"] = {"connect_timeout": 20.0}
    assert "gateway.connect_timeout" in _rejected(old, changed_gateway)

    changed_cloud = deepcopy(old)
    changed_cloud["clouds"][1]["dp"][0]["addr"] = "10.1.0.99"
    assert "existing instance modified" in _rejected(old, changed_cloud)


def test_plan_update_requires_both_sides_to_be_plan_mode() -> None:
    old = _payload([(0, 0)])
    new = deepcopy(old)
    new["deployment"]["data_plane_host"]["deployment"] = "sidecar"
    verdict = _update(old, new)
    assert isinstance(verdict, LwdTopologyUpdateRejected)
    assert "plan membership requires" in verdict.reason


def test_same_plan_is_a_no_op() -> None:
    old = _payload([(0, 0)])
    verdict = _update(old, deepcopy(old))
    assert not isinstance(verdict, LwdTopologyUpdateRejected)
    assert verdict.added_links == ()
    assert verdict.removed_links == ()


def test_plan_engine_starts_without_planned_connections() -> None:
    topology = LwdTopology.from_dict(_payload([(0, 0), (2, 2)]))
    edge = LwdConfig.from_topology("plan.yaml", "edge", 0, topology)
    cloud = LwdConfig.from_topology("plan.yaml", "cloud", 0, topology)

    assert len(edge.connections) == 2
    assert edge.initial_connections == ()
    assert cloud.initial_connections == cloud.connections
