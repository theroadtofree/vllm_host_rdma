# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Increment-contract unit tests of the runtime topology update.

Every accepted update moves one direction in its scene's shape — a pure
addition (edge_share grows by instance pairs, lwd_cluster by edges or clouds)
or a pure removal (the kill-first scale-in decrement); everything else is
rejected with a reason that names the broken rule and the exact field. The
engine never sees a partial update: the caller parses with the standard
validation first, so count consistency, port uniqueness and id contiguity
failures surface at parse time, not here.
"""

from copy import deepcopy
from typing import Any

import pytest
from lwd_config_under_test import (
    LwdConnectionId,
    LwdTopology,
    LwdTopologyDecrement,
    LwdTopologyIncrement,
    LwdTopologyUpdateRejected,
    diff_topology,
)


def _payload(instances: int) -> dict[str, Any]:
    """An N-pair edge_share host-comm topology; instance i carries its own
    cloud ports so modifications are easy to spot in rejection reasons."""
    return {
        "deployment": {
            "mode": 0,
            "scene": "edge_share",
            "edges_num": instances,
            "clouds_num": instances,
            "data_plane_comm": "host",
        },
        "feature_ctrl": {
            "enable_early_recv": False,
            "scramble": {"enable": False, "device_id": None, "custom_factor": None},
        },
        "edges": [
            {"id": i, "dp": [{"dp_idx": 0, "addr": "135.150.2.2"}]}
            for i in range(instances)
        ],
        "clouds": [
            {
                "id": i,
                "dp": [
                    {
                        "dp_idx": 0,
                        "addr": "16.32.2.2",
                        "ctrl_port": 5550 + i,
                        "data_port": 5560 + i,
                    }
                ],
            }
            for i in range(instances)
        ],
        "instance_links": [{"edge": i, "cloud": i} for i in range(instances)],
    }


def _rejected(old: dict, new: dict) -> str:
    verdict = diff_topology(LwdTopology.from_dict(old), LwdTopology.from_dict(new))
    assert isinstance(verdict, LwdTopologyUpdateRejected)
    return verdict.reason


def _decrement(old: dict, new: dict) -> LwdTopologyDecrement:
    verdict = diff_topology(LwdTopology.from_dict(old), LwdTopology.from_dict(new))
    assert isinstance(verdict, LwdTopologyDecrement)
    return verdict


def _cluster_payload(edges: int, clouds: int) -> dict[str, Any]:
    """An E×C lwd_cluster host-comm topology. Multi-instance shapes require
    an enabled coordination block on every instance, so it is on ALL of
    them — a shrink to 1E1C then keeps the survivor byte-identical, which
    is exactly what the decrement contract demands."""
    return {
        "deployment": {
            "mode": 0,
            "scene": "lwd_cluster",
            "edges_num": edges,
            "clouds_num": clouds,
            "data_plane_comm": "host",
        },
        "feature_ctrl": {
            "enable_early_recv": False,
            "scramble": {"enable": False, "device_id": None, "custom_factor": None},
        },
        "edges": [
            {
                "id": e,
                "dp": [{"dp_idx": 0, "addr": "135.150.2.2"}],
                "coordination": {
                    "enabled": True,
                    "tenant_key_file": "/run/secrets/edge-cloud-tenant-key",
                    "connect_timeout": 5.0,
                },
            }
            for e in range(edges)
        ],
        "clouds": [
            {
                "id": c,
                "dp": [
                    {
                        "dp_idx": 0,
                        "addr": "16.32.10.10",
                        "ctrl_port": 5550 + c,
                        "data_port": 5560 + c,
                        "coord_port": 8100 + c,
                    }
                ],
                "coordination": {"enabled": True, "listen_host": "0.0.0.0"},
            }
            for c in range(clouds)
        ],
        "instance_links": [
            {"edge": e, "cloud": c} for e in range(edges) for c in range(clouds)
        ],
    }


def test_an_unchanged_file_is_a_no_op() -> None:
    verdict = diff_topology(
        LwdTopology.from_dict(_payload(2)), LwdTopology.from_dict(_payload(2))
    )
    assert not isinstance(verdict, LwdTopologyUpdateRejected)
    assert verdict.new_edge_ids == ()
    assert verdict.new_cloud_ids == ()
    assert verdict.new_connections == ()


def test_adding_one_pair_yields_the_new_connections() -> None:
    new = LwdTopology.from_dict(_payload(2))
    verdict = diff_topology(LwdTopology.from_dict(_payload(1)), new)
    assert verdict is not None
    assert not isinstance(verdict, LwdTopologyUpdateRejected)
    assert verdict.new_edge_ids == (1,)
    assert verdict.new_cloud_ids == (1,)
    (connection,) = verdict.new_connections
    assert connection.connection_id == LwdConnectionId(1, 1, 0)
    assert connection == new.connections("edge", 1)[0]


def test_adding_two_pairs_at_once_is_accepted() -> None:
    verdict = diff_topology(
        LwdTopology.from_dict(_payload(1)), LwdTopology.from_dict(_payload(3))
    )
    assert not isinstance(verdict, LwdTopologyUpdateRejected)
    assert verdict.new_edge_ids == (1, 2)
    assert len(verdict.new_connections) == 2


def test_scene_change_is_rejected() -> None:
    new = _payload(1)
    new["deployment"]["scene"] = "lwd_cluster"
    assert "scene changed" in _rejected(_payload(1), new)


def test_frozen_deployment_field_is_rejected() -> None:
    new = _payload(2)
    new["deployment"]["api_bind_base_port"] = 62000
    assert "deployment.api_bind_base_port" in _rejected(_payload(1), new)


def test_frozen_feature_ctrl_is_rejected() -> None:
    new = _payload(2)
    new["feature_ctrl"]["enable_early_recv"] = True
    assert "feature_ctrl.enable_early_recv" in _rejected(_payload(1), new)


def test_qos_change_is_exempt_by_deployment_guarantee() -> None:
    """2026-11-18 review decision: qos is guaranteed unmodified by the
    deployment discipline, so the contract does not compare it. The test
    locks that exemption; adding the comparison later must flip it."""
    old = _payload(1)
    old["qos"] = {"data_plane": {"traffic_class": 138, "sl": 3}}
    new = _payload(2)
    new["qos"] = {"data_plane": {"traffic_class": 100, "sl": 1}}
    verdict = diff_topology(LwdTopology.from_dict(old), LwdTopology.from_dict(new))
    assert not isinstance(verdict, LwdTopologyUpdateRejected)
    assert verdict.new_edge_ids == (1,)


def test_existing_instance_change_is_rejected() -> None:
    new = _payload(2)
    new["clouds"][0]["dp"][0]["ctrl_port"] = 5599
    assert "cloud 0.dp[0].ctrl_port" in _rejected(_payload(1), new)


def test_existing_coordination_change_is_rejected() -> None:
    old = _payload(1)
    old["edges"][0]["coordination"] = {"connect_timeout": 5.0}
    new = _payload(2)
    new["edges"][0]["coordination"] = {"connect_timeout": 6.0}
    assert "edge 0.coordination.connect_timeout" in _rejected(old, new)


def test_adding_a_cloud_needs_no_existing_edge_edit() -> None:
    """No R2 exemption on this schema: a new cloud's coordination URL
    lives in the cloud's own DP block (``coord_url``/``coord_port``), so
    growing the plan never touches an existing edge — the strict
    byte-identical R2 is naturally satisfiable. (The old-branch
    ``control_url_map`` exemption targeted a field this schema retired;
    ``LwdCoordination.reject_legacy_fields`` rejects it at parse time.)"""
    verdict = diff_topology(
        LwdTopology.from_dict(_payload(1)), LwdTopology.from_dict(_payload(2))
    )
    assert isinstance(verdict, LwdTopologyIncrement)
    assert verdict.new_cloud_ids == (1,)


def test_removing_a_pair_yields_the_decrement() -> None:
    """The old all-addition contract rejected shrink outright; the
    kill-first contract accepts the removal as its own verdict — whether a
    running engine may APPLY it is the role hook's question, not the
    diff's."""
    old = LwdTopology.from_dict(_payload(2))
    verdict = diff_topology(old, LwdTopology.from_dict(_payload(1)))
    assert isinstance(verdict, LwdTopologyDecrement)
    assert verdict.removed_edge_ids == (1,)
    assert verdict.removed_cloud_ids == (1,)
    (connection,) = verdict.removed_connections
    assert connection.connection_id == LwdConnectionId(1, 1, 0)
    assert connection == old.connections("edge", 1)[0]


def test_cluster_shrink_cloud_yields_the_removed_clouds_connections() -> None:
    """2E2C -> 2E1C: every edge loses its route to cloud 1, so the decrement
    carries both of the removed cloud's connections (sorted by link)."""
    verdict = _decrement(_cluster_payload(2, 2), _cluster_payload(2, 1))
    assert verdict.removed_edge_ids == ()
    assert verdict.removed_cloud_ids == (1,)
    assert [c.connection_id for c in verdict.removed_connections] == [
        LwdConnectionId(0, 1, 0),
        LwdConnectionId(1, 1, 0),
    ]


def test_cluster_shrink_edge_yields_the_removed_edges_connections() -> None:
    """2E2C -> 1E2C: the removed edge's routes to every cloud retire."""
    verdict = _decrement(_cluster_payload(2, 2), _cluster_payload(1, 2))
    assert verdict.removed_edge_ids == (1,)
    assert verdict.removed_cloud_ids == ()
    assert [c.connection_id for c in verdict.removed_connections] == [
        LwdConnectionId(1, 0, 0),
        LwdConnectionId(1, 1, 0),
    ]


def test_cluster_shrink_both_roles_in_one_change() -> None:
    """2E2C -> 1E1C: dropping both trailing ids at once is a single
    decrement — the survivors' link (0, 0) is the only one that stays."""
    verdict = _decrement(_cluster_payload(2, 2), _cluster_payload(1, 1))
    assert verdict.removed_edge_ids == (1,)
    assert verdict.removed_cloud_ids == (1,)
    assert [c.connection_id for c in verdict.removed_connections] == [
        LwdConnectionId(0, 1, 0),
        LwdConnectionId(1, 0, 0),
        LwdConnectionId(1, 1, 0),
    ]


def test_a_mixed_change_is_rejected() -> None:
    """R5: additions and removals in one file change are refused — the
    build and the retirement halves are separate machinery."""
    assert (
        "mixed addition and removal"
        in _rejected(_cluster_payload(2, 2), _cluster_payload(1, 3))
    )


def test_a_shrink_may_not_edit_a_survivor() -> None:
    """The removal must not smuggle edits: a surviving instance moves
    byte-identical or the change is refused with the field."""
    new = _cluster_payload(2, 1)
    new["edges"][0]["dp"][0]["addr"] = "135.150.9.9"
    assert (
        "existing instance modified" in _rejected(_cluster_payload(2, 2), new)
    )


def test_link_swap_is_rejected() -> None:
    new = _payload(2)
    new["instance_links"] = [{"edge": 0, "cloud": 1}, {"edge": 1, "cloud": 0}]
    assert "link removed: edge 0 - cloud 0" in _rejected(_payload(2), new)


def test_id_gap_fails_at_parse_not_in_the_diff() -> None:
    """Count consistency and id contiguity are standard validation: the
    engine never reaches the diff with such a file."""
    raw = _payload(1)
    raw["deployment"]["edges_num"] = 2
    raw["deployment"]["clouds_num"] = 2
    raw["edges"].append({"id": 3, "dp": [{"dp_idx": 0, "addr": "135.150.2.2"}]})
    raw["clouds"].append(
        {
            "id": 3,
            "dp": [
                {
                    "dp_idx": 0,
                    "addr": "16.32.2.2",
                    "ctrl_port": 5553,
                    "data_port": 5563,
                }
            ],
        }
    )
    raw["instance_links"].append({"edge": 3, "cloud": 3})
    with pytest.raises(ValueError, match="unique and contiguous"):
        LwdTopology.from_dict(raw)


def test_a_deepcopied_update_is_still_a_no_op() -> None:
    """The digest fast path compares semantics, not object identity."""
    old = LwdTopology.from_dict(_payload(1))
    new = LwdTopology.from_dict(deepcopy(_payload(1)))
    verdict = diff_topology(old, new)
    assert not isinstance(verdict, LwdTopologyUpdateRejected)
    assert verdict.new_connections == ()


def test_frontend_digest_is_stable_across_additions() -> None:
    """Item 11: the compared digest covers everything except the
    instance inventory — an elastic addition must NOT flip it (a
    frontend launched with the grown yaml still attaches to the primary
    that started with the smaller one), while the full digest moves."""
    one = LwdTopology.from_dict(_payload(1))
    two = LwdTopology.from_dict(_payload(2))
    three = LwdTopology.from_dict(_payload(3))
    assert one.frontend_digest == two.frontend_digest == three.frontend_digest
    assert len({one.digest, two.digest, three.digest}) == 3


def test_frontend_digest_tracks_the_frozen_blocks() -> None:
    """A change outside the instance inventory still flips the compared
    digest: the attach refuses a genuinely different deployment."""
    base = LwdTopology.from_dict(_payload(2))
    moved_port = _payload(2)
    moved_port["deployment"]["api_bind_base_port"] = 62000
    assert LwdTopology.from_dict(moved_port).frontend_digest != base.frontend_digest
    qos_moved = _payload(2)
    qos_moved["qos"] = {"data_plane": {"traffic_class": 100, "sl": 1}}
    assert LwdTopology.from_dict(qos_moved).frontend_digest != base.frontend_digest


# --------------------------------------------------------------------- #
# lwd_cluster, shared-cloud shape: additions may be edges or clouds      #
# --------------------------------------------------------------------- #


def _shared_cloud_payload(edges: int) -> dict[str, Any]:
    """An N-edge, one-cloud lwd_cluster host topology (coordination is
    required on every instance once more than one instance exists)."""
    return {
        "deployment": {
            "mode": 0,
            "scene": "lwd_cluster",
            "edges_num": edges,
            "clouds_num": 1,
            "data_plane_comm": "host",
        },
        "feature_ctrl": {
            "enable_early_recv": False,
            "scramble": {"enable": False, "device_id": None, "custom_factor": None},
        },
        "edges": [
            {
                "id": i,
                "coordination": {
                    "enabled": True,
                    "consumer_id": f"enterprise-a-edge{i}",
                },
                "dp": [{"dp_idx": 0, "addr": "135.150.2.2"}],
            }
            for i in range(edges)
        ],
        "clouds": [
            {
                "id": 0,
                "coordination": {"enabled": True},
                "dp": [
                    {
                        "dp_idx": 0,
                        "addr": "16.32.2.2",
                        "ctrl_port": 5550,
                        "data_port": 5560,
                        "coord_port": 9133,
                        "coord_url": "http://16.32.2.2:9133",
                    }
                ],
            }
        ],
        # Full mesh: every edge links to the single cloud.
        "instance_links": [{"edge": i, "cloud": 0} for i in range(edges)],
    }


def test_shared_cloud_adds_edges_to_the_existing_cloud() -> None:
    """The shared-cloud shape: a new edge only, linked to the SAME existing
    cloud — exactly the crossing edge_share forbids. The increment's
    connections are the new edge's zipped DP pairs against cloud 0."""
    new = LwdTopology.from_dict(_shared_cloud_payload(2))
    verdict = diff_topology(LwdTopology.from_dict(_shared_cloud_payload(1)), new)
    assert not isinstance(verdict, LwdTopologyUpdateRejected)
    assert verdict.new_edge_ids == (1,)
    assert verdict.new_cloud_ids == ()
    (connection,) = verdict.new_connections
    assert connection == new.connections("edge", 1)[0]
    assert connection.connection_id.cloud_id == 0


def test_shared_cloud_rejects_a_scene_flip() -> None:
    assert "scene changed" in _rejected(_shared_cloud_payload(1), _payload(1))
