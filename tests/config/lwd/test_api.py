# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frontend attach endpoints are declared in the topology yaml.

There is no CLI form: ``--api-server-rpc-port`` / ``--api-server-attach``
are gone. ``edges[].api.rpc_port`` names the engine primary, ``api.attach``
sends that instance's frontend to the primary. A shared edge engine exists
only in ``edge_share``; other scenes reject the block and run one independent
engine per instance.
"""

from pathlib import Path

import pytest
import yaml
from lwd_config_under_test import (
    LwdAPIConfig,
    LwdConfig,
    LwdTopology,
    resolve_lwd_config,
)
from sample_topologies import (
    edge_share_attach_payload,
    host_cluster_payload,
    shared_payload,
    topology_payload,
)

_ADDR = "10.0.0.1"
_ENDPOINT = f"{_ADDR}:8100"


def _write(tmp_path: Path, api: dict[int, dict[str, str]] | None) -> Path:
    path = tmp_path / "topology.yaml"
    path.write_text(yaml.safe_dump(edge_share_attach_payload(api)), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "value",
    [
        "25100",
        "10.0.0.1:0",
        "10.0.0.1:65536",
        "hostname:8100",
        "0.0.0.0:8100",
        "224.0.0.1:8100",
        "::1:8100",
        "",
        25100,
    ],
)
def test_api_rejects_invalid_or_ambiguous_addresses(value: str | int) -> None:
    with pytest.raises(ValueError):
        LwdTopology.from_dict(edge_share_attach_payload({0: {"rpc_port": value}}))


def test_api_needs_exactly_one_endpoint() -> None:
    for block in ({}, {"rpc_port": _ENDPOINT, "attach": _ENDPOINT}):
        with pytest.raises(ValueError, match="exactly one"):
            LwdTopology.from_dict(edge_share_attach_payload({0: block}))


def test_api_is_edge_only() -> None:
    payload = edge_share_attach_payload({0: {"rpc_port": _ENDPOINT}})
    payload["clouds"][0]["api"] = {"rpc_port": "10.1.0.1:8100"}
    with pytest.raises(ValueError, match="edge instances only"):
        LwdTopology.from_dict(payload)


def test_rpc_port_must_use_its_own_address() -> None:
    payload = edge_share_attach_payload({0: {"rpc_port": "10.9.9.9:8100"}})
    with pytest.raises(ValueError, match="own address"):
        LwdTopology.from_dict(payload)


def test_rpc_port_owner_is_unique() -> None:
    with pytest.raises(ValueError, match="both edge"):
        LwdTopology.from_dict(
            edge_share_attach_payload(
                {0: {"rpc_port": _ENDPOINT}, 2: {"rpc_port": _ENDPOINT}}
            )
        )


def test_attach_must_resolve_to_a_declared_rpc_port() -> None:
    with pytest.raises(ValueError, match="no edge declares"):
        LwdTopology.from_dict(edge_share_attach_payload({1: {"attach": _ENDPOINT}}))


def test_primary_cannot_declare_attach() -> None:
    """Edge 0 is the shared engine primary; it must declare rpc_port."""
    with pytest.raises(ValueError, match="edge 0 cannot declare api.attach"):
        LwdTopology.from_dict(edge_share_attach_payload({0: {"attach": _ENDPOINT}}))


def test_attach_endpoint_shape_is_checked() -> None:
    with pytest.raises(ValueError):
        LwdTopology.from_dict(
            edge_share_attach_payload(
                {0: {"rpc_port": _ENDPOINT}, 1: {"attach": "bad"}}
            )
        )


def test_api_is_projected_into_the_serve_view(tmp_path: Path) -> None:
    path = _write(tmp_path, {0: {"rpc_port": _ENDPOINT}, 1: {"attach": _ENDPOINT}})

    primary = LwdConfig.from_dict({"path": str(path), "role": "edge", "instance_id": 0})
    assert primary.api.rpc_port == _ENDPOINT
    assert primary.api.attach is None
    assert primary.api.primary == 0

    frontend = LwdConfig.from_dict(
        {"path": str(path), "role": "edge", "instance_id": 1}
    )
    assert frontend.api.attach == _ENDPOINT
    assert frontend.api.rpc_port is None
    assert frontend.api.primary == 0

    standalone = LwdConfig.from_dict(
        {"path": str(path), "role": "edge", "instance_id": 2}
    )
    assert not standalone.api.requested


def test_edge_share_shares_one_engine_with_primary_api_block(
    tmp_path: Path,
) -> None:
    """The shared engine is decided by the scene; edge 0 declares its primary."""
    path = _write(tmp_path, None)
    topology = LwdTopology.from_file(str(path))
    for identity in range(3):
        assert topology.engine_primary("edge", identity) == 0
        assert topology.engine_members("edge", identity) == (0, 1, 2)
        config = LwdConfig.from_topology(str(path), "edge", identity, topology)
        assert config.api.requested == (identity == 0)
        assert {c.connection_id.edge_id for c in config.connections} == {0, 1, 2}


def test_edge_share_requires_edge_zero_api_rpc_port() -> None:
    payload = edge_share_attach_payload()
    payload["edges"][0].pop("api")
    with pytest.raises(ValueError, match=r"edge 0.*api\.rpc_port"):
        LwdTopology.from_dict(payload)


def test_device_edge_share_requires_edge_zero_api_rpc_port() -> None:
    payload = topology_payload("s2_edge_share_1dp.yaml")
    payload["edges"][0].pop("api")
    with pytest.raises(ValueError, match=r"edge 0.*api\.rpc_port"):
        LwdTopology.from_dict(payload)


def test_frontend_attaches_to_the_endpoint_owner() -> None:
    topology = LwdTopology.from_dict(shared_payload())
    assert topology.rpc_port_owner(_ENDPOINT) == 0
    assert topology.rpc_port_owner("10.0.0.1:9999") is None
    assert topology.engine_primary("edge", 1) == 0
    assert topology.engine_members("edge", 0) == (0, 1, 2)
    assert topology.engine_members("edge", 1) == (0, 1, 2)
    assert topology.engine_members("edge", 2) == (0, 1, 2)
    assert topology.engine_members("cloud", 0) == (0,)


def test_shared_engine_owns_every_member_connection(tmp_path: Path) -> None:
    path = _write(tmp_path, {0: {"rpc_port": _ENDPOINT}, 1: {"attach": _ENDPOINT}})
    topology = LwdTopology.from_file(str(path))
    shared = LwdConfig.from_topology(str(path), "edge", 0, topology)
    frontend = LwdConfig.from_topology(str(path), "edge", 1, topology)
    no_api_block = LwdConfig.from_topology(str(path), "edge", 2, topology)

    for config in (shared, frontend, no_api_block):
        assert {c.connection_id.edge_id for c in config.connections} == {0, 1, 2}
        assert len(config.connections) == 3


def test_frontend_digest_is_stable_across_optional_attach_blocks() -> None:
    with_attach = LwdTopology.from_dict(shared_payload())
    without_attach = LwdTopology.from_dict(edge_share_attach_payload())
    assert with_attach.frontend_digest == without_attach.frontend_digest
    assert with_attach.digest != without_attach.digest


def test_resolve_lwd_config_without_topology_has_no_api() -> None:
    assert resolve_lwd_config({}) is None
    assert resolve_lwd_config({"other": 1}) is None


def test_api_config_requires_an_edge_instance(tmp_path: Path) -> None:
    path = _write(tmp_path, {0: {"rpc_port": _ENDPOINT}, 1: {"attach": _ENDPOINT}})
    api = LwdAPIConfig(rpc_port=_ENDPOINT)
    with pytest.raises(ValueError, match="edge instances only"):
        api.validate_topology(
            LwdConfig.from_dict({"path": str(path), "role": "cloud", "instance_id": 0})
        )


def test_api_is_rejected_outside_edge_share_on_host_comm() -> None:
    """A shared engine is exclusive to edge_share, on both data planes."""
    payload = host_cluster_payload({0: {"rpc_port": _ENDPOINT}})
    with pytest.raises(ValueError, match="only valid for scene=edge_share"):
        LwdTopology.from_dict(payload)


def test_rpc_port_must_belong_to_the_shared_engine_primary() -> None:
    with pytest.raises(ValueError, match="declared by edge 0"):
        LwdTopology.from_dict(edge_share_attach_payload({1: {"rpc_port": _ENDPOINT}}))
