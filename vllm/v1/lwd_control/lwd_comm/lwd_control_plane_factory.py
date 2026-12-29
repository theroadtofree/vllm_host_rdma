# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the control plane of one DP rank from `VllmConfig.lwd_config`
plus the engine's per-process generation.

Every cloud DP rank binds its topology `ctrl_port` on all interfaces. One
edge process serves every DP connection of its instance: the edge plane of
DP rank i connects to the cloud DP rank of the same index.
"""

from vllm.config.lwd import LwdConfig
from vllm.utils.network_utils import is_valid_ipv6_address, make_zmq_path
from vllm.v1.lwd_control.lwd_comm.lwd_control_plane import (
    LwdCloudControlPlane,
    LwdCloudControlPlaneSpec,
    LwdControlPlane,
    LwdEdgeControlPlane,
    LwdEdgeControlPlaneSpec,
)
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdRunnerKind
from vllm.v1.lwd_control.lwd_comm.lwd_source_addr import lwd_ctrl_dp_source
from vllm.v1.lwd_control.lwd_comm.lwd_zmq_path import make_lwd_zmq_path

# The topology address may be unreachable from inside the host (NAT,
# containers), so the cloud binds every interface of the address family.
_LWD_IPV4_ANY = "0.0.0.0"
_LWD_IPV6_ANY = "::"


def lwd_create_control_plane(
    lwd_config: LwdConfig,
    dp_rank: int,
    dp_size: int,
    runner_kind: LwdRunnerKind = "v1",
    *,
    config_hash: str,
    generation: str,
) -> LwdControlPlane:
    """Create, not start, the control plane of this engine's DP rank.

    Args:
        lwd_config: `VllmConfig.lwd_config` of this instance.
        dp_rank: `ParallelConfig.data_parallel_index` of this engine.
        dp_size: Global DP size. Non-MoE engine processes reset
            `ParallelConfig.data_parallel_size` to 1 before the engine is
            built, so read it before that.
        runner_kind: Model runner generation shared by the edge and cloud.
        config_hash: sha256 of this engine's model `config.json`
            (`lwd_model_config_hash`), advertised in every hello/accept
            so the peer can refuse a different model.
        generation: This engine process's per-start generation -- the
            edge's `session_id`, the cloud's `boot_id` -- an engine
            instance attribute wired in explicitly. It is never parsed
            from YAML and never carried on `LwdConfig`; the spec (hence
            every hello/accept) is its only path into the plane.

    Raises:
        ValueError: `dp_size` or `dp_rank` does not match the topology or
            the role.
        ValueError: `generation` is empty.

    """
    if not generation:
        raise ValueError(
            "[LWD] the engine must wire its per-process generation into "
            "the control plane, got an empty one"
        )
    _lwd_validate_dp(lwd_config, dp_rank, dp_size)
    if lwd_config.role == "cloud":
        return LwdCloudControlPlane(
            _lwd_cloud_spec(
                lwd_config, dp_rank, dp_size, runner_kind, config_hash, generation
            )
        )
    return LwdEdgeControlPlane(
        _lwd_edge_spec(
            lwd_config, dp_rank, dp_size, runner_kind, config_hash, generation
        )
    )


def _lwd_validate_dp(lwd_config: LwdConfig, dp_rank: int, dp_size: int) -> None:
    """The edge runs one process per instance; the cloud one engine per DP."""
    topology_dp_size = len(lwd_config.instance.dp)
    if lwd_config.role == "edge":
        # One edge process serves every DP connection, so its vLLM DP size
        # is 1 and its dp_rank is 0.
        if dp_size != 1 or dp_rank != 0:
            raise ValueError(
                f"[LWD] edge instance {lwd_config.instance_id} runs one engine "
                f"for its {topology_dp_size} DP connections; start it with "
                f"data parallel size 1, got dp_size={dp_size} dp_rank={dp_rank}"
            )
        if topology_dp_size < 1:
            raise ValueError("[LWD] instance must have at least one DP")
        return
    cloud_dp_size = lwd_config.cloud_dp_size or topology_dp_size
    if dp_size != cloud_dp_size:
        raise ValueError(
            f"[LWD] vLLM data parallel size {dp_size} != cloud DP count "
            f"{cloud_dp_size} of cloud instance {lwd_config.instance_id}"
        )
    if not 0 <= dp_rank < dp_size:
        raise ValueError(f"[LWD] dp_rank {dp_rank} not in [0, {dp_size})")


def lwd_ctrl_tos(lwd_config: LwdConfig) -> int | None:
    """IP TOS byte of the control links from the topology's qos block.

    The YAML carries a 6-bit DSCP, so the wire field is ``dscp << 2``;
    an unset qos block or ctrl plane leaves the links unmarked. Derived
    here from the immutable topology, never read from the vLLM config
    global at socket-open time: control sockets open outside every
    ``set_current_vllm_config`` context, where the global is always
    None (reading it there made every configured DSCP silently never
    reach a socket).
    """
    qos = lwd_config.topology.qos
    ctrl_plane = qos.ctrl_plane if qos is not None else None
    dscp = ctrl_plane.dscp if ctrl_plane is not None else None
    if dscp is None:
        return None
    return (int(dscp) & 63) << 2


def _lwd_cloud_spec(
    lwd_config: LwdConfig,
    dp_rank: int,
    dp_size: int,
    runner_kind: LwdRunnerKind,
    config_hash: str,
    generation: str,
) -> LwdCloudControlPlaneSpec:
    local = lwd_config.local_dp(dp_rank)
    assert local.ctrl_port is not None, "topology requires ctrl_port on clouds"
    bind_host = _LWD_IPV6_ANY if is_valid_ipv6_address(local.addr) else _LWD_IPV4_ANY
    return LwdCloudControlPlaneSpec(
        instance_id=(
            lwd_config.instance.name
            if lwd_config.topology.dynamic_membership
            else lwd_config.instance_id
        ),
        dp_rank=dp_rank,
        dp_size=dp_size,
        bind_endpoint=make_zmq_path("tcp", bind_host, local.ctrl_port),
        config=lwd_config.topology.control_plane,
        ctrl_tos=lwd_ctrl_tos(lwd_config),
        expected_edge_ids=tuple(
            sorted(
                c.connection_id.edge_id
                for c in lwd_config.connections
                if c.connection_id.dp_idx == dp_rank
            )
        ),
        # This cloud engine process's generation, wired in by the engine
        # (a fresh value per start) and advertised in every accept.
        boot_id=generation,
        runner_kind=runner_kind,
        mixed_structured_output=lwd_config.topology.feature_ctrl.mixed_structured_output,
        config_hash=config_hash,
    )


def _lwd_edge_spec(
    lwd_config: LwdConfig,
    dp_rank: int,
    dp_size: int,
    runner_kind: LwdRunnerKind,
    config_hash: str,
    generation: str,
) -> LwdEdgeControlPlaneSpec:
    """Endpoints of the cloud DP ranks this edge engine connects to.

    One edge process serves every DP connection of its instance: link i
    connects to the cloud DP rank of DP index i. Each endpoint embeds
    ITS OWN edge DP's addr as the source (libzmq 'tcp://src:0;dst:port'
    connect syntax) — host comm does not force one edge's DPs onto a
    single addr, so a multi-NIC edge pairs each DP through its own
    egress; None keeps the kernel-chosen source.
    """
    connections = sorted(lwd_config.initial_connections, key=lambda c: c.connection_id)
    cloud_dp_sizes = {cloud.id: len(cloud.dp) for cloud in lwd_config.topology.clouds}
    return LwdEdgeControlPlaneSpec(
        instance_id=(
            lwd_config.instance.name
            if lwd_config.topology.dynamic_membership
            else lwd_config.instance_id
        ),
        dp_rank=dp_rank,
        dp_size=dp_size,
        cloud_endpoints=tuple(
            make_lwd_zmq_path(
                "tcp",
                c.cloud.addr,
                c.cloud.ctrl_port,
                source_addr=lwd_ctrl_dp_source(c.edge.addr),
            )
            for c in connections
            if c.cloud.ctrl_port is not None
        ),
        connection_ids=tuple(c.connection_id for c in connections),
        cloud_dp_sizes=tuple(
            cloud_dp_sizes[c.connection_id.cloud_id] for c in connections
        ),
        runtime_links=lwd_config.topology.is_static_edge_share_plan,
        config=lwd_config.topology.control_plane,
        runner_kind=runner_kind,
        mixed_structured_output=lwd_config.topology.feature_ctrl.mixed_structured_output,
        config_hash=config_hash,
        ctrl_tos=lwd_ctrl_tos(lwd_config),
        # This edge engine process's generation, wired in by the engine
        # (a fresh value per start) and carried in every hello.
        session_id=generation,
    )
