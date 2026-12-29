# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from ipaddress import ip_address
from typing import TYPE_CHECKING

from vllm.config.lwd.coordination import LwdCoordinationConfig
from vllm.config.lwd.entry import LwdConfig
from vllm.config.lwd.topology import LwdDP

if TYPE_CHECKING:
    from vllm.config.parallel import ParallelConfig

LWD_CTRL_PORT_BASE = 30000
LWD_COORD_PORT_BASE = 30100
LWD_DATA_PORT_BASE = 16666


def _unicast_address(value: str) -> str:
    try:
        address = ip_address(value)
    except ValueError as exc:
        raise ValueError(f"[LWD] invalid launch address {value!r}") from exc
    if address.is_unspecified or address.is_multicast:
        raise ValueError("[LWD] launch address must be a concrete unicast IP")
    return str(address)


@dataclass(frozen=True)
class LwdLocalDPLaunch:
    dp_idx: int
    addr: str
    physical_device_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.dp_idx) is not int or self.dp_idx < 0:
            raise ValueError("[LWD] launch dp_idx must be a non-negative integer")
        object.__setattr__(self, "addr", _unicast_address(self.addr))
        if not self.physical_device_ids or any(
            type(device) is not int or device < 0 for device in self.physical_device_ids
        ):
            raise ValueError("[LWD] every launch DP needs physical device IDs")
        if len(set(self.physical_device_ids)) != len(self.physical_device_ids):
            raise ValueError("[LWD] launch physical device IDs must be unique")


@dataclass(frozen=True)
class LwdLaunchMetadata:
    cloud_dp_size: int
    local_dps: tuple[LwdLocalDPLaunch, ...]
    dp0_address: str | None = None
    dp0_first_rank: int | None = None

    def __post_init__(self) -> None:
        if type(self.cloud_dp_size) is not int or self.cloud_dp_size < 1:
            raise ValueError("[LWD] cloud_dp_size must be a positive integer")
        if not self.local_dps:
            raise ValueError("[LWD] launch metadata must contain a local DP")
        indices = [dp.dp_idx for dp in self.local_dps]
        if len(set(indices)) != len(indices):
            raise ValueError("[LWD] launch DP indices must be unique")
        if any(not 0 <= index < self.cloud_dp_size for index in indices):
            raise ValueError("[LWD] launch dp_idx is outside cloud_dp_size")
        if self.dp0_address is not None:
            object.__setattr__(self, "dp0_address", _unicast_address(self.dp0_address))
        if self.dp0_first_rank is not None and (
            type(self.dp0_first_rank) is not int or self.dp0_first_rank < 0
        ):
            raise ValueError("[LWD] DP0 first physical rank must be non-negative")


def parse_lwd_coord_ports(value: str | list[str] | None) -> dict[int, int] | None:
    if value is None:
        return None
    error = "[LWD] --lwd-coord-ports requires one dp_idx:port,... value"
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError(error)
        value = value[0]
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise ValueError(error)
    result: dict[int, int] = {}
    for item in value.split(","):
        fields = item.split(":")
        if len(fields) != 2 or any(
            not field or not field.isascii() or not field.isdecimal()
            for field in fields
        ):
            raise ValueError(error)
        dp_idx, port = (int(field) for field in fields)
        if dp_idx in result or not 1 <= port <= 65535:
            raise ValueError(error)
        result[dp_idx] = port
    return result


def validate_lwd_coord_port_coverage(
    config: LwdConfig,
    coord_ports: dict[int, int],
    local_dp_indices: tuple[int, ...],
) -> None:
    if (
        config.role != "cloud"
        or not config.topology.dynamic_membership
        or not config.topology.on_demand_membership
    ):
        raise ValueError("[LWD] --lwd-coord-ports applies only to a non-scan cloud")
    expected = set(local_dp_indices)
    if set(coord_ports) != expected:
        raise ValueError(
            "[LWD] --lwd-coord-ports must exactly cover the original "
            f"command's local DP set {sorted(expected)}"
        )


def _instance_name(role: str, addr: str, first_rank: int) -> str:
    canonical = _unicast_address(addr).replace(":", "_")
    return f"{role}-{canonical}-r{first_rank}"


def _validate_cloud_listeners(dps: tuple[LwdDP, ...]) -> None:
    wildcard_ports: dict[int, int] = {}
    listeners: dict[tuple[str, int], str] = {}
    for dp in dps:
        for kind, port in (
            ("ctrl", dp.ctrl_port),
            ("data", dp.data_port),
            ("coord", dp.coord_port),
        ):
            if port is None:
                continue
            endpoint = (dp.addr, port)
            if kind == "ctrl" and port in wildcard_ports:
                raise ValueError(
                    "[LWD] listener conflict: wildcard ctrl_port "
                    f"{port} is used by DP{wildcard_ports[port]} and DP{dp.dp_idx}"
                )
            if kind == "ctrl":
                wildcard_ports[port] = dp.dp_idx
            previous = listeners.get(endpoint)
            if previous is not None:
                raise ValueError(
                    "[LWD] listener conflict: "
                    f"{previous} and {kind}_port both use {dp.addr}:{port}"
                )
            listeners[endpoint] = f"{kind}_port of DP{dp.dp_idx}"


def resolve_lwd_launch_identity(
    config: LwdConfig,
    metadata: LwdLaunchMetadata,
    *,
    coord_ports: dict[int, int] | None = None,
) -> LwdConfig:
    topology = config.topology
    if not topology.dynamic_membership:
        return config
    local_by_idx = {dp.dp_idx: dp for dp in metadata.local_dps}
    raw_by_idx = {dp.dp_idx: dp for dp in topology.dp or ()}
    coord_ports = (
        config.coord_port_overrides if coord_ports is None else coord_ports
    ) or {}
    if coord_ports and not set(coord_ports) >= set(local_by_idx):
        raise ValueError("[LWD] coord CLI does not cover every local DP")

    if not topology.on_demand_membership:
        if config.role == "cloud" and metadata.cloud_dp_size != len(raw_by_idx):
            raise ValueError(
                "[LWD] scan cloud data_parallel_size must equal its configured DP count"
            )
        resolved_dps = tuple(raw_by_idx[index] for index in sorted(raw_by_idx))
        cloud_dp_size = len(resolved_dps)
    else:
        if config.role == "edge" and (
            metadata.cloud_dp_size != 1 or set(local_by_idx) != {0}
        ):
            raise ValueError("[LWD] an on-demand edge launches only local DP0")
        resolved: list[LwdDP] = []
        for dp_idx, launch in sorted(local_by_idx.items()):
            first_rank = launch.physical_device_ids[0]
            worker_count = len(launch.physical_device_ids)
            if config.role == "edge":
                ctrl_port = data_port = coord_port = None
            else:
                ctrl_port = LWD_CTRL_PORT_BASE + first_rank
                coord_port = coord_ports.get(dp_idx, LWD_COORD_PORT_BASE + first_rank)
                data_port = LWD_DATA_PORT_BASE + first_rank
            resolved.append(
                LwdDP(
                    dp_idx=dp_idx,
                    addr=launch.addr,
                    worker_count=worker_count,
                    ctrl_port=ctrl_port,
                    coord_port=coord_port,
                    data_port=data_port,
                )
            )
        resolved_dps = tuple(resolved)
        cloud_dp_size = metadata.cloud_dp_size
        if config.role == "cloud":
            _validate_cloud_listeners(resolved_dps)

    name = topology.name
    if name is None:
        name_first_rank: int | None
        name_dp0_address: str | None
        if config.role == "edge":
            dp0 = resolved_dps[0]
            name_first_rank = local_by_idx[0].physical_device_ids[0]
            name_dp0_address = dp0.addr
        else:
            local_dp0 = local_by_idx.get(0)
            raw_dp0 = raw_by_idx.get(0)
            name_dp0_address = (
                raw_dp0.addr
                if raw_dp0 is not None
                else local_dp0.addr
                if local_dp0 is not None
                else metadata.dp0_address
            )
            name_first_rank = (
                local_dp0.physical_device_ids[0]
                if local_dp0 is not None
                else metadata.dp0_first_rank
            )
            if name_first_rank is None:
                raise ValueError(
                    "[LWD] automatic name requires DP0's first physical rank; "
                    "set an explicit name when DP0 is launched remotely"
                )
        if name_dp0_address is None:
            raise ValueError("[LWD] automatic name requires a DP0 address")
        name = _instance_name(config.role, name_dp0_address, name_first_rank)

    coordination = None
    if topology.coordination is not None:
        raw_coordination = asdict(topology.coordination)
        if config.role == "cloud":
            raw_coordination["instance_id"] = name
        coordination = LwdCoordinationConfig.from_dict(raw_coordination)
        coordination.validate_role(config.role)
    resolved_topology = topology.with_resolved_local_instance(name, resolved_dps)
    return replace(
        config,
        topology=resolved_topology,
        coordination=coordination,
        cloud_dp_size=cloud_dp_size,
    )


def lwd_launch_metadata_from_parallel(
    config: LwdConfig, parallel_config: ParallelConfig
) -> LwdLaunchMetadata:
    from vllm.platforms import current_platform
    from vllm.utils.network_utils import get_ip
    from vllm.v1.engine.utils import get_physical_gpu_ids_for_local_dp_rank

    cloud_dp_size = config.cloud_dp_size or parallel_config.data_parallel_size
    local_indices = config.launch_dp_indices
    if parallel_config.data_parallel_rank_local is not None:
        local_indices = (parallel_config.data_parallel_index,)
    elif local_indices is None:
        local_size = parallel_config.data_parallel_size_local
        start = parallel_config.data_parallel_index
        local_indices = tuple(range(start, start + local_size))
    addr = get_ip()
    assigned = parallel_config.assigned_physical_gpu_ids
    local_dps = []
    for local_rank, dp_idx in enumerate(local_indices):
        physical_ids = get_physical_gpu_ids_for_local_dp_rank(
            current_platform.device_control_env_var,
            local_rank,
            parallel_config.world_size,
            parallel_config.local_world_size,
            user_assigned_gpu_ids=assigned,
        )
        local_dps.append(LwdLocalDPLaunch(dp_idx, addr, tuple(physical_ids)))
    local_dp0 = next((dp for dp in local_dps if dp.dp_idx == 0), None)
    return LwdLaunchMetadata(
        cloud_dp_size=cloud_dp_size,
        local_dps=tuple(local_dps),
        dp0_address=(
            local_dp0.addr
            if local_dp0 is not None
            else parallel_config.data_parallel_master_ip
        ),
        dp0_first_rank=(
            local_dp0.physical_device_ids[0] if local_dp0 is not None else None
        ),
    )
