# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Original path/role/instance entry, without parallel or model projection."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, NotRequired

from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import TypedDict

from .api import LwdAPIConfig
from .coordination import LwdCoordinationConfig
from .topology import LwdDP, LwdDPConnection, LwdId, LwdInstance, LwdString, LwdTopology


@with_config(ConfigDict(extra="forbid"))
class _LwdEntry(TypedDict):
    path: LwdString
    role: Literal["edge", "cloud"]
    instance_id: NotRequired[LwdId]


@dataclass(frozen=True)
class LwdConfig:
    path: str
    role: str
    instance_id: int
    topology: LwdTopology
    coordination: LwdCoordinationConfig | None = None
    api: LwdAPIConfig = field(default_factory=LwdAPIConfig)
    cloud_dp_size: int | None = None
    shared_config_revision: str | None = None
    coord_port_overrides: dict[int, int] | None = field(default=None, repr=False)
    launch_dp_indices: tuple[int, ...] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.topology.dynamic_membership:
            object.__setattr__(
                self,
                "api",
                LwdAPIConfig.from_instance(self.instance, self.role, self.topology),
            )
            self.api.validate_topology(self)

    @classmethod
    def from_dict(cls, raw: Any) -> "LwdConfig":
        if isinstance(raw, dict) and "coordination" in raw:
            raise ValueError(
                "[LWD] coordination is retired from lwd_config; "
                "it is now generated inside the topology yaml by "
                "gen_lwd_topology.py. Remove the coordination block "
                "from your lwd_config.yaml."
            )
        entry = TypeAdapter(_LwdEntry).validate_python(raw)
        path, role = entry["path"], entry["role"]
        identity = entry.get("instance_id")
        topology = LwdTopology.from_file(path)
        if identity is None:
            if not topology.dynamic_membership:
                raise ValueError("[LWD] static configuration requires instance_id")
            identity = 0
        elif topology.dynamic_membership:
            raise ValueError("[LWD] dynamic configuration uses name, not instance_id")
        return cls.from_topology(path, role, identity, topology)

    @staticmethod
    def _validate_dynamic_role(role: str, topology: LwdTopology) -> None:
        coordination = topology.coordination
        if role == "cloud":
            if topology.dp is None and not topology.gateway.enabled:
                raise ValueError("[LWD] cloud without dp requires gateway.enabled=true")
            if topology.discovery is not None:
                raise ValueError("[LWD] cloud must not configure discovery")
            if coordination is None or not coordination.enabled:
                raise ValueError("[LWD] dynamic cloud requires enabled coordination")
            if topology.gateway.url is not None:
                raise ValueError("[LWD] gateway.url is configured only on the edge")
            if not topology.on_demand_membership:
                for dp in topology.dp or ():
                    if None in (dp.ctrl_port, dp.data_port, dp.coord_port):
                        raise ValueError(
                            "[LWD] dynamic cloud DP needs ctrl/data/coord ports"
                        )
            return
        if topology.discovery is None and not topology.gateway.enabled:
            raise ValueError("[LWD] non-scan dynamic edge requires an enabled gateway")
        if topology.discovery is None and topology.dp is not None:
            raise ValueError("[LWD] non-scan dynamic edge must omit dp")
        if topology.dp is not None:
            if len(topology.dp) != 1 or topology.dp[0].dp_idx != 0:
                raise ValueError("[LWD] dynamic edge must configure only local DP0")
            if any(
                port is not None
                for dp in topology.dp
                for port in (dp.ctrl_port, dp.data_port, dp.coord_port)
            ):
                raise ValueError("[LWD] dynamic edge DP must not listen")
        if topology.gateway.enabled:
            if topology.gateway.url is None:
                raise ValueError("[LWD] enabled gateway requires a URL")
            if coordination is None or not coordination.enabled:
                raise ValueError("[LWD] dynamic gateway requires local coordination")

    @classmethod
    def from_topology(
        cls,
        path: str,
        role: str,
        identity: int,
        topology: LwdTopology,
    ) -> "LwdConfig":
        """Build an entry around an already parsed in-memory topology."""
        if topology.dynamic_membership and topology.membership_mode is None:
            on_demand = (
                topology.discovery is None if role == "edge" else topology.dp is None
            )
            object.__setattr__(
                topology,
                "membership_mode",
                "on_demand" if on_demand and topology.gateway.enabled else "scan",
            )
        if topology.dynamic_membership:
            cls._validate_dynamic_role(role, topology)
        if topology.dynamic_membership:
            instance = (
                topology.local_instance(role) if topology.dp is not None else None
            )
        else:
            instance = topology.instance(role, identity)
        raw_coordination = (
            instance.coordination if instance is not None else topology.coordination
        )
        coordination = None
        if raw_coordination is not None:
            coord_dict = asdict(raw_coordination)
            if role == "cloud":
                coord_dict["instance_id"] = (
                    instance.name
                    if instance is not None and instance.name is not None
                    else f"cloud-{identity}"
                )
            coordination = LwdCoordinationConfig.from_dict(coord_dict)
            coordination.validate_role(role)
        cloud_dp_size = None
        if instance is not None and role == "cloud" and not topology.dynamic_membership:
            cloud_dp_size = len(instance.dp)
        return cls(
            path,
            role,
            identity,
            topology,
            coordination,
            cloud_dp_size=cloud_dp_size,
            shared_config_revision=topology.shared_config_digest(role),
        )

    def with_launch_options(
        self, coord_ports: dict[int, int] | None, dp_indices: tuple[int, ...]
    ) -> "LwdConfig":
        from dataclasses import replace

        return replace(
            self,
            coord_port_overrides=coord_ports,
            launch_dp_indices=dp_indices,
        )

    @property
    def instance(self) -> LwdInstance:
        if self.topology.dynamic_membership:
            return self.topology.local_instance(self.role)
        return self.topology.instance(self.role, self.instance_id)

    def local_dp(self, dp_rank: int) -> LwdDP:
        for dp in self.instance.dp:
            if dp.dp_idx == dp_rank:
                return dp
        raise ValueError(f"[LWD] DP {dp_rank} is not local to this engine")

    @property
    def connections(self) -> tuple[LwdDPConnection, ...]:
        # A shared edge engine exists only in static edge_share: its primary is
        # edge 0 and it owns every logical edge -> cloud connection. Dynamic
        # edge_share and all other scenes use independent named edge engines.
        return tuple(
            connection
            for identity in self.topology.engine_members(self.role, self.instance_id)
            for connection in self.topology.connections(self.role, identity)
        )

    @property
    def initial_connections(self) -> tuple[LwdDPConnection, ...]:
        """Connections present before the runtime admits any pair.

        The static plan membership engine starts with no active pair; its
        edge-0 member runtime admits connections as clouds become ready.
        """
        if self.topology.is_static_edge_share_plan and self.role == "edge":
            return ()
        return self.connections
