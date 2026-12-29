# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""File schema for LWD, independent of devices and distributed initialization."""

import json
from collections.abc import Hashable
from dataclasses import asdict
from hashlib import sha256
from ipaddress import ip_address, ip_network
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    TypeAdapter,
    field_validator,
    model_validator,
)
from pydantic.dataclasses import dataclass

LwdId = Annotated[int, Field(strict=True, ge=0)]
LwdCount = Annotated[int, Field(strict=True, ge=1)]
LwdPort = Annotated[int, Field(strict=True, ge=1, le=65535)]
LwdString = Annotated[StrictStr, Field(pattern=r"\S")]
LwdPositiveSeconds = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]


def _canonical_json(payload: dict[str, Any]) -> bytes:
    """Deterministic encoding of a validated semantic snapshot: hashing
    this (never the YAML spelling) is what makes the digests stable under
    formatting and key order."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _address(value: str) -> str:
    address = ip_address(value)
    if address.is_unspecified or address.is_multicast:
        raise ValueError("[LWD] addr must be a unicast endpoint IP")
    return str(address)


def _reject_legacy_coordination_fields(raw: Any) -> Any:
    if isinstance(raw, dict):
        retired = {"control_url", "control_url_map", "listen_port"}.intersection(raw)
        if retired:
            names = ", ".join(sorted(retired))
            raise ValueError(
                f"[LWD] {names} are retired; configure cloud DP "
                "coord_port/coord_url instead"
            )
    return raw


def _validate_source_ip(value: str | None) -> str | None:
    if value is None:
        return value
    try:
        address = ip_address(value)
    except ValueError as exc:
        raise ValueError(
            f"[LWD] coordination.source_ip {value!r} is not a valid IP address"
        ) from exc
    if address.is_unspecified or address.is_multicast:
        raise ValueError("[LWD] coordination.source_ip must be a unicast endpoint IP")
    return value


def _validate_coord_url(value: str, coord_port: int | None) -> None:
    if any(char.isspace() for char in value):
        raise ValueError("[LWD] coord_url must not contain whitespace")
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError as exc:
        raise ValueError(f"[LWD] invalid coord_url: {exc}") from exc
    if url.scheme not in ("http", "https") or not url.hostname:
        raise ValueError("[LWD] coord_url must be an HTTP(S) endpoint with a host")
    try:
        address = ip_address(url.hostname)
    except ValueError:
        # DNS names are supported for NAT, proxies and external gateways.
        pass
    else:
        if address.is_unspecified or address.is_multicast:
            raise ValueError("[LWD] coord_url host must be a routable endpoint")
    if coord_port is None:
        raise ValueError("[LWD] coord_url requires coord_port on the same DP")
    if port is None or port < 1:
        raise ValueError("[LWD] coord_url must include a valid explicit port")


class _UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate mapping keys instead of silently replacing values."""

    def construct_mapping(
        self, node: yaml.MappingNode, deep: bool = False
    ) -> dict[Hashable, Any]:
        result: dict[Hashable, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError("[LWD] YAML mapping keys must be strings")
            if key in result:
                raise ValueError(f"[LWD] duplicate YAML key: {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdHostDataPlane:
    """Settings of the host (RoCE) data plane; only meaningful when
    ``deployment.data_plane_comm`` is ``host``."""

    up_buffer_size: LwdCount | None = None
    """UP (edge->cloud) block size in MB. Omitted = derived from the model
    (hidden size, hash layers, ``max_num_batched_tokens``) and rounded up
    to 32 MiB. Set it only to override the derivation: a value below the
    derived requirement is accepted with a startup warning, and a frame
    larger than the block is rejected at submit. Identical on both peers."""

    down_buffer_size: LwdCount = 32
    """DOWN (cloud->edge) block size in MB; identical on both peers."""

    up_buffer_count: LwdCount | None = None
    """UP (edge->cloud) blocks per channel: the edge's D2H staging depth
    (edge side) and the slot headroom awaiting cloud consumption (cloud
    side). Omitted = role default: edge 2, cloud 4. Asymmetric counts are
    valid (the sender writes tag % peer_n_slots, the receiver reads
    tag % its own) but must be >= 1."""

    down_buffer_count: LwdCount | None = None
    """DOWN (cloud->edge) blocks per channel: the cloud's D2H staging depth
    (cloud side) and the edge's receive slots (edge side). Omitted = 1 on
    both roles; DOWN traffic is decode-sized, so 1 suffices."""

    deployment: Literal["in_process", "sidecar"] = "in_process"
    """"in_process" = the transport runs inside each engine process;
    "sidecar" = one dedicated transport daemon per host owns the
    listeners and engines attach through the ctl socket + shm. Both peers
    of a link must match."""

    backend: Literal["uct", "ucp"] = "uct"
    """Host data-plane transport kernel: "uct" = direct-UCT (UHC3 wire,
    default; works under the edge-cloud firewall policy) or "ucp" =
    classic UCP worker/ep (UHC1 wire; where the network allows UCP
    wireup, e.g. same-rack test beds). Both peers of a link must
    match."""


LWD_API_BIND_BASE_PORT_DEFAULT = 61000
"""Default ``deployment.api_bind_base_port``: the reserved edge_share
engine IO band then occupies [61000, 61015]."""

LWD_API_MAX_FRONTENDS = 8
"""Frontend capacity of the edge_share engine IO band: two reserved
ports per frontend (``api_bind_base_port + 2*idx / +1``), 16 in total.
The cap is enforced where ports are actually occupied (the
``engine_io_addresses`` derivation: bind side, pre-seed and
registration authority all derive through it), NOT at config time —
the yaml may describe larger plans."""


LWD_GLOO_FIXPORT_BASE_DEFAULT = 40000
"""Default base of a gloo fixport band (device comm): the first band on
an address starts here; every further DP on the same address advances by
its own span (see ``LwdTopology.gloo_fixport_of_rank``)."""


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdDiscovery:
    cloud_cidrs: Annotated[tuple[LwdString, ...], Field(min_length=1)]
    coord_ports: Annotated[tuple[LwdPort, ...], Field(min_length=1, max_length=16)] = (
        tuple(range(18000, 18016))
    )
    max_addresses: Annotated[int, Field(strict=True, ge=1)] = 1024
    connect_concurrency: Annotated[int, Field(strict=True, ge=1)] = 32
    connect_timeout: LwdPositiveSeconds = 0.5
    scan_interval_s: LwdPositiveSeconds = 5.0
    missing_retry_max_seconds: LwdPositiveSeconds = 60.0
    remove_missing_after_s: LwdPositiveSeconds = 60.0

    @model_validator(mode="after")
    def validate_targets(self) -> "LwdDiscovery":
        addresses = sum(
            max(ip_network(cidr, strict=False).num_addresses - 2, 1)
            for cidr in self.cloud_cidrs
        )
        if addresses > self.max_addresses:
            raise ValueError("[LWD] discovery exceeds max_addresses")
        if len(set(self.coord_ports)) != len(self.coord_ports):
            raise ValueError("[LWD] discovery.coord_ports must be unique")
        return self


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdDeployment:
    scene: Literal["edge_share", "lwd_cluster"]
    """Static layouts contain a complete inventory; dynamic layouts contain only
    the local instance and discover cloud endpoints before serving requests."""
    edges_num: Annotated[int, Field(strict=True, ge=0)] = 0
    clouds_num: Annotated[int, Field(strict=True, ge=0)] = 0
    dynamic_membership: StrictBool = False
    hccl_world_size: LwdCount | None = None
    data_plane_comm: Literal["device", "host"] = "device"
    data_plane_host: LwdHostDataPlane | None = None
    api_bind_base_port: Annotated[int, Field(strict=True, ge=1024, le=65520)] = (
        LWD_API_BIND_BASE_PORT_DEFAULT
    )

    @model_validator(mode="after")
    def validate_shape(self) -> "LwdDeployment":
        if (
            self.scene != "edge_share"
            and self.api_bind_base_port != LWD_API_BIND_BASE_PORT_DEFAULT
        ):
            raise ValueError(
                "[LWD] deployment.api_bind_base_port is an edge_share "
                f"setting and must not be configured for scene={self.scene!r}"
            )
        if self.dynamic_membership and (
            self.scene not in ("lwd_cluster", "edge_share")
            or self.data_plane_comm != "host"
            or (
                self.data_plane_host is not None
                and self.data_plane_host.deployment != "in_process"
            )
        ):
            raise ValueError(
                "[LWD] dynamic_membership requires host in_process "
                "with scene=lwd_cluster or edge_share"
            )
        if not self.dynamic_membership and (self.edges_num < 1 or self.clouds_num < 1):
            raise ValueError("[LWD] static deployment instance counts must be positive")
        return self


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdQosDataPlane:
    """QoS of the LWD data plane (host comm: injected into UCX at link
    init, code-level, no env; device comm ignores these)."""

    traffic_class: Annotated[int, Field(strict=True, ge=0, le=255)] | None = None
    """IB traffic-class byte, i.e. RoCEv2 ``DSCP << 2 | ECN`` (138 is DSCP
    34 + ECN 2). None = UCX default (auto -> 106 for RoCEv2). Host comm
    defaults it to 138. Effective QoS needs matching switch PFC/ETS policy,
    usually paired with ``sl``; identical on both peers."""

    sl: Annotated[int, Field(strict=True, ge=0, le=15)] | None = None
    """RoCEv2 Ethernet priority (PCP) / IB Service Level; None = UCX
    default (0). Host comm defaults it to 4. Pair with ``traffic_class``;
    identical on both peers."""


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdQosCtrlPlane:
    """QoS of the LWD control plane (ZMQ links, DSCP-marked sockets)."""

    dscp: Annotated[int, Field(strict=True, ge=0, le=63)] | None = None
    """DSCP mark for control-plane traffic (48 = CS6); None = leave
    sockets unmarked (OS default). Host comm defaults it to 48. Identical
    on both peers."""


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdQoS:
    """Cross-plane QoS policy of the deployment (top-level ``qos`` block).

    With ``data_plane_comm: host`` the planes this block omits fall back to
    the host policy below; device (HCCL) comm keeps them unset.
    """

    data_plane: LwdQosDataPlane | None = None
    ctrl_plane: LwdQosCtrlPlane | None = None


# QoS defaults of the host (RoCE) data plane, applied when the topology omits
# ``qos`` or one of its planes: RoCE QoS is a contract with the switch
# (PFC/ETS steer on DSCP + PCP), so the host plane ships one policy instead of
# leaving each deployment to invent its own. Device (HCCL) comm keeps the
# historical behaviour, where nothing is marked.
_HOST_QOS_TRAFFIC_CLASS = 138  # IB TC byte: DSCP 34 (AF41) << 2 | ECN 2
_HOST_QOS_SL = 4  # RoCEv2 PCP / IB SL
_HOST_QOS_CTRL_DSCP = 48  # CS6


def _host_qos_defaults(qos: LwdQoS | None) -> LwdQoS:
    """Fill every qos plane the host topology left out.

    A plane that is present is kept as written: the operator owns it then,
    so a None field inside it still means "leave it to UCX/the OS".
    """
    data_plane = qos.data_plane if qos is not None else None
    ctrl_plane = qos.ctrl_plane if qos is not None else None
    if data_plane is None:
        data_plane = LwdQosDataPlane(
            traffic_class=_HOST_QOS_TRAFFIC_CLASS, sl=_HOST_QOS_SL
        )
    if ctrl_plane is None:
        ctrl_plane = LwdQosCtrlPlane(dscp=_HOST_QOS_CTRL_DSCP)
    return LwdQoS(data_plane=data_plane, ctrl_plane=ctrl_plane)


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdScramble:
    """Transport obfuscation of the shared deployment.

    The flight seed binds six factors (v4): ``custom_factor`` here plus the
    per-connection ``session_edge`` / ``boot_cloud`` generations and the
    per-flight channel / seqno / num_elements, all derived in-process on
    both peers -- the seed itself never crosses the wire.

    An unset ``custom_factor`` selects the scrambler's built-in default
    constant, so enabling the feature needs no configuration at all; when
    used as a real secret, supply it out of band (mounted file, not git).
    """

    enable: StrictBool = False
    custom_factor: LwdString | None = None


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdFeatures:
    enable_early_recv: StrictBool = False
    scramble: LwdScramble = Field(default_factory=LwdScramble)


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdControlPlaneConfig:
    """Edge-cloud control link tunables, shared by every instance."""

    send_queue_max: Annotated[int, Field(strict=True, ge=1)] = 1000
    """Outbound messages buffered per DP rank before sending reports
    backpressure."""
    hello_retry_interval_s: LwdPositiveSeconds = 5.0
    """Seconds between edge registration attempts until the cloud answers."""
    handshake_timeout_s: LwdPositiveSeconds = 1800.0
    """Seconds an edge waits for its cloud; must cover a full cloud engine
    startup (weights, KV cache, graph capture)."""
    peer_liveness_timeout_s: LwdPositiveSeconds = 15.0
    """Seconds without an authenticated frame before a cloud DP drains one
    dynamic edge. Independent of the long startup handshake timeout; MUST
    stay several multiples of hello_retry_interval_s (the judge counts
    HELLO + business frames, and a healthy peer's HELLO cadence is
    hello_retry_interval_s) -- a value at or below the cadence false-times
    a healthy edge mid-prefill, cascading into drain/revoke churn and the
    data-plane teardown races."""

    @model_validator(mode="after")
    def validate_liveness_window(self) -> "LwdControlPlaneConfig":
        # The default ratio (15 / 5 = 3x) IS the contract: the liveness
        # window must hold several HELLO periods so one slow heartbeat or
        # one long first-token prefill cannot false-time a healthy peer
        # (observed with 5s + >5s prefill: peer timed out mid-request,
        # triggering the revoke loop and the remove-path segfault).
        if self.peer_liveness_timeout_s < 3 * self.hello_retry_interval_s:
            raise ValueError(
                "[LWD] control_plane.peer_liveness_timeout_s="
                f"{self.peer_liveness_timeout_s} is below 3 * "
                f"hello_retry_interval_s={self.hello_retry_interval_s}: the "
                "liveness judge would false-time a healthy edge (HELLO "
                "cadence is hello_retry_interval_s; a first-token prefill "
                "commonly exceeds a single heartbeat period). Raise "
                "peer_liveness_timeout_s or lower hello_retry_interval_s."
            )
        return self


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdObservabilityConfig:
    """Opt-in, alert-only edge-cloud transfer diagnostics."""

    enabled: StrictBool = False
    state_interval_s: LwdPositiveSeconds = 10.0
    hang_timeout_s: LwdPositiveSeconds = 600.0
    peer_state_port_stride: LwdCount = 1000
    peer_state_timeout_s: LwdPositiveSeconds = 2.0
    py_spy_enabled: StrictBool = False
    py_spy_timeout_s: LwdPositiveSeconds = 10.0
    snapshot_directory: LwdString = "/var/log/vllm/lwd-incidents"


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdCoordination:
    """Prefix-cache coordination block, embedded per instance for lwd_cluster."""

    enabled: StrictBool = False
    # Edge-side fields
    placement_only: StrictBool = False
    tenant_key_file: LwdString | None = None
    consumer_id: LwdString | None = None
    source_ip: Annotated[LwdString | None, AfterValidator(_validate_source_ip)] = None
    """Local IP the edge binds its coordination HTTP connections to; the OS
    route decides it when omitted. The edge engine refuses to start when the
    address is not assigned to any local interface."""
    # Cloud-side fields
    listen_host: LwdString = "0.0.0.0"
    probe_poll_budget: Annotated[int, Field(strict=True, gt=0)] = 32
    # Shared
    connect_timeout: Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)] = (
        10.0
    )
    probe_timeout: Annotated[float, Field(strict=True, gt=5.0, allow_inf_nan=False)] = (
        25.0
    )
    enforce_mm_abi_match: StrictBool = True

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_fields(cls, raw: Any) -> Any:
        return _reject_legacy_coordination_fields(raw)


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdDP:
    dp_idx: LwdId
    addr: Annotated[StrictStr, AfterValidator(_address)]
    worker_count: LwdCount = 1
    """Engine/worker processes used for peer-state collection; TP rank count."""
    ranks: tuple[LwdId, ...] = ()
    """Global ranks of this DP. Required when ``data_plane_comm`` is
    ``device``; omitted in host comm, where no global comm domain exists."""
    ctrl_port: LwdPort | None = None
    data_port: LwdPort | None = None
    coord_port: LwdPort | None = None
    coord_url: LwdString | None = None
    """Advertised HTTP coordination endpoint; derived from addr/coord_port
    when omitted. Explicit URLs support DNS, NAT and gateways whose external
    port differs from coord_port; multiple DPs may share a gateway URL."""
    peer_state_port: LwdPort | None = None
    """Base watchdog state port; required on edges for peer collection."""
    gloo_fixport_base: LwdPort | None = None
    """Base of this DP's gloo fixport band, device comm only: the preloaded
    bind shim pins the WORLD group's gloo listeners of this DP's workers
    into ``[base, base + span)`` so the edge-cloud firewall opens just that
    band. Default resolves from the topology — see
    ``LwdTopology.gloo_fixport_of_rank``; must be omitted in host comm."""
    gloo_fixport_span: Annotated[int, Field(strict=True, ge=1, le=65535)] | None = None
    """Size of this DP's gloo fixport band; defaults to this DP's rank
    count (one WORLD listener per worker process)."""

    @model_validator(mode="after")
    def normalize_coord_url(self) -> "LwdDP":
        if self.coord_url is None:
            if self.coord_port is not None:
                host = f"[{self.addr}]" if ":" in self.addr else self.addr
                object.__setattr__(
                    self, "coord_url", f"http://{host}:{self.coord_port}"
                )
        else:
            _validate_coord_url(self.coord_url, self.coord_port)
        return self


def parse_endpoint(value: str, flag: str) -> tuple[str, int]:
    """Return the concrete IP and port from an LWD API endpoint."""
    if not isinstance(value, str):
        raise ValueError(f"[LWD] {flag} requires IP:port")
    host, sep, port = value.rpartition(":")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    elif ":" in host:
        raise ValueError(f"[LWD] {flag}: IPv6 must use [IP]:port")
    if not sep or not port.isascii() or not port.isdecimal():
        raise ValueError(f"[LWD] {flag} requires IP:port")
    if not 1 <= int(port) <= 65535:
        raise ValueError(f"[LWD] {flag}: port must be in [1, 65535]")
    try:
        addr = ip_address(host)
    except ValueError as exc:
        raise ValueError(f"[LWD] {flag}: invalid IP {host!r}") from exc
    if addr.is_unspecified or addr.is_multicast:
        raise ValueError(f"[LWD] {flag}: use a concrete unicast IP")
    return host, int(port)


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdApi:
    """Frontend attach endpoints of one edge instance.

    Exactly one field may be set: ``rpc_port`` on the engine primary that
    accepts non-primary frontends, ``attach`` on the instance whose frontend
    registers with it. Omitting the whole block makes this instance run its
    own independent engine.
    """

    rpc_port: LwdString | None = None
    attach: LwdString | None = None


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdInstance:
    id: LwdId
    dp: Annotated[tuple[LwdDP, ...], Field(min_length=1)]
    coordination: LwdCoordination | None = None
    name: (
        Annotated[StrictStr, Field(pattern=r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\z")]
        | None
    ) = None
    api: LwdApi | None = None
    """Frontend attach endpoints of this instance. ``rpc_port`` makes this
    instance the engine primary that accepts the frontends of the instances
    whose ``attach`` equals that endpoint; ``attach`` sends this instance's
    frontend to that primary instead of launching a second engine. Omitted =
    no attachment, i.e. an independent engine."""
    prefill_context_parallel_size: LwdCount = 1
    """Prefill context parallel size of a cloud instance. Each of its DPs
    lists ``tensor parallel size x prefill_context_parallel_size`` ranks,
    ordered as a ``[pcp, tp]`` grid: the TP ranks of PCP rank 0 first, as in
    the native rank layout. Device comm only; host comm has no topology
    ranks and the cloud's own launch decides. Edge instances run without
    PCP, so they must leave this at 1."""

    @field_validator("dp")
    @classmethod
    def order_dps(cls, dps: tuple[LwdDP, ...]) -> tuple[LwdDP, ...]:
        dps = tuple(sorted(dps, key=lambda dp: dp.dp_idx))
        if [dp.dp_idx for dp in dps] != list(range(len(dps))):
            raise ValueError("[LWD] dp_idx must be unique and contiguous from 0")
        return dps


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdLink:
    edge: LwdId
    cloud: LwdId


@dataclass(frozen=True, order=True)
class LwdConnectionId:
    """Stable identity of one edge -> cloud DP/engine connection."""

    edge_id: int | str
    cloud_id: int | str
    dp_idx: int


@dataclass(frozen=True)
class LwdDPConnection:
    """One explicit instance link expanded at matching DP indices."""

    connection_id: LwdConnectionId
    edge: LwdDP
    cloud: LwdDP

    @property
    def cloud_leader_rank(self) -> int:
        # Device-comm only: host comm has no ranks (see LwdDP.ranks).
        if not self.cloud.ranks:
            raise ValueError(
                "cloud_leader_rank requires data_plane_comm=device "
                "(no ranks in host comm)"
            )
        return self.cloud.ranks[0]


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdGateway:
    """Explicit Edge-to-gateway entrypoint; Cloud selection stays at the gateway."""

    enabled: StrictBool = False
    url: LwdString | None = None
    connect_timeout: LwdPositiveSeconds = 10.0

    @model_validator(mode="after")
    def validate_url(self) -> "LwdGateway":
        if self.url is None:
            return self
        value = self.url
        if any(char.isspace() for char in value):
            raise ValueError("[LWD] gateway URL must not contain whitespace")
        try:
            url = urlsplit(value)
            _ = url.port
        except ValueError as exc:
            raise ValueError(f"[LWD] invalid gateway URL: {exc}") from exc
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or not url.path
            or url.path == "/"
            or url.fragment
            or url.username is not None
        ):
            raise ValueError(
                "[LWD] gateway.url must be a complete HTTP(S) URL "
                "with a non-root path and without credentials or fragments"
            )
        return self


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LwdTopology:
    deployment: LwdDeployment
    feature_ctrl: LwdFeatures
    edges: tuple[LwdInstance, ...] = ()
    clouds: tuple[LwdInstance, ...] = ()
    name: (
        Annotated[StrictStr, Field(pattern=r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\z")]
        | None
    ) = None
    dp: tuple[LwdDP, ...] | None = None
    coordination: LwdCoordination | None = None
    discovery: LwdDiscovery | None = None
    gateway: LwdGateway = Field(default_factory=LwdGateway)
    instance_links: tuple[LwdLink, ...] | None = None
    qos: LwdQoS | None = None
    control_plane: LwdControlPlaneConfig = Field(default_factory=LwdControlPlaneConfig)
    observability: LwdObservabilityConfig = Field(
        default_factory=LwdObservabilityConfig
    )
    digest: str = Field(default="", init=False)
    frontend_digest: str = Field(default="", init=False)

    @classmethod
    def from_file(cls, path: str) -> "LwdTopology":
        try:
            file_bytes = Path(path).read_bytes()
            raw = yaml.load(file_bytes.decode("utf-8"), Loader=_UniqueKeyLoader)
            return cls.from_dict(raw)
        except (OSError, UnicodeError, yaml.YAMLError, ValueError) as exc:
            raise ValueError(f"[LWD] Invalid topology file {path!r}: {exc}") from exc

    @classmethod
    def from_dict(cls, raw: Any) -> "LwdTopology":
        if (
            isinstance(raw, dict)
            and isinstance(raw.get("deployment"), dict)
            and raw["deployment"].get("dynamic_membership") is True
        ):
            inventory = {"edges", "clouds", "instance_links"}.intersection(raw)
            if inventory:
                raise ValueError(
                    "[LWD] dynamic configuration must not contain full inventory: "
                    + ", ".join(sorted(inventory))
                )
            raw = raw | {"edges": [], "clouds": [], "instance_links": []}
        topology = TypeAdapter(cls).validate_python(raw)
        if topology.instance_links is None:
            object.__setattr__(
                topology,
                "instance_links",
                tuple(
                    LwdLink(edge.id, cloud.id)
                    for edge in topology.edges
                    for cloud in topology.clouds
                ),
            )
        topology.validate_layout()
        canonical = asdict(topology)
        canonical.pop("digest", None)
        canonical.pop("frontend_digest", None)
        # A default PCP size keeps the digest of a topology written before the
        # field existed, so an unchanged plan keeps its identity.
        for instance in (*canonical["edges"], *canonical["clouds"]):
            if instance["prefill_context_parallel_size"] == 1:
                del instance["prefill_context_parallel_size"]
        canonical["instance_links"] = sorted(
            canonical["instance_links"],
            key=lambda link: (link["edge"], link["cloud"]),
        )
        object.__setattr__(
            topology, "digest", sha256(_canonical_json(canonical)).hexdigest()[:16]
        )
        frontend = {
            key: value
            for key, value in canonical.items()
            if key not in ("edges", "clouds", "instance_links")
        }
        frontend["deployment"] = {
            key: value
            for key, value in canonical["deployment"].items()
            if key not in ("edges_num", "clouds_num")
        }
        object.__setattr__(
            topology,
            "frontend_digest",
            sha256(_canonical_json(frontend)).hexdigest()[:16],
        )
        return topology

    @property
    def is_host_comm(self) -> bool:
        return self.deployment.data_plane_comm == "host"

    @property
    def is_static_edge_share_plan(self) -> bool:
        """Whether this static layout uses the edge_share plan membership
        runtime. The mode is selected from the existing schema; it has no
        YAML switch of its own."""
        host = self.deployment.data_plane_host
        return (
            self.deployment.scene == "edge_share"
            and not self.deployment.dynamic_membership
            and self.deployment.data_plane_comm == "host"
            and host is not None
            and host.deployment == "in_process"
        )

    @property
    def dynamic_membership(self) -> bool:
        return self.deployment.dynamic_membership

    def local_instance(self, role: str) -> LwdInstance:
        if role not in ("edge", "cloud"):
            raise ValueError("[LWD] role must be 'edge' or 'cloud'")
        if not self.dynamic_membership:
            return self.instance(role, 0)
        assert self.name is not None and self.dp is not None
        return LwdInstance(
            id=0, dp=self.dp, coordination=self.coordination, name=self.name
        )

    @property
    def allows_sparse_instance_ids(self) -> bool:
        """Whether instance IDs are role-unique identities rather than indices."""
        return (
            self.deployment.scene == "lwd_cluster" and self.is_host_comm
        ) or self.is_static_edge_share_plan

    def rpc_port_owner(self, endpoint: str) -> int | None:
        """Edge instance that declares `endpoint` as its `api.rpc_port`."""
        for edge in self.edges:
            if edge.api is not None and edge.api.rpc_port == endpoint:
                return edge.id
        return None

    def engine_primary(self, role: str, identity: int) -> int:
        """Instance that hosts the engine serving this one.

        A shared edge engine exists only in static ``edge_share``: every logical edge
        is a frontend of the one engine whose primary is edge 0. Dynamic
        edge_share and every other scene use independent engines; static
        ``api`` blocks name frontend endpoints without changing engine ownership.
        """
        if role == "edge" and self.deployment.scene == "edge_share":
            return 0
        return identity

    def engine_members(self, role: str, identity: int) -> tuple[int, ...]:
        """Instance ids served by the engine that serves this instance."""
        primary = self.engine_primary(role, identity)
        return tuple(
            instance.id
            for instance in (self.edges if role == "edge" else self.clouds)
            if self.engine_primary(role, instance.id) == primary
        )

    @field_validator("edges", "clouds")
    @classmethod
    def order_instances(
        cls, instances: tuple[LwdInstance, ...]
    ) -> tuple[LwdInstance, ...]:
        return tuple(sorted(instances, key=lambda instance: instance.id))

    @model_validator(mode="after")
    def fill_host_qos(self) -> "LwdTopology":
        """Host comm ships one RoCE QoS policy: fill the planes it left out.

        Runs during validation, so every construction path gets the defaults
        and the digest snapshots the effective policy.
        """
        if self.is_host_comm:
            object.__setattr__(self, "qos", _host_qos_defaults(self.qos))
        return self

    def _validate_instance_ids(self) -> None:
        allow_sparse = self.allows_sparse_instance_ids
        for instances in (self.edges, self.clouds):
            identities = [instance.id for instance in instances]
            if allow_sparse:
                if len(set(identities)) != len(identities):
                    raise ValueError(
                        "[LWD] Instance IDs must be unique within each role"
                    )
            elif identities != list(range(len(instances))):
                raise ValueError(
                    "[LWD] Instance IDs must be unique and contiguous from 0"
                )

    def validate_layout(self) -> None:
        """Validate instance links and placement without initializing communication."""
        if self.dynamic_membership:
            self._validate_dynamic_layout()
            return
        if any(
            value is not None
            for value in (self.name, self.dp, self.coordination, self.discovery)
        ):
            raise ValueError("[LWD] local-only fields require dynamic_membership")
        assert self.instance_links is not None
        self._validate_instance_ids()
        if (self.deployment.edges_num, self.deployment.clouds_num) != (
            len(self.edges),
            len(self.clouds),
        ):
            raise ValueError(
                "[LWD] deployment instance counts do not match edges/clouds"
            )
        if len(set(self.instance_links)) != len(self.instance_links):
            raise ValueError("[LWD] duplicate instance link")
        edge_ids = {instance.id for instance in self.edges}
        cloud_ids = {instance.id for instance in self.clouds}
        if any(
            link.edge not in edge_ids or link.cloud not in cloud_ids
            for link in self.instance_links
        ):
            raise ValueError("[LWD] instance_links: unknown edge/cloud instance")
        for instances, cloud in ((self.edges, False), (self.clouds, True)):
            if any(
                (dp.ctrl_port is not None) != cloud for i in instances for dp in i.dp
            ):
                raise ValueError(
                    "[LWD] ctrl_port is required on clouds and omitted on edges"
                )
        self._validate_scene()
        self._validate_static_edge_share_plan()
        self._validate_coordination()
        self._validate_gateway()
        self._validate_api()
        if len({len(instance.dp) for instance in (*self.edges, *self.clouds)}) != 1:
            raise ValueError(
                "[LWD] Instances must have matching DP indices and the same DP count"
            )
        if self.is_host_comm:
            self._validate_host_layout()
        else:
            self._validate_ranks()
        self._validate_control_ports()
        self._validate_gloo_fixport()

    def _validate_static_edge_share_plan(self) -> None:
        if not self.is_static_edge_share_plan:
            return
        if not any(edge.id == 0 for edge in self.edges):
            raise ValueError("[LWD] static edge_share plan requires the primary edge 0")
        if any(edge.id >= LWD_API_MAX_FRONTENDS for edge in self.edges):
            raise ValueError(
                "[LWD] static edge_share plan edge ids must be below "
                f"LWD_API_MAX_FRONTENDS={LWD_API_MAX_FRONTENDS}"
            )
        for cloud in self.clouds:
            coordination = cloud.coordination
            if coordination is None or not coordination.enabled:
                raise ValueError(
                    "[LWD] static edge_share plan requires enabled coordination "
                    f"on cloud {cloud.id}"
                )
            for dp in cloud.dp:
                if dp.coord_port is None:
                    raise ValueError(
                        "[LWD] static edge_share host in_process requires "
                        f"coord_port on cloud {cloud.id} dp {dp.dp_idx}"
                    )

    def _validate_dynamic_layout(self) -> None:
        if self.deployment.edges_num or self.deployment.clouds_num:
            raise ValueError("[LWD] dynamic deployment instance counts must be omitted")
        if self.name is None or self.dp is None:
            raise ValueError("[LWD] dynamic deployment requires name and dp")
        if len(self.dp) < 1:
            raise ValueError("[LWD] dp must contain at least 1 item")
        if [dp.dp_idx for dp in self.dp] != list(range(len(self.dp))):
            raise ValueError("[LWD] dp_idx must be contiguous from zero")
        if (
            any(dp.ranks for dp in self.dp)
            or self.deployment.hccl_world_size is not None
        ):
            raise ValueError("[LWD] dynamic host deployment has no ranks")
        cloud = any(
            dp.ctrl_port is not None
            or dp.data_port is not None
            or dp.coord_port is not None
            for dp in self.dp
        )
        if cloud and self.discovery is not None:
            raise ValueError("[LWD] cloud must not configure discovery")
        if cloud and (self.coordination is None or not self.coordination.enabled):
            raise ValueError(
                "[LWD] dynamic cloud requires enabled coordination for discovery"
            )
        if not cloud and self.discovery is None:
            raise ValueError("[LWD] dynamic edge requires discovery")
        if not cloud and (len(self.dp) != 1 or self.dp[0].dp_idx != 0):
            raise ValueError("[LWD] dynamic edge must configure only local DP0")
        if cloud and self.gateway.url is not None:
            raise ValueError("[LWD] gateway.url is configured only on the edge")
        if not cloud and self.gateway.enabled and self.gateway.url is None:
            raise ValueError("[LWD] enabled gateway requires a URL")
        if (
            not cloud
            and self.gateway.enabled
            and (self.coordination is None or not self.coordination.enabled)
        ):
            raise ValueError("[LWD] dynamic gateway requires local coordination")
        for dp in self.dp:
            if cloud and None in (dp.ctrl_port, dp.data_port, dp.coord_port):
                raise ValueError("[LWD] dynamic cloud DP needs ctrl/data/coord ports")
            if not cloud and any(
                port is not None for port in (dp.ctrl_port, dp.data_port, dp.coord_port)
            ):
                raise ValueError("[LWD] dynamic edge DP must not listen")
        if cloud:
            listeners = [
                (dp.addr, port)
                for dp in self.dp
                for port in (dp.ctrl_port, dp.data_port, dp.coord_port)
            ]
            if len(set(listeners)) != len(listeners):
                raise ValueError("[LWD] dynamic cloud listener ports must be unique")

    def _validate_host_layout(self) -> None:
        """Layout rules of data_plane_comm=host (no global comm domain).

        Ranks are meaningless and must be omitted everywhere; the cloud
        is the only listener (one shared listener per cloud DP, edges
        connect out), so data_port is cloud-only.
        """
        for instance in (*self.edges, *self.clouds):
            if any(dp.ranks for dp in instance.dp):
                raise ValueError(
                    "[LWD] ranks must be omitted when "
                    "data_plane_comm=host (no global comm domain; "
                    "links are established from addr/data_port)"
                )
            if instance.prefill_context_parallel_size != 1:
                raise ValueError(
                    "[LWD] prefill_context_parallel_size needs topology ranks: "
                    "omit it when data_plane_comm=host, the cloud's own "
                    "launch sets its prefill context parallel size"
                )
        if self.deployment.hccl_world_size is not None:
            raise ValueError(
                "[LWD] hccl_world_size must be omitted when "
                "data_plane_comm=host (the edge and cloud are "
                "separate worlds; their sizes come from their own "
                "launches)"
            )
        for instance in self.edges:
            if any(dp.data_port is not None for dp in instance.dp):
                raise ValueError(
                    "[LWD] data_port is cloud-only (edges connect out and never listen)"
                )
        by_addr: dict[str, list[int]] = {}
        for instance in self.clouds:
            for dp in instance.dp:
                if dp.data_port is None:
                    raise ValueError(
                        "[LWD] data_port is required on every cloud DP "
                        "when data_plane_comm=host (ctrl_port is "
                        "control-plane only)"
                    )
                by_addr.setdefault(dp.addr, []).append(dp.data_port)
        for addr, ports in by_addr.items():
            if len(ports) != len(set(ports)):
                raise ValueError(f"[LWD] duplicate data_port on {addr}")

    def _validate_coordination(self) -> None:
        """Require a complete advertised endpoint on every coordinated cloud DP."""
        assert self.instance_links is not None
        for cloud in self.clouds:
            if cloud.coordination is not None and cloud.coordination.enabled:
                for dp in cloud.dp:
                    if dp.coord_port is None or dp.coord_url is None:
                        raise ValueError(
                            "[LWD] enabled cloud coordination requires "
                            "coord_port on every DP"
                        )
        for edge in self.edges:
            if edge.coordination is None or not edge.coordination.enabled:
                continue
            linked_clouds = (
                self.instance("cloud", link.cloud)
                for link in self.instance_links
                if link.edge == edge.id
            )
            if any(
                dp.coord_port is None or dp.coord_url is None
                for cloud in linked_clouds
                for dp in cloud.dp
            ):
                raise ValueError(
                    "[LWD] enabled edge coordination requires coord_port "
                    "on every linked cloud DP"
                )

    def _validate_gateway(self) -> None:
        if not self.gateway.enabled:
            return
        if self.gateway.url is None:
            raise ValueError("[LWD] enabled gateway requires a URL")
        for instance in (*self.edges, *self.clouds):
            coordination = instance.coordination
            if coordination is None or not coordination.enabled:
                raise ValueError(
                    "[LWD] enabled gateway requires enabled coordination "
                    "on every Edge and Cloud instance"
                )

    def _validate_ranks(self) -> None:
        if self.deployment.data_plane_host is not None:
            raise ValueError(
                "[LWD] data_plane_host is host-comm-only and must be "
                "omitted when data_plane_comm=device"
            )
        if self.deployment.hccl_world_size is None:
            raise ValueError(
                "[LWD] hccl_world_size is required when "
                "data_plane_comm=device (the edge and cloud share one world)"
            )
        for instance in (*self.edges, *self.clouds):
            for dp in instance.dp:
                if not dp.ranks:
                    raise ValueError(
                        "[LWD] ranks are required on every DP when "
                        "data_plane_comm=device"
                    )
        for edge in self.edges:
            if len({(dp.addr, dp.ranks) for dp in edge.dp}) != 1:
                raise ValueError(
                    "[LWD] Edge DPs must share their instance's ranks/address"
                )
            if edge.prefill_context_parallel_size != 1:
                raise ValueError(
                    "[LWD] prefill_context_parallel_size applies to cloud "
                    "instances only: the edge embeds the prompt and has no "
                    "sequence attention to split"
                )
        for cloud in self.clouds:
            if len({len(dp.ranks) for dp in cloud.dp}) != 1:
                raise ValueError(
                    "[LWD] Cloud instance must split its ranks equally among DPs"
                )
            pcp_size = cloud.prefill_context_parallel_size
            if len(cloud.dp[0].ranks) % pcp_size:
                raise ValueError(
                    "[LWD] ranks per DP of a cloud instance must be a multiple "
                    f"of prefill_context_parallel_size {pcp_size}"
                )
        # Edge DPs reuse an allocation; edge_share also reuses it across instances.
        edges = self.edges
        if self.deployment.scene == "edge_share":
            if len({(edge.dp[0].addr, edge.dp[0].ranks) for edge in edges}) != 1:
                raise ValueError(
                    "[LWD] edge_share instances must share edge ranks/address"
                )
            edges = edges[:1]
        allocations = [edge.dp[0] for edge in edges]
        allocations.extend(dp for cloud in self.clouds for dp in cloud.dp)
        ranks: set[int] = set()
        for dp in allocations:
            if len(set(dp.ranks)) != len(dp.ranks) or ranks.intersection(dp.ranks):
                raise ValueError(
                    "[LWD] Separate allocations require distinct ranks; "
                    "duplicate or overlapping ranks"
                )
            ranks.update(dp.ranks)
        world_size = self.deployment.hccl_world_size
        assert world_size is not None  # checked above
        if ranks != set(range(world_size)):
            raise ValueError(
                "[LWD] Unique ranks must cover [0, hccl_world_size) without gaps"
            )

    def _validate_control_ports(self) -> None:
        # Every cloud DP binds its ctrl_port on all interfaces, so two DPs on
        # the same address must not share a port. Ports may repeat across
        # addresses (their namespaces are independent), which also covers
        # edge_share clouds hosted on distinct machines.
        dps = [dp for cloud in self.clouds for dp in cloud.dp]
        if len({(dp.addr, dp.ctrl_port) for dp in dps}) != len(dps):
            raise ValueError(
                "[LWD] Cloud DPs on the same address must use "
                "different ctrl_port values"
            )
        if self.deployment.scene == "edge_share":
            for cloud_dps in zip(*(cloud.dp for cloud in self.clouds)):
                if (
                    len({dp.addr for dp in cloud_dps}) == len(cloud_dps)
                    and len({dp.ctrl_port for dp in cloud_dps}) != 1
                ):
                    raise ValueError(
                        "[LWD] edge_share clouds on distinct addresses must use "
                        "the same ctrl_port per DP"
                    )
        coord_ports = [
            (dp.addr, dp.coord_port) for dp in dps if dp.coord_port is not None
        ]
        if len(set(coord_ports)) != len(coord_ports):
            raise ValueError(
                "[LWD] Cloud DPs on the same address must use "
                "different coord_port values"
            )
        listeners = {
            (dp.addr, port): f"{kind}_port"
            for dp in dps
            for kind, port in (("ctrl", dp.ctrl_port), ("data", dp.data_port))
            if port is not None
        }
        for dp in dps:
            if dp.coord_port is None:
                continue
            conflict = listeners.get((dp.addr, dp.coord_port))
            if conflict is not None:
                raise ValueError(
                    f"[LWD] coord_port conflicts with {conflict} on {dp.addr}"
                )

    def _validate_gloo_fixport(self) -> None:
        """Gloo fixport fields exist only in device comm and must fit the DP.

        Host comm has no cross-side gloo world to pin, so the fields are
        rejected there instead of being silently ignored. In device comm an
        explicit span below the DP's rank count can never hold its WORLD
        listeners and fails here rather than at bind time.
        """
        dps = [dp for instance in (*self.edges, *self.clouds) for dp in instance.dp]
        if self.is_host_comm and any(
            dp.gloo_fixport_base is not None or dp.gloo_fixport_span is not None
            for dp in dps
        ):
            raise ValueError(
                "[LWD] gloo_fixport_base/span are device-comm-only (host comm "
                "has no shared gloo world to pin); omit them"
            )
        for dp in dps:
            if dp.gloo_fixport_span is not None and dp.gloo_fixport_span < len(
                dp.ranks
            ):
                raise ValueError(
                    f"[LWD] gloo_fixport_span {dp.gloo_fixport_span} is below the "
                    f"rank count {len(dp.ranks)} of its DP: the band cannot hold "
                    "that DP's WORLD listeners"
                )
        # Edge DPs that reuse an allocation represent one WORLD listener set.
        # Their settings must agree because only one band is derived for them.
        edge_allocations: dict[tuple[str, tuple[int, ...]], list[LwdDP]] = {}
        for edge in self.edges:
            for dp in edge.dp:
                edge_allocations.setdefault((dp.addr, dp.ranks), []).append(dp)
        for (addr, ranks), shared_dps in edge_allocations.items():
            configs = {
                (dp.gloo_fixport_base, dp.gloo_fixport_span) for dp in shared_dps
            }
            if len(configs) > 1:
                raise ValueError(
                    "[LWD] Edge DPs sharing address and ranks must use identical "
                    "gloo_fixport_base/span values; "
                    f"addr={addr}, ranks={list(ranks)}"
                )

    def _validate_api(self) -> None:
        """Validate static frontend attach endpoints declared in ``edges[].api``.

        A shared edge engine exists only in static ``edge_share``, so ``rpc_port``
        and ``attach`` are rejected outright in every other scene on both
        data planes. Within ``edge_share`` the block is edge-only, has exactly
        one field, one owner per endpoint, and every ``attach`` must resolve
        to a declared ``rpc_port``.
        """
        if any(cloud.api is not None for cloud in self.clouds):
            raise ValueError("[LWD] api applies to edge instances only")
        declaring = [edge for edge in self.edges if edge.api is not None]
        if not declaring:
            return
        if self.deployment.scene != "edge_share":
            raise ValueError(
                "[LWD] edges[].api (rpc_port/attach) is only valid for "
                f"scene=edge_share; got scene={self.deployment.scene!r}"
            )
        owners: dict[str, int] = {}
        for edge in declaring:
            api = edge.api
            assert api is not None
            if (api.rpc_port is None) == (api.attach is None):
                raise ValueError(
                    f"[LWD] edge {edge.id} api needs exactly one of rpc_port or attach"
                )
            if api.rpc_port is not None:
                host, _ = parse_endpoint(api.rpc_port, f"edge {edge.id} api.rpc_port")
                if host != edge.dp[0].addr:
                    raise ValueError(
                        f"[LWD] edge {edge.id} api.rpc_port must use its own "
                        f"address {edge.dp[0].addr}"
                    )
                if api.rpc_port in owners:
                    raise ValueError(
                        f"[LWD] api.rpc_port {api.rpc_port} is declared by "
                        f"both edge {owners[api.rpc_port]} and edge {edge.id}"
                    )
                if edge.id != 0:
                    raise ValueError(
                        "[LWD] api.rpc_port must be declared by edge 0, the "
                        "primary of the shared edge_share engine"
                    )
                owners[api.rpc_port] = edge.id
        for edge in declaring:
            api = edge.api
            assert api is not None
            if api.attach is not None:
                if edge.id == 0:
                    raise ValueError(
                        "[LWD] edge 0 cannot declare api.attach; as the shared "
                        "engine primary it must declare api.rpc_port"
                    )
                parse_endpoint(api.attach, f"edge {edge.id} api.attach")
                if api.attach not in owners:
                    raise ValueError(
                        f"[LWD] edge {edge.id} attaches to {api.attach}, "
                        "which no edge declares as api.rpc_port"
                    )

    def _validate_scene(self) -> None:
        """Validate logical instance shape, independently of physical host count."""
        assert self.instance_links is not None
        scene = self.deployment.scene
        edge_count, cloud_count = len(self.edges), len(self.clouds)
        if scene == "edge_share":
            # A single pair is the degenerate form of the shared-edge
            # pipeline: it runs the attach frontend machinery and the
            # client_index-based request routing exactly like the N-pair
            # form, so a deployment can verify the whole pipeline with one
            # instance and grow by extending the plan. The equal-count
            # clause below is the actual edge_share invariant; the count
            # itself is not, and every consumer is count-generic.
            if edge_count != cloud_count:
                raise ValueError(
                    "[LWD] edge_share requires equal edge/cloud instance IDs"
                )
            if (
                len(self.instance_links) != edge_count
                or len({link.edge for link in self.instance_links}) != edge_count
                or len({link.cloud for link in self.instance_links}) != cloud_count
            ):
                raise ValueError("[LWD] edge_share requires one-to-one instance links")
        else:
            # lwd_cluster is the one full-mesh family: the shape is derived
            # from the instance lists, not constrained by the scene label.
            if set(self.instance_links) != {
                LwdLink(edge.id, cloud.id)
                for edge in self.edges
                for cloud in self.clouds
            }:
                raise ValueError(
                    "[LWD] Scene requires full-mesh instance_links; "
                    "missing pair or isolated instance"
                )
            # Coordination may be enabled explicitly in every scene;
            # multi-connection topologies require it for every instance.
            if edge_count > 1 or cloud_count > 1:
                for edge in self.edges:
                    if edge.coordination is None or not edge.coordination.enabled:
                        raise ValueError(
                            "[LWD] Topologies with multiple edge or cloud "
                            "instances require each edge instance to have "
                            "an enabled coordination block"
                        )
                for cloud in self.clouds:
                    if cloud.coordination is None or not cloud.coordination.enabled:
                        raise ValueError(
                            "[LWD] Topologies with multiple edge or cloud "
                            "instances require each cloud instance to have "
                            "an enabled coordination block"
                        )

    def connections(self, role: str, instance_id: int) -> tuple[LwdDPConnection, ...]:
        """Describe every DP connection for an instance without opening sockets."""
        assert self.instance_links is not None
        self.instance(role, instance_id)
        result = []
        for link in self.instance_links:
            local_id = link.edge if role == "edge" else link.cloud
            if local_id != instance_id:
                continue
            edge = self.instance("edge", link.edge)
            cloud = self.instance("cloud", link.cloud)
            for edge_dp, cloud_dp in zip(edge.dp, cloud.dp):
                result.append(
                    LwdDPConnection(
                        LwdConnectionId(link.edge, link.cloud, edge_dp.dp_idx),
                        edge_dp,
                        cloud_dp,
                    )
                )
        return tuple(result)

    def instance(self, role: str, instance_id: int) -> LwdInstance:
        if role not in ("edge", "cloud"):
            raise ValueError("[LWD] role must be 'edge' or 'cloud'")
        if self.dynamic_membership:
            if instance_id != 0:
                raise ValueError(
                    f"[LWD] Instance not found: role={role}, instance_id={instance_id}"
                )
            return self.local_instance(role)
        instances = self.edges if role == "edge" else self.clouds
        for instance in instances:
            if instance.id == instance_id:
                return instance
        raise ValueError(
            f"[LWD] Instance not found: role={role}, instance_id={instance_id}"
        )

    def gloo_fixport_of_rank(self, rank: int) -> tuple[int, int] | None:
        """(base, span) of the gloo fixport band owning ``rank``.

        Device comm only; host comm returns None (no shared gloo world, the
        preloaded shim stays fully bypassed). Edge DPs reuse ranks within an
        instance, and edge_share reuses them across instances; these shared
        allocations appear once, using the primary edge's first DP. ``span``
        defaults to the DP's rank count; ``base`` defaults to
        ``LWD_GLOO_FIXPORT_BASE_DEFAULT`` plus the resolved spans of every
        independent allocation ahead of it among those sharing its address,
        ordered by (instance id, edge before cloud, dp_idx). DPs on distinct
        addresses reuse the default base (independent kernel port spaces). An
        explicit yaml value overrides its default; note that explicit bases
        are the operator's own overlap responsibility.
        """
        if self.is_host_comm:
            return None
        # Mirror _validate_ranks: one entry per independent edge allocation,
        # then every cloud DP. Use the same table for lookup and band offsets.
        edges = self.edges[:1] if self.deployment.scene == "edge_share" else self.edges
        entries: list[tuple[int, int, int, LwdDP]] = [
            (edge.id, 0, edge.dp[0].dp_idx, edge.dp[0]) for edge in edges
        ]
        entries.extend(
            (cloud.id, 1, dp.dp_idx, dp) for cloud in self.clouds for dp in cloud.dp
        )
        mine = [entry for entry in entries if rank in entry[3].ranks]
        if len(mine) != 1:
            raise ValueError(
                f"[LWD] rank {rank} maps to {len(mine)} independent allocations; "
                "expected exactly one"
            )
        my_dp = mine[0][3]
        span = my_dp.gloo_fixport_span
        if span is None:
            span = len(my_dp.ranks)
        if my_dp.gloo_fixport_base is not None:
            return my_dp.gloo_fixport_base, span
        same_addr = sorted(
            (entry for entry in entries if entry[3].addr == my_dp.addr),
            key=lambda entry: (entry[0], entry[1], entry[2]),
        )
        offset = 0
        for entry in same_addr:
            if entry[3] is my_dp:
                break
            entry_span = entry[3].gloo_fixport_span
            offset += entry_span if entry_span is not None else len(entry[3].ranks)
        return LWD_GLOO_FIXPORT_BASE_DEFAULT + offset, span


# --------------------------------------------------------------------- #
# Runtime topology update (host-comm edge_share elastic scale-out)       #
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class LwdTopologyIncrement:
    """A validated pure-addition update for a running Host engine.

    ``new_connections`` are everything Phase B/C must build. The startup
    topology remains the diff baseline; ``new_topology`` is only candidate
    data carried with this increment and never advances that baseline. An
    empty ``new_connections`` is a no-op (the file was touched but its
    semantics did not change)."""

    new_edge_ids: tuple[int, ...]
    new_cloud_ids: tuple[int, ...]
    new_connections: tuple[LwdDPConnection, ...]
    new_topology: LwdTopology


@dataclass(frozen=True)
class LwdTopologyUpdateRejected:
    """A runtime topology update that violates the increment contract.

    ``reason`` names the broken rule and the exact field. The engine keeps
    serving on its realized snapshot; the verdict is deterministic, so
    re-reading the same file yields the same result."""

    reason: str


@dataclass(frozen=True)
class LwdStaticEdgeSharePlanUpdate:
    """A validated update between two live static edge_share plans.

    Pair additions and removals may coexist. An ID present in both plans is
    an existing instance and must stay byte-identical; an ID removed here is
    free for a later revision, but not for this one.
    """

    added_links: tuple[LwdLink, ...]
    removed_links: tuple[LwdLink, ...]
    new_topology: LwdTopology


def _first_change(path: str, old: Any, new: Any) -> str | None:
    """Deepest differing field of two ``asdict`` trees, as ``path: a -> b``."""
    if old == new:
        return None
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            if key not in old:
                return f"{path}.{key}: <absent> -> {new[key]!r}"
            if key not in new:
                return f"{path}.{key}: {old[key]!r} -> <absent>"
            if old[key] != new[key]:
                return _first_change(f"{path}.{key}", old[key], new[key])
        return None
    if isinstance(old, (list, tuple)) and isinstance(new, (list, tuple)):
        if len(old) != len(new):
            return f"{path}: {len(old)} -> {len(new)} entries"
        for index, (old_item, new_item) in enumerate(zip(old, new)):
            if old_item != new_item:
                return _first_change(f"{path}[{index}]", old_item, new_item)
        return None
    return f"{path}: {old!r} -> {new!r}"


def _frozen_blocks(topology: LwdTopology) -> dict[str, Any]:
    """Global blocks an increment must not touch: deployment (minus the
    instance-count declarations, which follow the added instances),
    feature_ctrl and control_plane. ``qos`` is exempt by deployment
    guarantee, not by code (2026-11-18 review decision)."""
    deployment = asdict(topology.deployment)
    deployment.pop("edges_num")
    deployment.pop("clouds_num")
    return {
        "deployment": deployment,
        "feature_ctrl": asdict(topology.feature_ctrl),
        "control_plane": asdict(topology.control_plane),
    }


def _relaxed_edge_snapshot(
    snapshot: dict[str, Any], added_clouds: set[int]
) -> dict[str, Any]:
    """R2 no-op on this schema: an existing EDGE never needs an edit when
    clouds are added, because a new cloud's coordination URL lives in the
    cloud's own instance block (``LwdDP.coord_url``), not in the edge's
    coordination. The old-branch exemption (growing an edge's
    ``coordination.control_url_map``) targeted a field this schema retired
    — ``LwdCoordination.reject_legacy_fields`` rejects it outright — so R2
    stays a strict byte-identical comparison and this helper documents why
    no exemption is needed here."""
    return snapshot


def diff_topology(
    old: LwdTopology, new: LwdTopology
) -> LwdTopologyIncrement | LwdTopologyUpdateRejected:
    """Validate a runtime topology update as a pure addition (v1 contract).

    Preconditions: both topologies come from ``from_dict``, so the full
    layout validation (scene shape, port uniqueness, count consistency,
    scene-specific instance ids, link completeness) already ran. The rules, in
    order:

    * R0 the scene stays the same: ``edge_share`` (the single structural
      exception) adds whole edge/cloud pairs; ``lwd_cluster`` (the one
      full-mesh family) adds either role, so only a scene flip is a plan
      change;
    * R1 global blocks are frozen (see ``_frozen_blocks``): they size the
      realized pools (``up_buffer_size``), seed channel scrambling and
      configure the control plane — none can be applied retroactively;
    * R2 every realized instance survives byte-identical, dp list and
      coordination block included — which also pins every realized
      connection and rules out shrink (scale-in keeps its existing
      kill + liveness semantics). No exemption is needed on this
      schema: a new cloud's coordination URL lives in the cloud's own
      ``LwdDP.coord_url`` block, so adding a cloud requires no edit to
      any existing instance (the old-branch ``control_url_map``
      exemption targeted a field this schema retired);
    * R3 links are addition-only: a swap of realized links is a change;
    * R4 the addition shape is the family's: edge_share adds whole
      instance pairs and a new link may not cross old and new instances
      (one-to-one); the full-mesh family adds either role and the layout
      validation (full-mesh completeness) already pins the link set, so no
      shape-specific check is needed.

    Existing instance ids cannot be removed or changed. Host-comm
    ``lwd_cluster`` additions may use any unused non-negative ids; other
    layouts retain their contiguous-id contract."""
    if old.digest == new.digest:
        return LwdTopologyIncrement((), (), (), new)
    if old.deployment.scene != new.deployment.scene:
        return LwdTopologyUpdateRejected(
            f"scene changed: {old.deployment.scene} -> "
            f"{new.deployment.scene}; restart the engine to change "
            "its plan"
        )
    frozen_old = _frozen_blocks(old)
    frozen_new = _frozen_blocks(new)
    for name, old_block in frozen_old.items():
        change = _first_change(name, old_block, frozen_new[name])
        if change is not None:
            return LwdTopologyUpdateRejected(f"global block changed: {change}")
    old_edges = {instance.id for instance in old.edges}
    old_clouds = {instance.id for instance in old.clouds}
    added_clouds = {instance.id for instance in new.clouds} - old_clouds
    for role, old_instances, new_instances in (
        ("edge", old.edges, new.edges),
        ("cloud", old.clouds, new.clouds),
    ):
        new_by_id = {instance.id: instance for instance in new_instances}
        for instance in old_instances:
            fresh = new_by_id.get(instance.id)
            if fresh is None:
                return LwdTopologyUpdateRejected(
                    f"instance removed: {role} {instance.id} (shrink is not "
                    "supported; scale-in keeps the kill + liveness semantics)"
                )
            fresh_snapshot = (
                _relaxed_edge_snapshot(asdict(fresh), added_clouds)
                if role == "edge"
                else asdict(fresh)
            )
            change = _first_change(
                f"{role} {instance.id}", asdict(instance), fresh_snapshot
            )
            if change is not None:
                return LwdTopologyUpdateRejected(
                    f"existing instance modified: {change}"
                )
    assert old.instance_links is not None
    assert new.instance_links is not None
    old_links = set(old.instance_links)
    new_links = set(new.instance_links)

    def link_key(link: LwdLink) -> tuple[int, int]:
        return (link.edge, link.cloud)

    if old_links - new_links:
        removed = sorted(old_links - new_links, key=link_key)[0]
        return LwdTopologyUpdateRejected(
            f"link removed: edge {removed.edge} - cloud {removed.cloud}"
        )
    added_links = sorted(new_links - old_links, key=link_key)
    new_edge_ids = tuple(sorted({instance.id for instance in new.edges} - old_edges))
    new_cloud_ids = tuple(sorted({instance.id for instance in new.clouds} - old_clouds))
    if old.deployment.scene == "edge_share":
        for link in added_links:
            if (link.edge in old_edges) != (link.cloud in old_clouds):
                return LwdTopologyUpdateRejected(
                    f"new link crosses old and new instances: "
                    f"edge {link.edge} - cloud {link.cloud}"
                )
        if len(new_edge_ids) != len(new_cloud_ids):
            return LwdTopologyUpdateRejected(
                f"additions must be instance pairs: {len(new_edge_ids)} "
                f"edge(s) vs {len(new_cloud_ids)} cloud(s)"
            )
    # The full-mesh family (lwd_cluster) needs no shape-specific check:
    # layout validation already enforces that every new edge links every
    # cloud and every new cloud is linked from every edge.
    connections: list[LwdDPConnection] = []
    for link in added_links:
        # Filter by the link's cloud: in the full-mesh family a new cloud
        # means existing edges gain a connection to it, and `connections(
        # "edge", edge)` returns ALL of that edge's pairs — only the one to
        # this link's cloud is new. In edge_share the filter is a no-op (a
        # new edge's every connection is new).
        edge_conns = new.connections("edge", link.edge)
        connections.extend(
            conn for conn in edge_conns if conn.connection_id.cloud_id == link.cloud
        )
    return LwdTopologyIncrement(new_edge_ids, new_cloud_ids, tuple(connections), new)


def _static_edge_share_plan_globals(topology: LwdTopology) -> dict[str, Any]:
    """Global blocks frozen while the static edge_share plan changes."""
    canonical = asdict(topology)
    for field in (
        "edges",
        "clouds",
        "instance_links",
        "digest",
        "frontend_digest",
    ):
        canonical.pop(field, None)
    deployment = canonical["deployment"]
    deployment.pop("edges_num")
    deployment.pop("clouds_num")
    return canonical


def diff_static_edge_share_plan(
    old: LwdTopology, new: LwdTopology
) -> LwdStaticEdgeSharePlanUpdate | LwdTopologyUpdateRejected:
    """Validate a static edge_share plan revision.

    Pairs may be added or removed, and additions may reuse IDs freed by an
    earlier accepted revision. Within one revision a removed ID is absent
    from the new plan by definition; re-adding it would look like modifying
    an existing instance and is rejected. Removed and added pairs may
    coexist as long as their identities differ.
    """
    if not old.is_static_edge_share_plan or not new.is_static_edge_share_plan:
        return LwdTopologyUpdateRejected(
            "plan membership requires static edge_share host in_process"
        )
    if old.digest == new.digest:
        return LwdStaticEdgeSharePlanUpdate((), (), new)
    old_globals = _static_edge_share_plan_globals(old)
    new_globals = _static_edge_share_plan_globals(new)
    for name, old_block in old_globals.items():
        change = _first_change(name, old_block, new_globals[name])
        if change is not None:
            return LwdTopologyUpdateRejected(f"global block changed: {change}")

    old_edges = {instance.id: instance for instance in old.edges}
    old_clouds = {instance.id: instance for instance in old.clouds}
    new_edges = {instance.id: instance for instance in new.edges}
    new_clouds = {instance.id: instance for instance in new.clouds}
    if 0 not in old_edges or 0 not in new_edges:
        return LwdTopologyUpdateRejected("edge 0 cannot be removed")
    for role, old_instances, new_instances in (
        ("edge", old_edges, new_edges),
        ("cloud", old_clouds, new_clouds),
    ):
        for identity, instance in old_instances.items():
            fresh = new_instances.get(identity)
            if fresh is None:
                continue
            change = _first_change(
                f"{role} {identity}", asdict(instance), asdict(fresh)
            )
            if change is not None:
                return LwdTopologyUpdateRejected(
                    f"existing instance modified: {change}"
                )

    assert old.instance_links is not None
    assert new.instance_links is not None
    old_links = set(old.instance_links)
    new_links = set(new.instance_links)
    old_edge_ids = set(old_edges)
    old_cloud_ids = set(old_clouds)
    new_edge_ids = set(new_edges)
    new_cloud_ids = set(new_clouds)
    surviving_old_links = {
        link
        for link in old_links
        if link.edge in new_edge_ids and link.cloud in new_cloud_ids
    }
    if surviving_old_links - new_links:
        link = sorted(
            surviving_old_links - new_links, key=lambda item: (item.edge, item.cloud)
        )[0]
        return LwdTopologyUpdateRejected(
            f"existing link removed: edge {link.edge} - cloud {link.cloud}"
        )
    reused_old_links = {
        link
        for link in new_links
        if link.edge in old_edge_ids and link.cloud in old_cloud_ids
    } - old_links
    if reused_old_links:
        link = sorted(reused_old_links, key=lambda item: (item.edge, item.cloud))[0]
        return LwdTopologyUpdateRejected(
            f"new link reuses existing instances: edge {link.edge} - cloud {link.cloud}"
        )

    removed_edges = old_edge_ids - new_edge_ids
    removed_clouds = old_cloud_ids - new_cloud_ids
    removed_links = old_links - new_links
    old_edge_to_cloud = {link.edge: link.cloud for link in old_links}
    old_cloud_to_edge = {link.cloud: link.edge for link in old_links}
    for edge_id in sorted(removed_edges):
        cloud_id = old_edge_to_cloud.get(edge_id)
        if cloud_id not in removed_clouds:
            return LwdTopologyUpdateRejected(
                "removed pair must delete both edge and cloud: "
                f"edge {edge_id} - cloud {cloud_id}"
            )
    for cloud_id in sorted(removed_clouds):
        edge_id = old_cloud_to_edge.get(cloud_id)
        if edge_id not in removed_edges:
            return LwdTopologyUpdateRejected(
                "removed pair must delete both edge and cloud: "
                f"edge {edge_id} - cloud {cloud_id}"
            )
    if len(removed_edges) != len(removed_links):
        return LwdTopologyUpdateRejected(
            "removed pair count does not match removed links"
        )

    added_links = new_links - old_links
    added_edges = new_edge_ids - old_edge_ids
    added_clouds = new_cloud_ids - old_cloud_ids
    if len(added_edges) != len(added_clouds):
        return LwdTopologyUpdateRejected(
            f"additions must be instance pairs: {len(added_edges)} edge(s) "
            f"vs {len(added_clouds)} cloud(s)"
        )
    for link in sorted(added_links, key=lambda item: (item.edge, item.cloud)):
        if link.edge not in added_edges or link.cloud not in added_clouds:
            return LwdTopologyUpdateRejected(
                "new link must connect a new edge and a new cloud: "
                f"edge {link.edge} - cloud {link.cloud}"
            )
    if {link.edge for link in added_links} != added_edges or {
        link.cloud for link in added_links
    } != added_clouds:
        return LwdTopologyUpdateRejected(
            "new instances must each have exactly one added link"
        )
    return LwdStaticEdgeSharePlanUpdate(
        tuple(sorted(added_links, key=lambda item: (item.edge, item.cloud))),
        tuple(sorted(removed_links, key=lambda item: (item.edge, item.cloud))),
        new,
    )
