# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wire-independent protocol objects for LWD dynamic membership."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from ipaddress import ip_address
from typing import Any, ClassVar

import regex as re

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 256:
        raise ValueError(f"[LWD] {field} must be a non-empty string")
    return value


def _name(value: Any, field: str) -> str:
    value = _string(value, field)
    if _NAME.fullmatch(value) is None:
        raise ValueError(f"[LWD] invalid {field}: {value!r}")
    return value


def _port(value: Any) -> int:
    if type(value) is not int or not 1 <= value <= 65535:
        raise ValueError("[LWD] port must be an integer in [1, 65535]")
    return value


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _mapping(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict) or not all(isinstance(k, str) for k in raw):
        raise ValueError("[LWD] membership payload must be an object")
    return raw


class LwdRequestOwnershipError(ValueError):
    """The request is valid but belongs to another edge connection."""


class LwdRemoteReleaseError(RuntimeError):
    """Local resources are released, but the cloud did not acknowledge DOWN."""

    def __init__(self, cloud_name: str) -> None:
        super().__init__(
            f"[LWD] local release completed without remote DOWN: {cloud_name}"
        )
        self.local_released = True


class LwdCloudDrainingError(RuntimeError):
    """The cloud is retiring the edge's previous session; retry after DOWN."""

    def __init__(self, previous_session: str, requested_session: str) -> None:
        super().__init__(
            "[LWD] cloud is draining the previous session: "
            f"previous={previous_session}, requested={requested_session}"
        )
        self.previous_session = previous_session
        self.requested_session = requested_session


@dataclass(frozen=True, order=True)
class LwdConnectionKey:
    edge_name: str
    cloud_name: str
    dp_idx: int

    def __post_init__(self) -> None:
        _name(self.edge_name, "edge_name")
        _name(self.cloud_name, "cloud_name")
        if type(self.dp_idx) is not int or self.dp_idx < 0:
            raise ValueError("[LWD] dp_idx must be a non-negative integer")

    def request_id(self, request_id: str) -> str:
        return "n" + _canonical([self.edge_name, _string(request_id, "request_id")])

    def request_parts(self, wrapped: str) -> tuple[str, str]:
        try:
            if not wrapped.startswith("n"):
                raise ValueError("[LWD] invalid dynamic request_id")
            parts = json.loads(wrapped[1:])
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError("[LWD] invalid dynamic request_id") from exc
        if (
            not isinstance(parts, list)
            or len(parts) != 2
            or not all(isinstance(part, str) for part in parts)
        ):
            raise ValueError("[LWD] invalid dynamic request_id")
        if parts[0] != self.edge_name:
            raise LwdRequestOwnershipError("[LWD] request_id belongs to another edge")
        return parts[0], parts[1]


@dataclass(frozen=True)
class LwdDPEndpoint:
    dp_idx: int
    addr: str
    ctrl_port: int
    data_port: int
    coord_port: int | None = None

    def __post_init__(self) -> None:
        if type(self.dp_idx) is not int or self.dp_idx < 0:
            raise ValueError("[LWD] dp_idx must be a non-negative integer")
        _string(self.addr, "dp.addr")
        _port(self.ctrl_port)
        _port(self.data_port)
        if self.coord_port is not None:
            _port(self.coord_port)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if self.coord_port is None:
            result.pop("coord_port")
        return result


@dataclass(frozen=True)
class LwdCloudDescriptor:
    protocol_version: int
    cloud_name: str
    boot_id: str
    config_revision: str
    coord_addr: str
    coord_port: int
    capability_digest: str
    dp: tuple[LwdDPEndpoint, ...]
    cloud_dp_size: int | None = None

    discovery_fields: ClassVar[tuple[str, ...]] = (
        "protocol_version",
        "cloud_name",
        "boot_id",
        "config_revision",
        "coord_addr",
        "coord_port",
    )

    fields: ClassVar[tuple[str, ...]] = (
        *discovery_fields,
        "capability_digest",
        "dp",
    )

    def __post_init__(self) -> None:
        if self.protocol_version != 1:
            raise ValueError("[LWD] unsupported protocol_version")
        _name(self.cloud_name, "cloud_name")
        for field in ("boot_id", "config_revision", "coord_addr", "capability_digest"):
            _string(getattr(self, field), field)
        _port(self.coord_port)
        if not self.dp:
            raise ValueError("[LWD] dp must contain at least 1 endpoint")
        indices = [endpoint.dp_idx for endpoint in self.dp]
        if self.cloud_dp_size is None:
            if indices != list(range(len(self.dp))):
                raise ValueError("[LWD] dp indices must be contiguous from zero")
        else:
            if type(self.cloud_dp_size) is not int or self.cloud_dp_size < 1:
                raise ValueError("[LWD] cloud_dp_size must be a positive integer")
            if len(indices) != 1 or not 0 <= indices[0] < self.cloud_dp_size:
                raise ValueError("[LWD] scoped dp must contain one valid dp_idx")

    @property
    def descriptor_revision(self) -> str:
        return hashlib.sha256(_canonical(self.to_dict()).encode()).hexdigest()

    def connection_keys(self, edge_name: str) -> tuple[LwdConnectionKey, ...]:
        return tuple(
            LwdConnectionKey(edge_name, self.cloud_name, endpoint.dp_idx)
            for endpoint in self.dp
        )

    def discovery_dict(self) -> dict[str, Any]:
        return {field: getattr(self, field) for field in self.discovery_fields}

    def to_dict(self) -> dict[str, Any]:
        result = {**asdict(self), "dp": [endpoint.to_dict() for endpoint in self.dp]}
        if self.cloud_dp_size is None:
            result.pop("cloud_dp_size")
        return result

    @classmethod
    def from_dict(cls, raw: Any) -> LwdCloudDescriptor:
        raw = _mapping(raw)
        if not set(cls.fields) <= set(raw) <= {*cls.fields, "cloud_dp_size"}:
            raise ValueError("[LWD] descriptor has missing or unknown fields")
        if not isinstance(raw["dp"], list):
            raise ValueError("[LWD] dp must be a list")
        return cls(**(raw | {"dp": tuple(LwdDPEndpoint(**item) for item in raw["dp"])}))


@dataclass(frozen=True)
class LwdCloudMembership:
    cloud_dp_size: int
    coord_port: int
    dp_addr: str
    ctrl_port: int
    data_port: int
    boot_id: str
    config_revision: str
    capability_digest: str

    fields: ClassVar[tuple[str, ...]] = (
        "cloud_dp_size",
        "coord_port",
        "dp_addr",
        "ctrl_port",
        "data_port",
        "boot_id",
        "config_revision",
        "capability_digest",
    )

    def __post_init__(self) -> None:
        if type(self.cloud_dp_size) is not int or self.cloud_dp_size < 1:
            raise ValueError("[LWD] cloud_dp_size must be a positive integer")
        for field in ("coord_port", "ctrl_port", "data_port"):
            _port(getattr(self, field))
        try:
            address = ip_address(self.dp_addr)
        except ValueError as exc:
            raise ValueError("[LWD] dp_addr must be an IP address") from exc
        if address.is_unspecified or address.is_multicast:
            raise ValueError("[LWD] dp_addr must be a unicast endpoint IP")
        for field in ("boot_id", "config_revision", "capability_digest"):
            _string(getattr(self, field), field)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Any) -> LwdCloudMembership:
        raw = _mapping(raw)
        if set(raw) != set(cls.fields):
            raise ValueError("[LWD] cloud_membership has missing or unknown fields")
        return cls(**raw)

    def to_descriptor(self, cloud_name: str, dp_idx: int) -> LwdCloudDescriptor:
        if type(dp_idx) is not int or not 0 <= dp_idx < self.cloud_dp_size:
            raise ValueError("[LWD] dp_idx is outside cloud_dp_size")
        return LwdCloudDescriptor(
            protocol_version=1,
            cloud_name=cloud_name,
            boot_id=self.boot_id,
            config_revision=self.config_revision,
            coord_addr=self.dp_addr,
            coord_port=self.coord_port,
            capability_digest=self.capability_digest,
            dp=(LwdDPEndpoint(dp_idx, self.dp_addr, self.ctrl_port, self.data_port),),
            cloud_dp_size=self.cloud_dp_size,
        )


@dataclass(frozen=True)
class LwdPrepareRequest:
    protocol_version: int
    edge_name: str
    edge_boot_id: str
    cloud_name: str
    cloud_boot_id: str
    descriptor_revision: str
    dp_indices: tuple[int, ...]
    session: str
    capability_digest: str

    fields: ClassVar[tuple[str, ...]] = (
        "protocol_version",
        "edge_name",
        "edge_boot_id",
        "cloud_name",
        "cloud_boot_id",
        "descriptor_revision",
        "dp_indices",
        "session",
        "capability_digest",
    )

    def __post_init__(self) -> None:
        if self.protocol_version != 1:
            raise ValueError("[LWD] unsupported protocol_version")
        _name(self.edge_name, "edge_name")
        _name(self.cloud_name, "cloud_name")
        for field in (
            "edge_boot_id",
            "cloud_boot_id",
            "descriptor_revision",
            "session",
            "capability_digest",
        ):
            _string(getattr(self, field), field)
        if not self.dp_indices or any(
            type(i) is not int or i < 0 for i in self.dp_indices
        ):
            raise ValueError("[LWD] dp_indices must be non-negative integers")

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "dp_indices": list(self.dp_indices)}

    @classmethod
    def from_dict(cls, raw: Any) -> LwdPrepareRequest:
        raw = _mapping(raw)
        if set(raw) != set(cls.fields):
            raise ValueError("[LWD] PREPARE has missing or unknown fields")
        if not isinstance(raw["dp_indices"], list):
            raise ValueError("[LWD] dp_indices must be a list")
        return cls(**(raw | {"dp_indices": tuple(raw["dp_indices"])}))


@dataclass(frozen=True)
class LwdDPReport:
    request: LwdPrepareRequest
    dp_idx: int

    def to_dict(self) -> dict[str, Any]:
        return {"request": self.request.to_dict(), "dp_idx": self.dp_idx}

    @classmethod
    def from_dict(cls, raw: Any) -> LwdDPReport:
        raw = _mapping(raw)
        if set(raw) != {"request", "dp_idx"}:
            raise ValueError("[LWD] DP report has missing or unknown fields")
        return cls(LwdPrepareRequest.from_dict(raw["request"]), raw["dp_idx"])
