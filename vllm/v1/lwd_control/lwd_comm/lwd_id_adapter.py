# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request ID namespacing for requests received from multiple edges."""

from __future__ import annotations

import json
from typing import Any, TypeAlias

import regex as re

LwdEdgeId: TypeAlias = int | str

_LWD_ID_PREFIX = "e"
_LWD_NAMED_ID_PREFIX = "n"
_LWD_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def lwd_instance_identity(lwd_config: Any, client_index: int) -> LwdEdgeId:
    if lwd_config.topology.dynamic_membership:
        name = lwd_config.instance.name
        assert name is not None
        return name
    if lwd_config.topology.deployment.scene == "edge_share":
        return client_index
    return lwd_config.instance_id


def parse_lwd_identity_header(value: str, *, named: bool) -> LwdEdgeId:
    if not named:
        if not (value.isascii() and value.isdecimal()):
            raise ValueError("edge identity must be a non-negative ASCII decimal")
        return int(value)
    if _LWD_NAME.fullmatch(value) is None:
        raise ValueError("edge identity must be a valid instance name")
    return value


def wrap_req_id(edge_id: LwdEdgeId, req_id: str) -> str:
    """Build the cloud-local canonical ID for an edge request."""
    if isinstance(edge_id, str):
        return _LWD_NAMED_ID_PREFIX + json.dumps(
            [edge_id, req_id], separators=(",", ":"), ensure_ascii=False
        )
    return f"{_LWD_ID_PREFIX}{edge_id}-{req_id}"


def parse_edge_id(wrapped: str) -> tuple[LwdEdgeId, str]:
    """Parse an ID produced by :func:`wrap_req_id`, or retain a legacy bare ID."""
    if wrapped.startswith(_LWD_NAMED_ID_PREFIX):
        try:
            parts = json.loads(wrapped[1:])
        except json.JSONDecodeError:
            parts = None
        if (
            isinstance(parts, list)
            and len(parts) == 2
            and all(isinstance(part, str) for part in parts)
            and parts[0]
        ):
            return parts[0], parts[1]
    prefix, sep, rest = wrapped.partition("-")
    if (
        sep == "-"
        and len(prefix) > 1
        and prefix[0] == _LWD_ID_PREFIX
        and prefix[1:].isdigit()
    ):
        return int(prefix[1:]), rest
    return 0, wrapped


def unwrap_req_id(wrapped: str) -> str:
    return parse_edge_id(wrapped)[1]
