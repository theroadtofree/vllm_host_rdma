# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Source-IP resolution for edge→cloud control-plane egress.

Every edge→cloud control connection carries the same policy-routing
requirement as the data plane: an unbound connect lets the kernel resolve
the route with an unspecified source, so a "from <ip>" rule (ip rule)
never matches and the lookup lands on main's default route — the
control plane dials the cloud through the wrong egress while the data
plane rides the custom table. The resolved source is bound on every
edge→cloud control egress channel:

  * ZMQ DEALER links: the connect endpoint embeds it in libzmq's
    ``tcp://<src>:0;<dst>:<port>`` source syntax (zmq_tcp(7); the
    connecter binds it before connect — tcp_connecter.cpp).
  * Discovery/driver HTTP: connections opened with
    ``source_address=(ip, 0)`` (lwd_discovery's bound opener).

The source is the local DP's topology addr (``edges.dp[].addr``) — the
edge-cloud addressing domain — when a local interface actually owns it.
NAT/gateway deployments may publish an unreachable external address:
that degrades to a warning and the kernel-chosen source instead of
breaking the control plane, because libzmq would otherwise silently
retry forever. None keeps today's behavior (OS routing decides).

Scope note (deliberate): ``coordination.source_ip`` is NOT consulted
here. That knob belongs to the prefix-cache coordination subsystem
(LwdCoordination, "embedded per instance for lwd_cluster") and binds the
edge's coordination HTTP pool (aiohttp local_addr) that serves probes,
usage drains and the gateway client — a channel that may deliberately
ride a different network. Keep the two domains separate.
"""

from __future__ import annotations

import ipaddress
import socket

from vllm.config.lwd import LwdConfig
from vllm.logger import init_logger

logger = init_logger(__name__)


def source_addr_is_local(addr: str) -> bool:
    """Whether some local interface owns ``addr``.

    An unbound UDP socket proves local assignment without sending any
    traffic — the same trick ``validate_source_ip`` uses for the
    fail-fast path, kept separate because the derived dp.addr wants
    warn-and-skip instead of abort.
    """
    try:
        address = ipaddress.ip_address(addr)
    except ValueError:
        return False
    family = socket.AF_INET if address.version == 4 else socket.AF_INET6
    sock = socket.socket(family, socket.SOCK_DGRAM)
    try:
        sock.bind((addr, 0))
    except OSError:
        return False
    finally:
        sock.close()
    return True


def validate_source_ip(value: str | None) -> str | None:
    """Fail fast on a coordination.source_ip the edge cannot actually use.

    A malformed address, or one no local interface owns, must abort engine
    startup instead of surfacing as probe cooldowns on the first request.
    The unbound UDP socket proves local assignment without sending traffic.
    """
    if value is None:
        return None
    try:
        address = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValueError(
            f"[LWD] coordination.source_ip {value!r} is not a valid IP address"
        ) from exc
    family = socket.AF_INET if address.version == 4 else socket.AF_INET6
    sock = socket.socket(family, socket.SOCK_DGRAM)
    try:
        sock.bind((value, 0))
    except OSError as exc:
        raise ValueError(
            f"[LWD] coordination.source_ip {value} is not assigned to any "
            "local interface; edge HTTP coordination cannot use it"
        ) from exc
    finally:
        sock.close()
    return value


def lwd_ctrl_source_addr(lwd_config: LwdConfig) -> str | None:
    """Source IP for edge→cloud control-plane connections (see module doc).

    The edge-cloud addressing domain is the local DP's topology addr
    (``edges.dp[].addr``): the DEALER ctrl links and the discovery/driver
    membership HTTP dial from it. NOT coordination.source_ip — that is
    the prefix-cache/gateway subsystem's own knob (its aiohttp pool may
    ride a different network). Both egress directions of a link never
    mix resolutions: the edge resolves and binds; the cloud only accepts
    (its ROUTER binds every interface, cloud-internal HTTP forwards stay
    unbound).
    """
    # One edge process serves every DP of its instance and every DP
    # shares one addr (topology validation), so dp[0].addr is unambiguous.
    addr = lwd_config.instance.dp[0].addr
    if source_addr_is_local(addr):
        logger.info(
            "[LWD] control-plane source IP from dp.addr: %s", addr
        )
        return addr
    logger.warning(
        "[LWD] dp.addr %s is not assigned to any local interface; "
        "edge->cloud control connections keep the kernel-chosen source "
        "(publish a local addr in edges.dp[].addr to pin one)",
        addr,
    )
    return None
