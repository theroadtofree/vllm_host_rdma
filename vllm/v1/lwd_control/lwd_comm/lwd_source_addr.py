# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Source-IP resolution for edge→cloud control-plane egress.

Every edge→cloud control connection carries the same policy-routing
requirement as the data plane: an unbound connect lets the kernel resolve
the route with an unspecified source, so a "from <ip>" rule (ip rule)
never matches and the lookup lands on main's default route — the
control plane dials the cloud through the wrong egress while the data
plane rides the custom table. The resolved source is bound on every
egress channel:

  * ZMQ DEALER links: the connect endpoint embeds it in libzmq's
    ``tcp://<src>:0;<dst>:<port>`` source syntax (zmq_tcp(7); the
    connecter binds it before connect — tcp_connecter.cpp).
  * HTTP coordination: connections opened with
    ``source_address=(ip, 0)`` (lwd_discovery's bound opener).
  * probe/gateway pool: aiohttp ``TCPConnector(local_addr=(ip, 0))``.

Resolution priority: ``coordination.source_ip`` (explicit yaml;
fail-fast when no local interface owns it — the abort semantics the
probe pool has always had), else the local DP's topology addr
(``edges.dp[].addr``; every DP of an edge shares one addr by topology
validation) when a local interface actually owns it. NAT/gateway
deployments may publish an unreachable external address: that degrades
to a warning and the kernel-chosen source instead of breaking the
control plane, because libzmq would otherwise silently retry forever.
None keeps today's behavior (OS routing decides the source).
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

    Both egress directions of a link never mix resolutions: the edge
    resolves and binds; the cloud only accepts (its ROUTER binds every
    interface, cloud-internal HTTP forwards stay unbound).
    """
    coordination = lwd_config.coordination
    explicit = coordination.source_ip if coordination is not None else None
    if explicit is not None:
        return validate_source_ip(explicit)
    # One edge process serves every DP of its instance and every DP
    # shares one addr (topology validation), so dp[0].addr is unambiguous.
    addr = lwd_config.instance.dp[0].addr
    if source_addr_is_local(addr):
        logger.info(
            "[LWD] control-plane source IP derived from dp.addr: %s "
            "(explicit pin: coordination.source_ip)",
            addr,
        )
        return addr
    logger.warning(
        "[LWD] dp.addr %s is not assigned to any local interface; "
        "edge->cloud control connections keep the kernel-chosen source "
        "(set coordination.source_ip explicitly to pin one)",
        addr,
    )
    return None
