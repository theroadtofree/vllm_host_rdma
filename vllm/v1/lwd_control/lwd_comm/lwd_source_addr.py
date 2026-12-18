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

The source of a link is THAT link's edge DP addr. Host comm does not
force one edge's DPs onto a single addr (the same-addr check is
device-comm-only — topology._validate_ranks; _validate_host_layout has
none), so a multi-NIC edge may pair each DP with the cloud through its
own address; device comm and single-addr edges collapse to the same
value for every link. A NAT/gateway deployment may publish an
unreachable external addr: that degrades to a warning and the
kernel-chosen source instead of breaking the control plane, because
libzmq would otherwise silently retry forever. None keeps today's
behavior (OS routing decides).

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

# Log once per address: links resolve repeatedly (startup spec, runtime
# increments, dynamic add_link), and the same DP hits the resolver again
# on every one of them. Plain sets: idempotent adds only, GIL-atomic.
_local_addrs: set[str] = set()
_nonlocal_addrs: set[str] = set()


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


def lwd_ctrl_dp_source(addr: str) -> str | None:
    """Source IP for one edge DP's control-plane egress (see module doc).

    The caller passes THIS link's edge DP addr; the cloud only accepts
    (its ROUTER binds every interface), so the source is purely a local
    egress decision.
    """
    if addr in _local_addrs:
        return addr
    if addr in _nonlocal_addrs:
        return None
    if source_addr_is_local(addr):
        _local_addrs.add(addr)
        logger.info(
            "[LWD] control-plane source IP from edge dp.addr %s", addr
        )
        return addr
    _nonlocal_addrs.add(addr)
    logger.warning(
        "[LWD] edge dp.addr %s is not assigned to any local interface; "
        "its edge->cloud control connections keep the kernel-chosen "
        "source (publish a local addr in edges.dp[].addr to pin one)",
        addr,
    )
    return None


def lwd_ctrl_http_source(lwd_config: LwdConfig) -> str | None:
    """Single source for the process-wide membership HTTP session.

    The discovery/driver HTTP has one session for the whole edge process,
    so a single source only exists when every DP of the instance shares
    one addr. Distinct addrs (multi-NIC edge) cannot be reduced to one
    source: warn and keep the kernel-chosen source (today's behavior)
    rather than stranding clouds reachable only through the other NICs.
    """
    addrs = {dp.addr for dp in lwd_config.instance.dp}
    if len(addrs) == 1:
        return lwd_ctrl_dp_source(next(iter(addrs)))
    if addrs:
        logger.warning(
            "[LWD] edge DPs carry %d distinct addrs (%s); the single "
            "membership HTTP session stays unbound (OS routing decides)",
            len(addrs),
            ", ".join(sorted(addrs)),
        )
    return None
