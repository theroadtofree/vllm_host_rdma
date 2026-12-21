# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LWD-only ZMQ endpoint helpers: libzmq's connect-time source syntax.

``tcp://<src>:0;<dst>:<port>`` (zmq_tcp(7)) is LWD's control-plane source
pinning for edge->cloud links under source-based policy routing: the
connecter binds the source part before connect, so a "from <ip>" rule
(ip rule) matches instead of falling through to main's default route.

The syntax is deliberately kept OUT of the shared
``vllm.utils.network_utils``: its ``make_zmq_path``/``split_zmq_path``
serve nine non-LWD modules (ec_transfer, kv_events, kv_transfer) that
never see it, and a generic parser should not know a private connect
extension. Both helpers here DELEGATE to the shared functions — nothing
is duplicated, and the shared behavior is byte-identical for every
non-source path.
"""

from __future__ import annotations

from vllm.utils.network_utils import (
    is_valid_ipv6_address,
    make_zmq_path,
    split_zmq_path,
)


def make_lwd_zmq_path(
    scheme: str, host: str, port: int | None = None, *, source_addr: str | None = None
) -> str:
    """make_zmq_path + an optional libzmq source part (connect only).

    ``source_addr`` is emitted as ``tcp://<src>:0;<host>:<port>``: the
    connecter binds this address before connect. MUST NOT be used for
    bind endpoints (the ';' has different meaning there); ignored for
    non-tcp schemes and when unset, where the shared make_zmq_path
    result is returned verbatim.
    """
    if port is None or scheme != "tcp" or source_addr is None:
        return make_zmq_path(scheme, host, port)
    source = (
        f"[{source_addr}]:0"
        if is_valid_ipv6_address(source_addr)
        else f"{source_addr}:0"
    )
    if is_valid_ipv6_address(host):
        return f"tcp://{source};[{host}]:{port}"
    return f"tcp://{source};{host}:{port}"


def split_lwd_zmq_path(path: str) -> tuple[str, str, str]:
    """split_zmq_path + libzmq source-part stripping.

    LWD's connect endpoints may embed ``tcp://src:0;dst:port``: only the
    destination after the last ';' is the connect endpoint, so that is
    what host/port describe here -- the IPv6 detection on the caller
    side (lwd_transport sets zmq.IPV6) must see the destination, not the
    source. Non-tcp schemes may legally contain ';' (ipc file names)
    and are passed through untouched.
    """
    scheme_prefix, sep, rest = path.partition("://")
    if sep and scheme_prefix == "tcp" and ";" in rest:
        path = f"tcp://{rest.rsplit(';', 1)[1]}"
    return split_zmq_path(path)
