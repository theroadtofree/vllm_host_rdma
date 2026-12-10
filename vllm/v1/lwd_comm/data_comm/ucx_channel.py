# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend selector for the host data-plane channel.

Two transport implementations coexist, one file each:

  * ``ucx_channel_uct.py`` -- UHC3 wire, direct-UCT link (libuct):
    RC QPs connected with addresses exchanged over the persistent
    data_port TCP; AM control frames + striped RMA put + slot/target
    zero-copy delivery. Survives the edge-cloud firewall policy
    (no random-port wireup, no cloud-initiated connections). Default.
  * ``ucx_channel_ucp.py`` -- UHC1 wire, UCP link (libucp via
    ucx_link.py/ucx_ucp.py): classic UCP worker/ep with rndv. Usable
    where the network allows UCP's wireup (e.g. same-rack test beds),
    and as a performance reference for the UCT path.

Both expose the same public surface (``LwdUcxChannel`` with
connect/serve/serve_via + send/recv, ``LwdUcxConfig`` with a
``backend`` field, ``LwdUcxListener``); a link's two peers must run the
same backend (the wire protocols differ). This module re-exports the
default (UCT) names so existing imports keep working, and provides the
selection helpers the port/daemon/io layers use:

  * ``channel_class(cfg)``       -- the backend's LwdUcxChannel class
  * ``listener_class(backend)``  -- the backend's LwdUcxListener class
  * ``make_cfg(backend, **f)``  -- build that backend's LwdUcxConfig,
                                    dropping fields it does not define
  * ``normalize_backend(x)``     -- "uct" | "ucp" from a cfg or string
"""

from __future__ import annotations

import dataclasses
from typing import Any

from vllm.v1.lwd_comm.data_comm import ucx_channel_uct
from vllm.v1.lwd_comm.data_comm.ucx_channel_uct import (
    LwdHostDoneEvent,
    LwdUcxChannel,
    LwdUcxConfig,
    LwdUcxListener,
    LwdUcxOp,
)

__all__ = [
    "LwdUcxChannel",
    "LwdUcxConfig",
    "LwdHostDoneEvent",
    "LwdUcxListener",
    "LwdUcxOp",
    "DEFAULT_BACKEND",
    "channel_class",
    "listener_class",
    "make_cfg",
    "normalize_backend",
]

DEFAULT_BACKEND = "uct"

# lazy: importing the ucp module loads its libucp bindings, which must
# only be required when the deployment actually selects that backend
_UCP_MODULE: Any = None


def _load_backend(backend: str) -> Any:
    if backend == "uct":
        return ucx_channel_uct
    if backend == "ucp":
        global _UCP_MODULE
        if _UCP_MODULE is None:
            from vllm.v1.lwd_comm.data_comm import ucx_channel_ucp

            _UCP_MODULE = ucx_channel_ucp
        return _UCP_MODULE
    raise ValueError(
        f"unknown data-plane backend {backend!r}: expected 'uct' or 'ucp'"
    )


def normalize_backend(cfg_or_backend: Any) -> str:
    """'uct' | 'ucp' from a config object (its .backend) or a string."""
    if isinstance(cfg_or_backend, str):
        return cfg_or_backend or DEFAULT_BACKEND
    return getattr(cfg_or_backend, "backend", None) or DEFAULT_BACKEND


def channel_class(cfg_or_backend: Any = DEFAULT_BACKEND) -> type:
    """The selected backend's LwdUcxChannel class."""
    return _load_backend(normalize_backend(cfg_or_backend)).LwdUcxChannel


def listener_class(backend: Any = DEFAULT_BACKEND) -> type:
    """The selected backend's LwdUcxListener class (same (host, port)
    constructor on both)."""
    return _load_backend(normalize_backend(backend)).LwdUcxListener


def make_cfg(backend: Any = DEFAULT_BACKEND, **fields: Any) -> Any:
    """Build the selected backend's LwdUcxConfig, dropping fields that
    backend's dataclass does not define (the two configs carry common
    fields plus transport-specific ones)."""
    cls = _load_backend(normalize_backend(backend)).LwdUcxConfig
    names = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in fields.items() if k in names})

# module-level convenience aliases: code that reaches through the module
# (ucx_channel.logger, monkeypatched loggers in tests) sees the UCT
# implementation's objects
logger = ucx_channel_uct.logger
