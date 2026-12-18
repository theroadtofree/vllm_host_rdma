# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Host (RoCE) backend of the LWD data plane.

The package's contract is 'host RoCE transport' — the vocabulary of the
topology's ``data_plane_comm: host``. UCX is the current implementation
detail: the transport core lives in the vllm repo (``vllm/v1/lwd_comm/data_comm``,
pure Python ctypes over libucp), and this package assembles the device IO:

  * ``lwd_host_channels`` — identity-driven bootstrap + registry (the public
    ``lwd_*_host_*`` entry points, and ``lwd_dp_endpoint_rank``, the rank of
    a DP that hosts its links);
  * ``lwd_host_transfer_queue`` — ``LwdHostTransferQueue``, the
    ``LwdBaseTransferQueue`` implementation registered by
    ``lwd_init_host_data_plane``;
  * ``ucx_io`` / ``ucx_block_policy`` — UCX-specific internals (link IO
    + D2H/H2D orchestration, block auto-sizing).
"""

from .lwd_host_channels import (
    lwd_data_plane_comm,
    lwd_data_plane_is_host,
    lwd_destroy_host_channels,
    lwd_dp_endpoint_rank,
    lwd_get_host_io,
    lwd_host_channels_initialized,
    lwd_init_host_channels,
    lwd_set_peer_restart_handler,
    lwd_warm_up_host_channels,
)
from .lwd_host_transfer_queue import LwdHostTransferQueue, lwd_init_host_data_plane

__all__ = [
    "LwdHostTransferQueue",
    "lwd_data_plane_comm",
    "lwd_data_plane_is_host",
    "lwd_destroy_host_channels",
    "lwd_dp_endpoint_rank",
    "lwd_get_host_io",
    "lwd_init_host_data_plane",
    "lwd_init_host_channels",
    "lwd_set_peer_restart_handler",
    "lwd_host_channels_initialized",
    "lwd_warm_up_host_channels",
]
