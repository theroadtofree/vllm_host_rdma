# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static edge_share membership identities and cloud-side session fencing."""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING

from .lwd_protocol import LwdCloudDescriptor, LwdPrepareRequest
from .lwd_sessions import LwdLocalCloud, LwdMembershipError, LwdPrepareResponse

if TYPE_CHECKING:
    from vllm.config.lwd.topology import LwdDP


def lwd_static_edge_name(edge_id: int) -> str:
    return f"edge-{edge_id}"


def lwd_static_cloud_name(cloud_id: int) -> str:
    return f"cloud-{cloud_id}"


def lwd_static_plan_coord_endpoint(dp: LwdDP) -> tuple[str, int]:
    """Return the endpoint a static-plan cloud advertises to members: the
    DP address and coord_port. The endpoint is used both to scan the cloud
    and as the descriptor's own coordinator address."""
    coord_port = dp.coord_port
    if coord_port is None:
        raise ValueError("[LWD] static plan requires coord_port on every cloud DP")
    return dp.addr, coord_port


def lwd_static_plan_mark_ready(
    cloud: LwdLocalCloud, request: LwdPrepareRequest
) -> None:
    """Static Engine resources are prebuilt; membership only reports them."""
    for dp_idx in request.dp_indices:
        cloud.report_dp_ready(request, dp_idx)


def lwd_static_plan_mark_released(
    cloud: LwdLocalCloud, request: LwdPrepareRequest
) -> None:
    for dp_idx in request.dp_indices:
        cloud.report_dp_released(request, dp_idx)


class LwdStaticPlanCloud(LwdLocalCloud):
    """Cloud session fence for a static plan: only linked edges may PREPARE."""

    def __init__(
        self,
        descriptor: LwdCloudDescriptor,
        allowed_edge_names: Collection[str],
        *,
        peer_liveness_timeout_s: float = 0.0,
    ) -> None:
        super().__init__(descriptor)
        self._allowed_edge_names = frozenset(allowed_edge_names)
        self._peer_liveness_timeout_s = peer_liveness_timeout_s

    def prepare(self, request: LwdPrepareRequest) -> LwdPrepareResponse:
        if request.edge_name not in self._allowed_edge_names:
            raise LwdMembershipError(
                "[LWD] edge alias is not linked to this static plan cloud: "
                f"{request.edge_name}"
            )
        return super().prepare(request)

    def report_lost_edge_peer(self, edge_id: int, dp_idx: int) -> None:
        self.report_peer_lost(
            lwd_static_edge_name(edge_id),
            dp_idx,
            min_session_age_s=self._peer_liveness_timeout_s,
        )
