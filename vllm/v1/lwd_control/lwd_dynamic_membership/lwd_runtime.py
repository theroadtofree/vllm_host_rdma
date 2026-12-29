# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cloud startup and local-DP selection for dynamic membership."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from .lwd_sessions import LwdLocalCloud

if TYPE_CHECKING:
    from vllm.config.lwd.topology import LwdDP


def lwd_local_dps(
    cloud_dps: Sequence[LwdDP], data_parallel_rank: int, data_parallel_size_local: int
) -> tuple[LwdDP, ...]:
    """Select this process's DP slice without inferring identity from an IP."""
    end = data_parallel_rank + data_parallel_size_local
    if data_parallel_rank < 0 or data_parallel_size_local < 0 or end > len(cloud_dps):
        raise ValueError("[LWD] local DP range is outside the cloud descriptor")
    return tuple(cloud_dps[data_parallel_rank:end])


class LwdCloudStartup:
    """Publish cloud membership after its expected DPs report initialized."""

    def __init__(self, cloud: LwdLocalCloud, dp_indices: Sequence[int]) -> None:
        self._cloud = cloud
        self._expected = frozenset(dp_indices)
        self._ready: set[int] = set()
        self._lock = threading.Lock()

    def mark_dp_ready(self, dp_idx: int) -> None:
        with self._lock:
            if dp_idx not in self._expected:
                raise ValueError(f"[LWD] unknown DP in startup report: {dp_idx}")
            self._ready.add(dp_idx)
            if self._ready == self._expected:
                self._cloud.set_self_ready()


class LwdCloudStartupGroup:
    def __init__(self, startups: Mapping[int, LwdCloudStartup]) -> None:
        self._startups = dict(startups)

    def mark_dp_ready(self, dp_idx: int) -> None:
        try:
            startup = self._startups[dp_idx]
        except KeyError as exc:
            raise ValueError(f"[LWD] unknown DP in startup report: {dp_idx}") from exc
        startup.mark_dp_ready(dp_idx)
