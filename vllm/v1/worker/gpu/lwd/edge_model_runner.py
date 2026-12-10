# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU LWD edge execution with the native V2 runner lifecycle."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm.model_executor.models.lwd.lwd_edge_model_loader import load_lwd_edge_model
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdRunnerKind
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.lwd_edge.lwd_edge_execution import (
    LwdEdgeExecutionMixin,
    LwdEdgeWorkerProtocol,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.tasks import SupportedTask


class LwdEdgeGPUModelRunnerV2(LwdEdgeExecutionMixin, GPUModelRunner):
    """Run LWD direct execution without native V2 full-model loading."""

    runner_kind: LwdRunnerKind = "v2"

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        worker: LwdEdgeWorkerProtocol | None = None,
    ) -> None:
        super().__init__(vllm_config, device)
        self._init_lwd_edge_execution(worker)

    def load_model(
        self,
        load_dummy_weights: bool = False,
        *args: Any,
        model: torch.nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        del args, kwargs
        self.model, self.model_memory_usage = load_lwd_edge_model(
            self.vllm_config,
            load_dummy_weights=load_dummy_weights,
            model=model,
        )
        self._load_lwd_edge_hash_tables()

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return ("generate",)
