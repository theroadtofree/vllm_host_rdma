# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU LWD edge execution with the native V1 runner lifecycle."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.lwd_logger import lwd_file_logger
from vllm.model_executor.models.lwd.lwd_edge_model_loader import load_lwd_edge_model
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdRunnerKind
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from .lwd_edge_execution import LwdEdgeExecutionMixin, LwdEdgeWorkerProtocol

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.tasks import SupportedTask


class LwdEdgeGPUModelRunner(LwdEdgeExecutionMixin, GPUModelRunner):
    """Run edge embed and unembed without a native model forward pipeline."""

    runner_kind: LwdRunnerKind = "v1"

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
        *,
        model: torch.nn.Module | None = None,
    ) -> None:
        self.model, self.model_memory_usage = load_lwd_edge_model(
            self.vllm_config,
            load_dummy_weights=load_dummy_weights,
            model=model,
        )
        self._load_lwd_edge_hash_tables()
        lwd_file_logger.info("[lwd-edge] GPU V1 model runner initialized")

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return ("generate",)
