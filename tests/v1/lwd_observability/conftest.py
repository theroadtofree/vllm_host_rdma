# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Load pure observability modules without initializing the vLLM runtime."""

from __future__ import annotations

import importlib.util
import logging
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

if importlib.util.find_spec("torch") is None and "vllm" not in sys.modules:
    vllm = types.ModuleType("vllm")
    vllm.__path__ = [str(REPO_ROOT / "vllm")]
    sys.modules["vllm"] = vllm

    config = types.ModuleType("vllm.config")
    config.__path__ = [str(REPO_ROOT / "vllm" / "config")]
    sys.modules["vllm.config"] = config

    logger_module = types.ModuleType("vllm.logger")
    logger_module.__dict__["logger"] = logging.getLogger("lwd-observability-test")
    sys.modules["vllm.logger"] = logger_module
