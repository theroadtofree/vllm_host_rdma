# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model artifact check for the LWD link handshake.

The edge offloads prefill to the cloud, so both sides must run the same
model. The one file a full artifact and every slice cut from it share
byte for byte is ``config.json``: the split script copies it verbatim,
and it pins architecture, layer count, dtype and every structural knob
the edge's KV/PREFIX payload depends on. Hashing it is instantaneous,
needs no manifest file and settles the "same model?" question at
handshake time instead of at the first silently degraded request.
"""

import hashlib
import os
from pathlib import Path

from vllm.transformers_utils.repo_utils import try_to_load_from_cache

LWD_MODEL_CONFIG_FILE = "config.json"


def lwd_model_config_hash(model: str | Path) -> str:
    """sha256 of the artifact's ``config.json`` as ``sha256:<hex>``.

    `model` is ``ModelConfig.model``: a local directory (object storage is
    already materialized there) or a Hub repo id, whose config vLLM has
    already pulled into the HF cache by the time the control plane starts.
    """
    path = Path(model) / LWD_MODEL_CONFIG_FILE
    if not path.is_file():
        repo_id = str(model)
        # Only a Hub repo id ("name" or "org/name") can live in the cache.
        if repo_id.count("/") <= 1 and os.sep not in repo_id and "\\" not in repo_id:
            cached = try_to_load_from_cache(repo_id, LWD_MODEL_CONFIG_FILE)
            if isinstance(cached, str):
                path = Path(cached)
        if not path.is_file():
            raise FileNotFoundError(
                f"[LWD] cannot hash {LWD_MODEL_CONFIG_FILE} of model {model!r}: "
                "not a local model directory and not in the HF cache"
            )
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
