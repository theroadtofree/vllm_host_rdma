# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed model-local assets for LWD mixed structured outputs."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LwdMixedAssetSpec:
    root: Path
    source_dir: Path
    tokenizer: Path

    @property
    def runtime_artifact(self) -> Path:
        return self.root / "runtime" / "mixed_tokenizer.json"

    @property
    def trusted_map(self) -> Path:
        return self.root / "trusted" / "byte_permutation.json"

    @property
    def deployment(self) -> Path:
        return self.root / "tokenizer"

    @property
    def grammar_profile(self) -> Path:
        return self.deployment / "grammar_profile.json"


_DEPLOYMENT_FILES = (
    "tokenizer/deployment.json",
    "tokenizer/mixed_tokenizer.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/grammar_profile.json",
)
_EDGE_FILES = (
    "runtime/mixed_tokenizer.json",
    "trusted/byte_permutation.json",
    *_DEPLOYMENT_FILES,
)


def resolve_lwd_mixed_assets(
    model_path: str | Path,
    tokenizer_path: str | Path,
    *,
    role: str,
    enabled: bool,
) -> LwdMixedAssetSpec | None:
    """Resolve and validate the role-specific files needed during startup."""
    if not enabled:
        return None
    if role not in ("edge", "cloud"):
        raise ValueError(f"[LWD] unsupported mixed structured output role: {role}")
    root = Path(model_path) / "mixed-tokenizer"
    required = _EDGE_FILES if role == "edge" else _DEPLOYMENT_FILES
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        directory = "" if root.is_dir() else "; required directory is missing"
        raise ValueError(
            f"[LWD] mixed structured outputs cannot start with {role} assets "
            f"under {root}{directory}; missing files: {', '.join(missing)}"
        )
    source_dir = Path(tokenizer_path)
    return LwdMixedAssetSpec(
        root=root,
        source_dir=source_dir,
        tokenizer=source_dir if role == "edge" else root / "tokenizer",
    )
