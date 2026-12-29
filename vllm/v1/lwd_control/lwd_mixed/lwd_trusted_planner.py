# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from vllm import envs
from vllm.config.lwd.mixed import resolve_lwd_mixed_assets
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LWD_MIXED_STRUCTURED_OUTPUT_PROTOCOL,
    LwdCloudParamsNotify,
    LwdMixedBackend,
    lwd_mixed_backend_from_handle,
)
from vllm.v1.lwd_control.lwd_mixed.lwd_grammar_artifacts import (
    DEFAULT_MAX_ARTIFACT_BYTES,
    LwdGrammarArtifactError,
    validate_grammar_artifact,
)
from vllm.v1.structured_output.utils import grammar_is_likely_lark

if TYPE_CHECKING:
    from mixed_tokenizer.trusted_constraints import CompilationRoute, GrammarSpec

    from vllm.config import VllmConfig


class LwdGrammarFactory(Protocol):
    backend: str

    def close(self) -> None: ...

    def compile(
        self, spec: GrammarSpec, *, route: CompilationRoute
    ) -> dict[str, object]: ...


@dataclass(frozen=True)
class LwdPlannedGrammar:
    handle: str
    backend: LwdMixedBackend
    payload: bytes


class LwdMixedGrammarError(ValueError):
    def __init__(
        self, error_code: str, message: str, *, locked_backend: str = ""
    ) -> None:
        super().__init__(f"{message}; locked_backend={locked_backend or '-'}")
        self.error_code = error_code
        self.locked_backend = locked_backend


class LwdTrustedGrammarPlanner:
    def __init__(
        self,
        *,
        factory: LwdGrammarFactory,
        backend: str,
        profile_id: str,
        profile_sha256: str,
        disable_any_whitespace: bool = False,
        max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    ) -> None:
        if backend not in {"auto", "xgrammar", "guidance"}:
            raise ValueError(
                "mixed structured outputs requires auto, xgrammar, or guidance"
            )
        self.factory = factory
        self.backend = backend
        self.profile_id = profile_id
        self.profile_sha256 = profile_sha256
        self.disable_any_whitespace = disable_any_whitespace
        self.max_artifact_bytes = max_artifact_bytes

    def close(self) -> None:
        self.factory.close()

    @classmethod
    def from_config(cls, vllm_config: VllmConfig) -> LwdTrustedGrammarPlanner:
        from mixed_tokenizer.codec import digest_json
        from mixed_tokenizer.deployment import verify_deployment
        from mixed_tokenizer.native_source import recover_native_options
        from mixed_tokenizer.trusted_constraints import TrustedGrammarFactory

        lwd_config = vllm_config.lwd_config
        if lwd_config is None:
            raise ValueError("a mixed structured output edge requires LWD config")
        features = lwd_config.topology.feature_ctrl
        model_config = vllm_config.model_config
        assets = resolve_lwd_mixed_assets(
            model_config.model,
            model_config.tokenizer or model_config.model,
            role=lwd_config.role,
            enabled=features.mixed_structured_output,
        )
        if assets is None:
            raise ValueError("mixed structured outputs are disabled on this edge")
        source_dir = assets.source_dir
        manifest = verify_deployment(assets.deployment)
        profile_path = assets.grammar_profile
        envelope = json.loads(profile_path.read_text(encoding="utf-8"))
        payload = envelope["payload"]
        if envelope["sha256"] != digest_json(payload):
            raise ValueError("mixed grammar profile digest mismatch")
        if payload["profile_id"] != manifest["profile_id"]:
            raise ValueError("mixed deployment and grammar profile disagree")
        backend = vllm_config.structured_outputs_config.backend
        output_dir = (
            Path(envs.VLLM_CACHE_ROOT)
            / "lwd_mixed_structured_output"
            / manifest["profile_id"]
            / "edge"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        artifact = assets.runtime_artifact
        factory = TrustedGrammarFactory(
            source_dir=Path(source_dir),
            artifact=artifact,
            trusted_map=assets.trusted_map,
            profile=profile_path,
            output_dir=output_dir,
            backend=backend,
            native_options=recover_native_options(Path(source_dir), artifact),
            compile_timeout_s=features.mixed_grammar_wait_timeout_s,
        )
        return cls(
            factory=factory,
            backend=backend,
            profile_id=manifest["profile_id"],
            profile_sha256=envelope["sha256"],
            disable_any_whitespace=(
                vllm_config.structured_outputs_config.disable_any_whitespace
            ),
            max_artifact_bytes=features.mixed_max_artifact_bytes,
        )

    def validate_cloud(self, cloud: LwdCloudParamsNotify) -> str:
        locked = cloud.structured_output_locked_backend
        if cloud.structured_output_protocol != LWD_MIXED_STRUCTURED_OUTPUT_PROTOCOL:
            raise LwdMixedGrammarError(
                "protocol_mismatch", "cloud does not support mixed grammar handles"
            )
        if (
            cloud.mixed_profile_id != self.profile_id
            or cloud.grammar_profile_sha256 != self.profile_sha256
        ):
            raise LwdMixedGrammarError(
                "profile_mismatch",
                "edge and cloud mixed tokenizer profiles differ",
                locked_backend=locked,
            )
        if locked not in {"", "xgrammar", "guidance"}:
            raise LwdMixedGrammarError(
                "backend_mismatch",
                f"cloud has an incompatible structured output backend: {locked}",
                locked_backend=locked,
            )
        if locked and self.backend != "auto" and locked != self.backend:
            raise LwdMixedGrammarError(
                "backend_mismatch",
                f"request requires {self.backend}, but cloud locked {locked}",
                locked_backend=locked,
            )
        return locked

    def _grammar_spec(self, params: StructuredOutputsParams) -> GrammarSpec:
        from mixed_tokenizer.grammar_options import frontend_options_from_vllm
        from mixed_tokenizer.trusted_constraints import GrammarSpec

        if params.disable_additional_properties:
            raise LwdMixedGrammarError(
                "invalid_request", "disable_additional_properties is unsupported"
            )
        options = frontend_options_from_vllm(
            params.disable_any_whitespace or self.disable_any_whitespace
        )
        if params.json is not None:
            return GrammarSpec("json_schema", params.json, options)
        if params.json_object:
            return GrammarSpec("json_object", {}, options)
        if params.regex is not None:
            return GrammarSpec("regex", params.regex)
        if params.choice is not None:
            return GrammarSpec("choice", params.choice)
        if params.structural_tag is not None:
            return GrammarSpec("structural_tag", params.structural_tag)
        if params.grammar is not None:
            kind = "lark" if grammar_is_likely_lark(params.grammar) else "ebnf"
            return GrammarSpec(kind, params.grammar)
        raise LwdMixedGrammarError("invalid_request", "missing structured output")

    def plan(
        self,
        params: StructuredOutputsParams,
        connection: object,
        cloud: LwdCloudParamsNotify,
    ) -> LwdPlannedGrammar:
        from mixed_tokenizer.trusted_constraints import CompilationRoute

        locked = self.validate_cloud(cloud)
        if params.serialized_grammar_handle is not None:
            raise LwdMixedGrammarError(
                "invalid_request",
                "external serialized grammar handles are not accepted",
            )
        try:
            result = self.factory.compile(
                self._grammar_spec(params),
                route=CompilationRoute(backend=locked or None, target=str(connection)),
            )
        except LwdMixedGrammarError:
            raise
        except Exception as exc:
            raise LwdMixedGrammarError(
                "compile_error",
                f"trusted grammar compilation failed: {exc}",
                locked_backend=locked,
            ) from exc
        handle = result["handle"]
        if not isinstance(handle, str):
            raise LwdMixedGrammarError(
                "invalid_artifact", "compiler returned no handle"
            )
        backend = lwd_mixed_backend_from_handle(handle)
        if result.get("backend") != backend or locked and backend != locked:
            raise LwdMixedGrammarError(
                "backend_mismatch",
                "compiled grammar does not match its requested backend",
                locked_backend=locked,
            )
        path = Path(str(result["path"]))
        payload = path.read_bytes()
        if len(payload) > self.max_artifact_bytes:
            raise LwdMixedGrammarError(
                "too_large",
                f"grammar artifact has {len(payload)} bytes; "
                f"limit is {self.max_artifact_bytes}",
                locked_backend=locked,
            )
        try:
            validate_grammar_artifact(payload, handle)
        except LwdGrammarArtifactError as exc:
            raise LwdMixedGrammarError(
                exc.error_code, str(exc), locked_backend=locked
            ) from exc
        for name in (
            "json",
            "regex",
            "choice",
            "grammar",
            "json_object",
            "structural_tag",
        ):
            setattr(params, name, None)
        params.serialized_grammar_handle = handle
        params._backend = backend
        params._backend_was_auto = self.backend == "auto"
        params.__post_init__()
        return LwdPlannedGrammar(handle, backend, payload)
