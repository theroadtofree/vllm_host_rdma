# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from vllm import envs
from vllm.config.lwd.mixed import resolve_lwd_mixed_assets
from vllm.v1.lwd_control.lwd_comm.lwd_id_adapter import unwrap_req_id
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LwdGrammarChunkNotify,
    LwdGrammarStatusNotify,
    LwdRequestNotify,
    lwd_mixed_backend_from_handle,
)
from vllm.v1.lwd_control.lwd_mixed.lwd_grammar_artifacts import (
    LwdGrammarArtifactError,
    LwdGrammarArtifactStore,
)
from vllm.v1.lwd_control.lwd_mixed.lwd_trusted_planner import LwdMixedGrammarError

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.request import Request


class LwdCloudBackendManager(Protocol):
    @property
    def locked_backend(self) -> str | None: ...


class LwdCloudMixedGrammar:
    """Cloud-side artifact ownership and request-scoped grammar status."""

    def __init__(
        self,
        *,
        store: LwdGrammarArtifactStore,
        configured_backend: str,
        manager: LwdCloudBackendManager,
        profile_id: str,
        profile_sha256: str,
    ) -> None:
        if configured_backend not in {"auto", "xgrammar", "guidance"}:
            raise ValueError(
                "mixed structured outputs requires auto, xgrammar, or guidance"
            )
        self.store = store
        self.configured_backend = configured_backend
        self.manager = manager
        self.profile_id = profile_id
        self.profile_sha256 = profile_sha256
        self._pending: dict[str, tuple[LwdPeer, Request]] = {}
        self._connections: dict[str, str] = {}

    @classmethod
    def from_config(
        cls, vllm_config: VllmConfig, manager: LwdCloudBackendManager
    ) -> LwdCloudMixedGrammar:
        from mixed_tokenizer.codec import digest_json
        from mixed_tokenizer.deployment import verify_deployment

        lwd_config = vllm_config.lwd_config
        if lwd_config is None:
            raise ValueError("a mixed structured output cloud requires LWD config")
        model_config = vllm_config.model_config
        assets = resolve_lwd_mixed_assets(
            model_config.model,
            model_config.tokenizer or model_config.model,
            role=lwd_config.role,
            enabled=lwd_config.topology.feature_ctrl.mixed_structured_output,
        )
        if assets is None:
            raise ValueError("mixed structured outputs are disabled on this cloud")
        manifest = verify_deployment(assets.deployment)
        envelope = json.loads(assets.grammar_profile.read_text(encoding="utf-8"))
        payload = envelope["payload"]
        if envelope["sha256"] != digest_json(payload):
            raise ValueError("mixed grammar profile digest mismatch")
        if payload["profile_id"] != manifest["profile_id"]:
            raise ValueError("mixed deployment and grammar profile disagree")
        store = LwdGrammarArtifactStore(
            Path(envs.VLLM_CACHE_ROOT)
            / "lwd_mixed_structured_output"
            / manifest["profile_id"]
            / "cloud",
            max_artifact_bytes=(
                lwd_config.topology.feature_ctrl.mixed_max_artifact_bytes
            ),
        )
        os.environ["MIXED_GRAMMAR_DIRECTORY"] = str(store.directory)
        return cls(
            store=store,
            configured_backend=vllm_config.structured_outputs_config.backend,
            manager=manager,
            profile_id=manifest["profile_id"],
            profile_sha256=envelope["sha256"],
        )

    @property
    def pending(self) -> bool:
        return bool(self._pending)

    def accept_chunk(
        self,
        connection: str,
        handle: str,
        index: int,
        total_bytes: int,
        data: bytes,
        request_id: str,
        prefix_nonce: int,
    ) -> bool:
        return self.store.accept_chunk(
            connection,
            handle,
            index,
            total_bytes,
            data,
            request_id=request_id,
            prefix_nonce=prefix_nonce,
        )

    def pin(self, request_id: str, handle: str, connection: str) -> None:
        backend = lwd_mixed_backend_from_handle(handle)
        if self.configured_backend != "auto" and backend != self.configured_backend:
            raise LwdMixedGrammarError(
                "backend_mismatch",
                f"request requires {backend}, but cloud configured "
                f"{self.configured_backend}",
                locked_backend=self.configured_backend,
            )
        locked = self.manager.locked_backend
        if locked is not None and locked != backend:
            raise LwdMixedGrammarError(
                "backend_locked",
                f"request requires {backend}, but cloud DP locked {locked}",
                locked_backend=locked,
            )
        try:
            self.store.pin(request_id, handle, connection)
        except LwdGrammarArtifactError as exc:
            raise LwdMixedGrammarError(
                exc.error_code, str(exc), locked_backend=locked or ""
            ) from exc
        self._connections[request_id] = connection

    def track(self, peer: LwdPeer, request: Request) -> None:
        self._pending[request.request_id] = (peer, request)

    def poll(self) -> list[tuple[LwdPeer, LwdGrammarStatusNotify]]:
        completed = []
        for request_id, (peer, request) in tuple(self._pending.items()):
            structured = request.structured_output_request
            if structured is None or not structured.is_grammar_ready:
                continue
            error = structured.grammar
            if isinstance(error, Exception):
                status = self.status(request, error=error)
            else:
                status = self.status(request)
            completed.append((peer, status))
            del self._pending[request_id]
        return completed

    def status(
        self,
        request: LwdGrammarChunkNotify | LwdRequestNotify | Request,
        error: Exception | None = None,
    ) -> LwdGrammarStatusNotify:
        locked = self.manager.locked_backend or self.configured_backend
        if locked == "auto":
            locked = ""
        error_code = (
            error.error_code
            if isinstance(error, (LwdGrammarArtifactError, LwdMixedGrammarError))
            else ""
        )
        if (
            error is not None
            and not error_code
            and "locked_backend=" in str(error)
            and self.manager.locked_backend is not None
        ):
            error_code = "backend_locked"
        if error is not None:
            error_code = error_code or "compile_error"
            locked = (
                error.locked_backend
                if isinstance(error, LwdMixedGrammarError)
                else locked
            )
        return LwdGrammarStatusNotify(
            request_id=unwrap_req_id(request.request_id),
            prefix_nonce=getattr(request, "prefix_nonce", None)
            if isinstance(request, (LwdGrammarChunkNotify, LwdRequestNotify))
            else getattr(request, "lwd_prefix_nonce", 0),
            error_code=error_code,
            locked_backend=locked,
            error="" if error is None else str(error),
        )

    def release(self, request_id: str) -> None:
        self._pending.pop(request_id, None)
        self._connections.pop(request_id, None)
        self.store.release(request_id)

    def clear_connection(self, connection: str) -> None:
        for request_id, owner in tuple(self._connections.items()):
            if owner == connection:
                self._pending.pop(request_id, None)
                self._connections.pop(request_id, None)
        self.store.clear_connection(connection)
