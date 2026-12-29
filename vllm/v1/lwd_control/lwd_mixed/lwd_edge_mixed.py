# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import msgspec

from vllm.config.lwd import LwdConnectionId
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LwdCloudParamsNotify,
    LwdEdgeToCloudMessage,
    LwdExtra,
    LwdGrammarChunkNotify,
    LwdGrammarStatusNotify,
    LwdRequestNotify,
    lwd_encode_structured_outputs,
)
from vllm.v1.lwd_control.lwd_mixed.lwd_grammar_upload import (
    LwdGrammarUploadQueue,
)
from vllm.v1.lwd_control.lwd_mixed.lwd_trusted_planner import (
    LwdMixedGrammarError,
    LwdPlannedGrammar,
    LwdTrustedGrammarPlanner,
)

if TYPE_CHECKING:
    from vllm.v1.lwd_control.lwd_mixed.lwd_replay import LwdMixedReplay
    from vllm.v1.request import Request

LwdMixedSend = Callable[[LwdConnectionId, LwdEdgeToCloudMessage, LwdExtra | None], bool]


class LwdEdgeMixedGrammar:
    """Request-scoped trusted compilation and remote readiness on the edge."""

    def __init__(
        self,
        *,
        planner: LwdTrustedGrammarPlanner,
        cloud_params: dict[LwdConnectionId, LwdCloudParamsNotify],
        replay: LwdMixedReplay | None = None,
        send: LwdMixedSend,
        chunk_size: int = 256 * 1024,
    ) -> None:
        self.planner = planner
        self.replay = replay
        self.cloud_params = cloud_params
        self._send = send
        self._pending_notifies: dict[
            str, tuple[LwdConnectionId, LwdRequestNotify, LwdExtra | None]
        ] = {}
        self._uploads = LwdGrammarUploadQueue(
            send_chunk=self._send_chunk,
            send_request=self._send_request,
            chunk_size=chunk_size,
        )

    def close(self) -> None:
        try:
            self.planner.close()
        finally:
            if self.replay is not None:
                self.replay.close()

    @property
    def pending(self) -> bool:
        return self._uploads.pending

    def prepare(
        self, request: Request, connection: LwdConnectionId
    ) -> LwdPlannedGrammar:
        params = request.sampling_params
        structured = None if params is None else params.structured_outputs
        if structured is None:
            raise LwdMixedGrammarError("invalid_request", "missing structured output")
        cloud = self.cloud_params.get(connection)
        if cloud is None:
            raise LwdMixedGrammarError(
                "cloud_unavailable", f"no cloud parameters for {connection}"
            )
        planned = self.planner.plan(structured, connection, cloud)
        if self.replay is not None:
            try:
                grammar = self.replay.compile(request, planned)
            except Exception as exc:
                raise LwdMixedGrammarError(
                    "replay_compile_error",
                    f"failed to create request-local replay matcher: {exc}",
                    locked_backend=planned.backend,
                ) from exc
            structured_request = request.structured_output_request
            assert structured_request is not None
            structured_request.replay_grammar = grammar
        return planned

    def validate_cloud(self, connection: LwdConnectionId) -> None:
        cloud = self.cloud_params.get(connection)
        if cloud is None:
            raise LwdMixedGrammarError(
                "cloud_unavailable", f"no cloud parameters for {connection}"
            )
        self.planner.validate_cloud(cloud)

    def submit(
        self,
        request: Request,
        connection: LwdConnectionId,
        payload: bytes,
        notify: LwdRequestNotify,
        extra: LwdExtra | None = None,
    ) -> None:
        params = request.sampling_params
        assert params is not None and params.structured_outputs is not None
        notify.structured_outputs = lwd_encode_structured_outputs(
            params.structured_outputs, mixed=True
        )
        self._pending_notifies[request.request_id] = (connection, notify, extra)
        try:
            self._uploads.submit(
                connection,
                request.request_id,
                notify.structured_outputs,
                payload,
                notify.prefix_nonce,
            )
        except Exception:
            self._pending_notifies.pop(request.request_id, None)
            raise

    def pump(self) -> int:
        return self._uploads.pump()

    def cancel(self, request_id: str) -> None:
        self._pending_notifies.pop(request_id, None)
        self._uploads.cancel(request_id)

    def clear_connection(self, connection: LwdConnectionId) -> None:
        self._uploads.clear_connection(connection)
        for request_id, (owner, _, _) in tuple(self._pending_notifies.items()):
            if owner == connection:
                del self._pending_notifies[request_id]

    def handle_status(
        self,
        connection: LwdConnectionId,
        status: LwdGrammarStatusNotify,
        requests: dict[str, Request],
    ) -> bool:
        # The lock is per cloud DP and never flips once set, so learn it from
        # any backend_locked status even when its request is already gone or
        # still parked outside the scheduler: the next request routes by it.
        if status.error_code == "backend_locked" and status.locked_backend in {
            "xgrammar",
            "guidance",
        }:
            cloud = self.cloud_params.get(connection)
            if cloud is not None:
                self.cloud_params[connection] = msgspec.structs.replace(
                    cloud, structured_output_locked_backend=status.locked_backend
                )
        request = requests.get(status.request_id)
        if request is None:
            return False
        structured = request.structured_output_request
        if structured is None or not structured.uses_remote_grammar:
            return False
        if status.prefix_nonce != getattr(request, "lwd_prefix_nonce", 0):
            return False
        if not status.error_code and not status.error:
            return structured.mark_remote_grammar_ready()
        error = LwdMixedGrammarError(
            status.error_code or "compile_error",
            status.error or "cloud grammar compilation failed",
            locked_backend=status.locked_backend,
        )
        return structured.fail_remote_grammar(error)

    def _send_chunk(
        self,
        connection: LwdConnectionId,
        request_id: str,
        handle: str,
        index: int,
        total_bytes: int,
        prefix_nonce: int,
        data: bytes,
    ) -> bool:
        return self._send(
            connection,
            LwdGrammarChunkNotify(
                handle=handle,
                index=index,
                total_bytes=total_bytes,
                data=data,
                request_id=request_id,
                prefix_nonce=prefix_nonce,
            ),
            None,
        )

    def _send_request(
        self, connection: LwdConnectionId, request_id: str, handle: str
    ) -> bool:
        pending = self._pending_notifies.get(request_id)
        if pending is None or pending[0] != connection:
            return True
        owner, notify, extra = pending
        if notify.structured_outputs != handle:
            raise ValueError("mixed grammar request handle changed during upload")
        if not self._send(owner, notify, extra):
            return False
        del self._pending_notifies[request_id]
        return True
