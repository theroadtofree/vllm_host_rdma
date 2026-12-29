# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from vllm.config.lwd import LwdConnectionId
from vllm.v1.lwd_control.lwd_comm.lwd_messages import lwd_mixed_backend_from_handle

LwdChunkSender = Callable[[LwdConnectionId, str, str, int, int, int, bytes], bool]
LwdRequestSender = Callable[[LwdConnectionId, str, str], bool]


@dataclass
class _LwdUpload:
    connection: LwdConnectionId
    request_id: str
    prefix_nonce: int
    handle: str
    payload: bytes
    offset: int = 0
    index: int = 0


class LwdGrammarUploadQueue:
    """Engine-thread chunk pump with sender backpressure and content reuse."""

    def __init__(
        self,
        *,
        send_chunk: LwdChunkSender,
        send_request: LwdRequestSender,
        chunk_size: int = 256 * 1024,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("mixed grammar chunk size must be positive")
        self._send_chunk = send_chunk
        self._send_request = send_request
        self.chunk_size = chunk_size
        self._uploads: deque[_LwdUpload] = deque()
        self._requests: dict[str, _LwdUpload] = {}
        self._known: set[tuple[LwdConnectionId, str]] = set()

    @property
    def pending(self) -> bool:
        return bool(self._uploads)

    def submit(
        self,
        connection: LwdConnectionId,
        request_id: str,
        handle: str,
        payload: bytes,
        prefix_nonce: int = 0,
    ) -> None:
        lwd_mixed_backend_from_handle(handle)
        if request_id in self._requests:
            raise ValueError(f"duplicate mixed grammar request: {request_id}")
        upload = _LwdUpload(connection, request_id, prefix_nonce, handle, payload)
        self._requests[request_id] = upload
        if (connection, handle) in self._known:
            upload.offset = len(payload)
            if self._send_request(connection, request_id, handle):
                del self._requests[request_id]
                return
        self._uploads.append(upload)

    def cancel(self, request_id: str) -> None:
        upload = self._requests.pop(request_id, None)
        if upload is not None:
            self._uploads = deque(
                item for item in self._uploads if item.request_id != request_id
            )

    def clear_connection(self, connection: LwdConnectionId) -> None:
        self._known = {item for item in self._known if item[0] != connection}
        self._uploads = deque(
            item for item in self._uploads if item.connection != connection
        )
        self._requests = {
            request_id: upload
            for request_id, upload in self._requests.items()
            if upload.connection != connection
        }

    def pump(self, max_chunks: int = 4) -> int:
        if max_chunks <= 0:
            raise ValueError("mixed grammar pump budget must be positive")
        sent = 0
        while self._uploads and sent < max_chunks:
            upload = self._uploads[0]
            if upload.offset < len(upload.payload):
                end = min(upload.offset + self.chunk_size, len(upload.payload))
                if not self._send_chunk(
                    upload.connection,
                    upload.request_id,
                    upload.handle,
                    upload.index,
                    len(upload.payload),
                    upload.prefix_nonce,
                    upload.payload[upload.offset : end],
                ):
                    break
                upload.offset = end
                upload.index += 1
                sent += 1
                if upload.offset != len(upload.payload):
                    self._uploads.rotate(-1)
                    continue
            if not self._send_request(
                upload.connection, upload.request_id, upload.handle
            ):
                break
            self._uploads.popleft()
            self._known.add((upload.connection, upload.handle))
            del self._requests[upload.request_id]
        return sent
