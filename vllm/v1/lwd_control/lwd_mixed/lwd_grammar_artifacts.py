# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import hmac
import os
import sys
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from vllm.v1.lwd_control.lwd_comm.lwd_messages import lwd_mixed_backend_from_handle

DEFAULT_MAX_ARTIFACT_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_REASSEMBLY_BYTES = 32 * 1024 * 1024
_MAX_REMEMBERED_REJECTIONS = 64


class LwdGrammarArtifactError(ValueError):
    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


def validate_grammar_artifact(raw: bytes, handle: str) -> None:
    from mixed_tokenizer.codec import (
        digest_json,
        parse_json,
        require_keys,
        require_sha256,
    )

    try:
        backend = lwd_mixed_backend_from_handle(handle)
        if backend == "guidance":
            digest = hashlib.sha256(raw).hexdigest()
            if not hmac.compare_digest(handle.split("_", 1)[1], digest):
                raise LwdGrammarArtifactError(
                    "invalid_artifact", "grammar artifact digest mismatch"
                )
            return
        envelope = require_keys(
            parse_json(raw), {"payload", "sha256"}, "grammar envelope"
        )
        declared = require_sha256(envelope["sha256"], "grammar envelope checksum")
        digest = digest_json(envelope["payload"])
    except (KeyError, TypeError, ValueError) as exc:
        raise LwdGrammarArtifactError(
            "invalid_artifact", f"invalid grammar artifact: {exc}"
        ) from exc
    if not hmac.compare_digest(declared, digest) or not hmac.compare_digest(
        handle.split("_", 1)[1], digest
    ):
        raise LwdGrammarArtifactError(
            "invalid_artifact", "grammar artifact digest mismatch"
        )


@dataclass
class _LwdAssembly:
    total_bytes: int
    data: bytearray = field(default_factory=bytearray)
    next_index: int = 0


class LwdGrammarArtifactStore:
    """Request-pinned, content-addressed grammar files on the cloud engine."""

    def __init__(
        self,
        directory: str | Path,
        *,
        max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
        max_reassembly_bytes: int | None = None,
        max_cached_bytes: int | None = None,
    ) -> None:
        if max_reassembly_bytes is None:
            max_reassembly_bytes = max(
                DEFAULT_MAX_REASSEMBLY_BYTES, 2 * max_artifact_bytes
            )
        if max_cached_bytes is None:
            max_cached_bytes = max(256 * 1024 * 1024, max_artifact_bytes)
        if min(max_artifact_bytes, max_reassembly_bytes, max_cached_bytes) <= 0:
            raise ValueError("mixed grammar storage limits must be positive")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_artifact_bytes = max_artifact_bytes
        self.max_reassembly_bytes = max_reassembly_bytes
        self.max_cached_bytes = max_cached_bytes
        self._assemblies: dict[tuple[str, str, str, int], _LwdAssembly] = {}
        self._pins: dict[str, tuple[str, str]] = {}
        self._cache: OrderedDict[str, int] = OrderedDict()
        # First upload rejection per handle: the chunk pump keeps sending
        # after a rejected chunk, so the edge only learns the real reason at
        # pin time. Without it every rejection surfaces as missing_handle.
        self._rejections: dict[str, LwdGrammarArtifactError] = {}
        for path in self.directory.glob("[ml]gram_*.json"):
            handle = path.stem
            try:
                lwd_mixed_backend_from_handle(handle)
            except ValueError:
                continue
            if path.is_file():
                self._cache[handle] = path.stat().st_size

    def _path(self, handle: str) -> Path:
        lwd_mixed_backend_from_handle(handle)
        return self.directory / f"{handle}.json"

    def contains(self, handle: str) -> bool:
        path = self._path(handle)
        present = path.is_file()
        if present:
            self._cache[handle] = path.stat().st_size
            self._cache.move_to_end(handle)
        return present

    def accept_chunk(
        self,
        connection: str,
        handle: str,
        index: int,
        total_bytes: int,
        data: bytes,
        *,
        request_id: str = "",
        prefix_nonce: int = 0,
    ) -> bool:
        self._path(handle)
        key = (connection, handle, request_id, prefix_nonce)
        try:
            return self._accept_chunk(key, index, total_bytes, data)
        except Exception:
            self._assemblies.pop(key, None)
            self._remember_rejection(handle)
            raise

    def _remember_rejection(self, handle: str) -> None:
        # The first rejection holds the root cause; later chunks of the same
        # failed upload fail with sequence errors that only echo it.
        error = sys.exc_info()[1]
        if handle in self._rejections or not isinstance(error, LwdGrammarArtifactError):
            return
        self._rejections[handle] = error
        while len(self._rejections) > _MAX_REMEMBERED_REJECTIONS:
            self._rejections.pop(next(iter(self._rejections)))

    def _accept_chunk(
        self,
        key: tuple[str, str, str, int],
        index: int,
        total_bytes: int,
        data: bytes,
    ) -> bool:
        handle = key[1]
        if not 0 < total_bytes <= self.max_artifact_bytes:
            raise LwdGrammarArtifactError("too_large", "grammar artifact is too large")
        assembly = self._assemblies.get(key)
        if assembly is None:
            if index != 0:
                raise LwdGrammarArtifactError(
                    "invalid_artifact", "grammar chunk index is not contiguous"
                )
            in_flight = sum(len(item.data) for item in self._assemblies.values())
            if in_flight + total_bytes > self.max_reassembly_bytes:
                raise LwdGrammarArtifactError(
                    "too_large", "grammar reassembly memory limit exceeded"
                )
            assembly = _LwdAssembly(total_bytes)
            self._assemblies[key] = assembly
        if assembly.total_bytes != total_bytes or index != assembly.next_index:
            raise LwdGrammarArtifactError(
                "invalid_artifact", "grammar chunk sequence is inconsistent"
            )
        if not data or len(assembly.data) + len(data) > total_bytes:
            raise LwdGrammarArtifactError(
                "invalid_artifact", "grammar chunk exceeds the declared size"
            )
        assembly.data.extend(data)
        assembly.next_index += 1
        if len(assembly.data) != total_bytes:
            return False
        raw = bytes(assembly.data)
        validate_grammar_artifact(raw, handle)
        self._publish(handle, raw)
        del self._assemblies[key]
        return True

    def _publish(self, handle: str, raw: bytes) -> None:
        path = self._path(handle)
        if path.exists():
            if not path.is_file() or path.read_bytes() != raw:
                raise LwdGrammarArtifactError(
                    "invalid_artifact", "published grammar content differs"
                )
        else:
            descriptor, temporary_name = tempfile.mkstemp(
                dir=self.directory, prefix=f".{handle}.", suffix=".tmp"
            )
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary_name, path)
            except Exception:
                Path(temporary_name).unlink(missing_ok=True)
                raise
        self._cache[handle] = len(raw)
        self._cache.move_to_end(handle)
        self._rejections.pop(handle, None)
        self.evict()

    def pin(self, request_id: str, handle: str, connection: str = "") -> None:
        if not self.contains(handle):
            rejection = self._rejections.get(handle)
            if rejection is not None:
                raise rejection
            raise LwdGrammarArtifactError(
                "missing_handle", "serialized grammar handle is not cached"
            )
        self._pins[request_id] = (connection, handle)

    def release(self, request_id: str) -> None:
        self._pins.pop(request_id, None)
        self.evict()

    def clear_connection(self, connection: str) -> None:
        self._assemblies = {
            key: value
            for key, value in self._assemblies.items()
            if key[0] != connection
        }
        for request_id, (owner, _) in tuple(self._pins.items()):
            if owner == connection:
                del self._pins[request_id]
        self.evict()

    def evict(self) -> None:
        pinned = {handle for _, handle in self._pins.values()}
        while sum(self._cache.values()) > self.max_cached_bytes:
            candidate = next(
                (handle for handle in self._cache if handle not in pinned), None
            )
            if candidate is None:
                return
            self._cache.pop(candidate)
            self._path(candidate).unlink(missing_ok=True)
