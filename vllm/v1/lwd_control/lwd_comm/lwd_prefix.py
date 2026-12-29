# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Wire protocol for privacy-preserving edge-cloud prefix negotiation.

Derived from the reference branch's ``edge_cloud/prefix_protocol.py``; class
names are renamed to the local ``Lwd*`` convention, logic unchanged.  The
protocol intentionally uses ordinary OpenAI chat messages and response
headers so an unmodified OpenAI-compatible gateway can forward and account
for the internal request while the prompt stays on the edge.
"""

from __future__ import annotations

import hashlib
import hmac
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol

import pybase64 as base64

if TYPE_CHECKING:
    from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_protocol import (
        LwdCloudMembership,
    )

PROTOCOL_VERSION = "edge-cloud-prefix-v1"
PROTOCOL_VERSION_MM = "edge-cloud-prefix-v2"
PROBE_HEADROOM_S = 5.0
LWD_REQUEST_EXECUTION_TIMEOUT_S = 600.0
LWD_REQUEST_EXECUTION_PER_TOKEN_S = 1.0
BLOCK_HASH_PREFIX = "ecb1:"
TAIL_HASH_PREFIX = "ec" + "t1:"
DIGEST_SIZE = hashlib.sha256().digest_size

FALLBACK_TENANT_KEY = bytes.fromhex(
    "5b62590e8f2efd51941b1cb38ed71e688cabc9bfc2653174700397a18c915164"
)
"""Escape-hatch tenant key when prefix caching is on but the edge has no
usable tenant_key_file.

A 32-byte random value with no meaning; it is NOT a secret. Every edge that
falls back to it shares one HMAC domain, so prefix reuse is only sound within
a single non-production / emergency deployment. Provision a real
tenant_key_file before production use.
"""

HEADER_PROTOCOL = "X-Edge-Cloud-Protocol"
HEADER_REQUEST_ID = "X-Edge-Cloud-Request-ID"
HEADER_EDGE_ID = "X-Edge-Cloud-Edge-Id"
HEADER_INSTANCE_ID = "X-Edge-Cloud-Instance-ID"
HEADER_BLOCK_SIZE = "X-Edge-Cloud-Block-Size"
HEADER_HIT_BLOCKS = "X-Edge-Cloud-Prefix-Hit-Blocks"
HEADER_HIT_TOKENS = "X-Edge-Cloud-Prefix-Hit-Tokens"
HEADER_ALIGNMENT_TOKENS = "X-Edge-Cloud-Alignment-Tokens"
HEADER_MM_ABI = "X-Edge-Cloud-MM-ABI"
HEADER_CLOUD_ID = "X-Edge-Cloud-Cloud-Id"
HEADER_PROMPT_TOKENS = "X-Edge-Cloud-Prompt-Tokens"
HEADER_ENGINE_INDEX = "X-Edge-Cloud-Engine-Index"
HEADER_PROBE_NONCE = "X-Lwd-Probe-Nonce"
HEADER_USAGE_EXECUTION_TIMEOUT_MS = "X-Lwd-Usage-Execution-Timeout-Ms"

_PROBE_RESULT_HEADERS = {
    "request_id": HEADER_REQUEST_ID,
    "instance_id": HEADER_INSTANCE_ID,
    "block_size": HEADER_BLOCK_SIZE,
    "hit_blocks": HEADER_HIT_BLOCKS,
    "hit_tokens": HEADER_HIT_TOKENS,
    "alignment_tokens": HEADER_ALIGNMENT_TOKENS,
    "cloud_id": HEADER_CLOUD_ID,
    "engine_index": HEADER_ENGINE_INDEX,
}

_FULL_BLOCK_DOMAIN = b"\x01"
_TAIL_BLOCK_DOMAIN = b"\x02"
_MEDIA_BLOCK_DOMAIN = b"\x04"
_MEDIA_TAIL_BLOCK_DOMAIN = b"\x05"
_UINT32 = struct.Struct(">I")

# Multimodal ABI modality IDs: image=1, video=2; audio is reserved for later.
# This mapping must not change at runtime.
_MODALITY_IDS = MappingProxyType({"image": 1, "video": 2})


class _MediaItem(Protocol):
    """Duck-typed media identity; the protocol layer stays stdlib-only."""

    modality: str
    digest: bytes
    offset: int
    length: int


def encode_digest(digest: bytes) -> str:
    """Encode a digest as unpadded base64url for the wire protocol."""
    if len(digest) != DIGEST_SIZE:
        raise ValueError(f"digest must contain {DIGEST_SIZE} bytes")
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def decode_digest(value: str) -> bytes:
    try:
        raw = value.encode("ascii")
        digest = base64.b64decode(
            raw + b"=" * (-len(raw) % 4), altchars=b"-_", validate=True
        )
    except (UnicodeEncodeError, ValueError) as exc:
        raise ValueError("invalid base64url digest") from exc
    if len(digest) != DIGEST_SIZE:
        raise ValueError(f"digest must contain {DIGEST_SIZE} bytes")
    return digest


def _parse_ascii_decimal(name: str, value: str) -> int:
    """Parse a non-negative ASCII decimal header without int() extensions."""
    if not isinstance(value, str) or not (value.isascii() and value.isdecimal()):
        raise ValueError(f"{name} must be a non-negative ASCII decimal integer")
    return int(value)


def _encode_tokens(token_ids: Sequence[int]) -> bytes:
    encoded = bytearray()
    for token_id in token_ids:
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError("token IDs must be integers")
        if not 0 <= token_id <= 0xFFFFFFFF:
            raise ValueError("token IDs must fit in an unsigned 32-bit integer")
        encoded.extend(_UINT32.pack(token_id))
    return bytes(encoded)


@dataclass(frozen=True)
class LwdPrefixManifest:
    """Opaque hash chain sent from an edge to a cloud endpoint."""

    request_id: str
    prompt_tokens: int
    block_size: int
    full_block_hashes: tuple[bytes, ...]
    tail_hash: bytes | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if self.prompt_tokens < 0:
            raise ValueError("prompt_tokens must not be negative")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        expected_blocks = self.prompt_tokens // self.block_size
        if len(self.full_block_hashes) != expected_blocks:
            raise ValueError(
                "full block hash count does not match prompt_tokens and block_size"
            )
        for digest in self.full_block_hashes:
            if len(digest) != DIGEST_SIZE:
                raise ValueError(f"digest must contain {DIGEST_SIZE} bytes")
        has_partial_tail = self.prompt_tokens % self.block_size != 0
        if has_partial_tail != (self.tail_hash is not None):
            raise ValueError("tail_hash must be present exactly for a partial block")
        if self.tail_hash is not None and len(self.tail_hash) != DIGEST_SIZE:
            raise ValueError(f"tail digest must contain {DIGEST_SIZE} bytes")

    @property
    def full_block_count(self) -> int:
        return len(self.full_block_hashes)

    def to_messages(self) -> list[dict[str, str]]:
        messages = [
            {"role": "user", "content": BLOCK_HASH_PREFIX + encode_digest(d)}
            for d in self.full_block_hashes
        ]
        if self.tail_hash is not None:
            messages.append(
                {
                    "role": "user",
                    "content": TAIL_HASH_PREFIX + encode_digest(self.tail_hash),
                }
            )
        return messages

    def to_headers(self) -> dict[str, str]:
        """Return headers required by the edge-to-cloud request protocol.

        ``prompt_tokens`` travels only in headers because gateway DTO
        conversion strips non-standard body fields. It is therefore part of
        the manifest rather than caller-supplied metadata."""
        return {
            HEADER_PROTOCOL: PROTOCOL_VERSION,
            HEADER_REQUEST_ID: self.request_id,
            HEADER_BLOCK_SIZE: str(self.block_size),
            HEADER_PROMPT_TOKENS: str(self.prompt_tokens),
        }

    @classmethod
    def from_openai_request(
        cls, headers: Mapping[str, str], body: Mapping[str, Any]
    ) -> LwdPrefixManifest:
        normalized_headers = {k.lower(): v for k, v in headers.items()}

        def required_header(name: str) -> str:
            try:
                return normalized_headers[name.lower()]
            except KeyError as exc:
                raise ValueError(f"missing required header {name}") from exc

        protocol = required_header(HEADER_PROTOCOL)
        if protocol != PROTOCOL_VERSION:
            raise ValueError(f"unsupported edge-cloud protocol {protocol!r}")
        request_id = required_header(HEADER_REQUEST_ID)
        try:
            block_size = _parse_ascii_decimal(
                HEADER_BLOCK_SIZE, required_header(HEADER_BLOCK_SIZE)
            )
        except ValueError as exc:
            raise ValueError("edge-cloud block size must be an integer") from exc

        messages = body.get("messages")
        if not isinstance(messages, list):
            raise ValueError("messages must be a list")
        full_hashes: list[bytes] = []
        tail_hash: bytes | None = None
        for index, message in enumerate(messages):
            if not isinstance(message, Mapping) or message.get("role") != "user":
                raise ValueError("every manifest message must have role=user")
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError("every manifest message must have string content")
            if content.startswith(BLOCK_HASH_PREFIX):
                if tail_hash is not None:
                    raise ValueError("a full block hash cannot follow the tail hash")
                full_hashes.append(decode_digest(content[len(BLOCK_HASH_PREFIX) :]))
            elif content.startswith(TAIL_HASH_PREFIX):
                if tail_hash is not None or index != len(messages) - 1:
                    raise ValueError("the tail hash must be the final unique message")
                tail_hash = decode_digest(content[len(TAIL_HASH_PREFIX) :])
            else:
                raise ValueError("message content is not an edge-cloud hash")

        # Read prompt_tokens only from headers because gateways may strip
        # non-standard body fields. Require strict ASCII decimal digits:
        # int() also accepts signs, whitespace, underscores, and non-ASCII
        # digits, which would weaken manifest length/hash consistency checks.
        prompt_tokens_raw = normalized_headers.get(HEADER_PROMPT_TOKENS.lower())
        if prompt_tokens_raw is None:
            raise ValueError(f"missing required header {HEADER_PROMPT_TOKENS}")
        if not (prompt_tokens_raw.isascii() and prompt_tokens_raw.isdecimal()):
            raise ValueError(f"{HEADER_PROMPT_TOKENS} must be a non-negative integer")
        prompt_tokens_value = int(prompt_tokens_raw)
        return cls(
            request_id=request_id,
            prompt_tokens=prompt_tokens_value,
            block_size=block_size,
            full_block_hashes=tuple(full_hashes),
            tail_hash=tail_hash,
        )


class LwdPrefixHasher:
    """Build a tenant-scoped HMAC-SHA256 chain at KV block boundaries."""

    def __init__(
        self,
        tenant_key: bytes,
        block_size: int,
        processor_fingerprint: bytes | None = None,
    ) -> None:
        if len(tenant_key) < 16:
            raise ValueError("tenant_key must contain at least 16 bytes")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if (
            processor_fingerprint is not None
            and len(processor_fingerprint) != DIGEST_SIZE
        ):
            raise ValueError(f"processor_fingerprint must contain {DIGEST_SIZE} bytes")
        self._tenant_key = tenant_key
        self.block_size = block_size
        self._processor_fingerprint = processor_fingerprint
        self._seed = hmac.digest(tenant_key, PROTOCOL_VERSION.encode(), "sha256")

    @staticmethod
    def _validate_media_items(
        media_items: Sequence[_MediaItem], prompt_tokens: int
    ) -> tuple[tuple[str, bytes, int, int], ...]:
        validated: list[tuple[str, bytes, int, int]] = []
        for item in media_items:
            if item.modality not in _MODALITY_IDS:
                raise ValueError(f"unsupported media modality {item.modality!r}")
            if len(item.digest) != DIGEST_SIZE:
                raise ValueError(f"media digest must contain {DIGEST_SIZE} bytes")
            if item.offset < 0:
                raise ValueError("media offset must not be negative")
            if item.length <= 0:
                raise ValueError("media length must be positive")
            if item.offset + item.length > prompt_tokens:
                raise ValueError("media item range exceeds the prompt length")
            validated.append((item.modality, item.digest, item.offset, item.length))
        validated.sort(key=lambda entry: entry[2])
        previous_end = 0
        for _, _, offset, length in validated:
            if offset < previous_end:
                raise ValueError("media item ranges must not overlap")
            previous_end = offset + length
        return tuple(validated)

    def _encode_media_fields(
        self, covered_items: Sequence[tuple[str, bytes, int, int]]
    ) -> bytes:
        fingerprint = self._processor_fingerprint
        assert fingerprint is not None
        encoded = bytearray(fingerprint)
        encoded.extend(_UINT32.pack(len(covered_items)))
        for modality, digest, offset, length in covered_items:
            encoded.append(_MODALITY_IDS[modality])
            encoded.extend(digest)
            encoded.extend(_UINT32.pack(offset))
            encoded.extend(_UINT32.pack(length))
        return bytes(encoded)

    @staticmethod
    def _covered_media_items(
        validated_items: tuple[tuple[str, bytes, int, int], ...],
        block_start: int,
        block_end: int,
    ) -> list[tuple[str, bytes, int, int]]:
        return [
            item
            for item in validated_items
            if item[2] < block_end and block_start < item[2] + item[3]
        ]

    def chain_extend(
        self,
        prev_chain: Sequence[bytes],
        token_ids: Sequence[int],
    ) -> list[bytes]:
        """Incrementally extend an append-only chain with newly full blocks.

        ``prev_chain`` contains existing full-block hashes (its last element is
        the chained parent; an empty chain uses the seed). ``token_ids`` is the
        complete prompt-plus-generation sequence. Only newly completed blocks
        in [len(prev_chain) * block_size, N) are hashed, and only their new
        digests are returned. This uses exactly the same domain separators and
        parent chaining as ``build_manifest``, so incremental and full rebuilds
        produce identical chains.

        Only the text path is supported (no ``media_items``): generated-segment
        chains have no multimodal coverage items. Callers with media must use
        ``build_manifest`` for a full rebuild."""
        full_total = len(token_ids) // self.block_size
        done = len(prev_chain)
        if full_total <= done:
            return []
        parent = prev_chain[-1] if prev_chain else self._seed
        region = token_ids[done * self.block_size : full_total * self.block_size]
        token_bytes = _encode_tokens(region)
        encoded_block_size = _UINT32.pack(self.block_size)
        out: list[bytes] = []
        for index in range(full_total - done):
            start = index * self.block_size * _UINT32.size
            block_bytes = token_bytes[start : start + self.block_size * _UINT32.size]
            parent = hmac.digest(
                self._tenant_key,
                _FULL_BLOCK_DOMAIN + parent + encoded_block_size + block_bytes,
                "sha256",
            )
            out.append(parent)
        return out

    def build_manifest(
        self,
        request_id: str,
        prompt_token_ids: Sequence[int],
        media_items: Sequence[_MediaItem] = (),
    ) -> LwdPrefixManifest:
        prompt_tokens = len(prompt_token_ids)
        validated_items = self._validate_media_items(media_items, prompt_tokens)
        if validated_items and self._processor_fingerprint is None:
            raise ValueError(
                "processor_fingerprint is required when media items are present"
            )

        token_bytes = _encode_tokens(prompt_token_ids)
        parent = self._seed
        full_hashes: list[bytes] = []
        full_count = prompt_tokens // self.block_size
        encoded_block_size = _UINT32.pack(self.block_size)

        for index in range(full_count):
            block_start = index * self.block_size
            block_end = block_start + self.block_size
            start = block_start * _UINT32.size
            end = start + self.block_size * _UINT32.size
            block_bytes = token_bytes[start:end]
            covered = self._covered_media_items(validated_items, block_start, block_end)
            if covered:
                message = (
                    _MEDIA_BLOCK_DOMAIN
                    + parent
                    + encoded_block_size
                    + block_bytes
                    + self._encode_media_fields(covered)
                )
            else:
                message = _FULL_BLOCK_DOMAIN + parent + encoded_block_size + block_bytes
            parent = hmac.digest(self._tenant_key, message, "sha256")
            full_hashes.append(parent)

        remainder = prompt_tokens % self.block_size
        tail_hash = None
        if remainder:
            tail_start = full_count * self.block_size
            tail_bytes = token_bytes[tail_start * _UINT32.size :]
            covered = self._covered_media_items(
                validated_items, tail_start, prompt_tokens
            )
            if covered:
                message = (
                    _MEDIA_TAIL_BLOCK_DOMAIN
                    + parent
                    + _UINT32.pack(remainder)
                    + tail_bytes
                    + self._encode_media_fields(covered)
                )
            else:
                message = (
                    _TAIL_BLOCK_DOMAIN + parent + _UINT32.pack(remainder) + tail_bytes
                )
            tail_hash = hmac.digest(self._tenant_key, message, "sha256")

        return LwdPrefixManifest(
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            block_size=self.block_size,
            full_block_hashes=tuple(full_hashes),
            tail_hash=tail_hash,
        )


@dataclass(frozen=True)
class LwdProbeResult:
    """Cloud instance selection and reserved prefix returned to the edge."""

    request_id: str
    instance_id: str
    block_size: int
    hit_blocks: int
    hit_tokens: int
    # Cloud-side hit alignment (coordinator.cache_hit_alignment_tokens): a
    # compressed-state boundary such as 128 for fine-grained deployments, or
    # the scheduler LCM otherwise. The edge rounds probe hits down to it and
    # re-chunks for mamba alignment. Zero means unadvertised (legacy cloud or
    # degraded mode), so the edge does not re-chunk.
    alignment_tokens: int = 0
    # Cloud ID in the routing reply: filled by the central scheduler/gateway
    # for multi-cloud routing; None means one cloud or routing disabled.
    cloud_id: int | str | None = None
    # Cloud-local DP placement. None means unknown until the direct listener
    # or gateway startup message identifies the serving DP.
    engine_index: int | None = None
    cloud_membership: LwdCloudMembership | None = None

    def __post_init__(self) -> None:
        if not self.request_id or not self.instance_id:
            raise ValueError("request_id and instance_id must not be empty")
        if self.block_size <= 0 or self.hit_blocks < 0 or self.hit_tokens < 0:
            raise ValueError("invalid prefix hit values")
        if self.hit_tokens != self.hit_blocks * self.block_size:
            raise ValueError("hit_tokens must equal hit_blocks * block_size")
        if self.alignment_tokens < 0:
            raise ValueError("alignment_tokens must not be negative")
        if self.engine_index is not None and self.engine_index < 0:
            raise ValueError("engine_index must not be negative")

    def _wire_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "request_id": self.request_id,
            "instance_id": self.instance_id,
            "block_size": self.block_size,
            "hit_blocks": self.hit_blocks,
            "hit_tokens": self.hit_tokens,
            "alignment_tokens": self.alignment_tokens,
        }
        if self.engine_index is not None:
            fields["engine_index"] = self.engine_index
        if self.cloud_id is not None:
            fields["cloud_id"] = self.cloud_id
        return fields

    def to_headers(self) -> dict[str, str]:
        return {HEADER_PROTOCOL: PROTOCOL_VERSION} | {
            _PROBE_RESULT_HEADERS[name]: str(value)
            for name, value in self._wire_fields().items()
        }

    def to_control_message(
        self, protocol: str = PROTOCOL_VERSION, mm_abi: str | None = None
    ) -> dict[str, Any]:
        """Build the JSON object carried inside an OpenAI delta.content.

        In SSE mode, probe results use delta.content rather than response
        headers because gateway DTO conversion preserves the message body but
        may drop response headers."""
        message: dict[str, Any] = {
            "type": "edge_cloud_probe",
            "protocol": protocol,
            **self._wire_fields(),
        }
        if mm_abi is not None:
            message["mm_abi"] = mm_abi
        if self.cloud_membership is not None:
            message["cloud_membership"] = self.cloud_membership.to_dict()
        return message

    @classmethod
    def from_control_message(cls, message: Mapping[str, Any]) -> LwdProbeResult:
        """Validate a direct-DP probe payload with explicit DP identity."""
        return cls._from_control_message(message, require_identity=True)

    @classmethod
    def from_gateway_control_message(cls, message: Mapping[str, Any]) -> LwdProbeResult:
        """Validate a gateway payload, allowing unambiguous identity inference."""
        return cls._from_control_message(message, require_identity=False)

    @classmethod
    def _from_control_message(
        cls, message: Mapping[str, Any], *, require_identity: bool
    ) -> LwdProbeResult:
        """Validate the probe payload from an SSE delta.content JSON object."""
        if message.get("type") != "edge_cloud_probe":
            raise ValueError("expected an edge_cloud_probe control message")
        for name in ("request_id", "instance_id"):
            if not isinstance(message.get(name), str):
                raise ValueError(f"probe {name} must be a string")
        for name in ("block_size", "hit_blocks", "hit_tokens"):
            if type(message.get(name)) is not int:
                raise ValueError(f"probe {name} must be an integer")
        cloud_id = message.get("cloud_id")
        if cloud_id is None and require_identity:
            raise ValueError("probe cloud_id is required")
        if cloud_id is not None and not (
            (type(cloud_id) is int and cloud_id >= 0)
            or (isinstance(cloud_id, str) and bool(cloud_id))
        ):
            raise ValueError("probe cloud_id must be a non-negative integer or name")
        engine_index = message.get("engine_index")
        if engine_index is None and require_identity:
            raise ValueError("probe engine_index is required")
        if engine_index is not None and (
            type(engine_index) is not int or engine_index < 0
        ):
            raise ValueError("probe engine_index must be a non-negative integer")
        alignment_tokens = message.get("alignment_tokens", 0)
        if type(alignment_tokens) is not int or alignment_tokens < 0:
            raise ValueError("probe alignment_tokens must be a non-negative integer")
        membership_raw = message.get("cloud_membership")
        cloud_membership = None
        if membership_raw is not None:
            from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_protocol import (
                LwdCloudMembership,
            )

            cloud_membership = LwdCloudMembership.from_dict(membership_raw)
        return cls(
            request_id=message["request_id"],
            instance_id=message["instance_id"],
            block_size=message["block_size"],
            hit_blocks=message["hit_blocks"],
            hit_tokens=message["hit_tokens"],
            alignment_tokens=alignment_tokens,
            cloud_id=cloud_id,
            engine_index=engine_index,
            cloud_membership=cloud_membership,
        )

    @classmethod
    def from_headers(
        cls, headers: Mapping[str, str], *, named_identities: bool = False
    ) -> LwdProbeResult:
        """Parse direct-DP headers; gateway handshakes use content instead."""
        values = {k.lower(): v for k, v in headers.items()}

        def required(name: str) -> str:
            try:
                return values[name.lower()]
            except KeyError as exc:
                raise ValueError(f"missing required header {name}") from exc

        if required(HEADER_PROTOCOL) != PROTOCOL_VERSION:
            raise ValueError("unsupported edge-cloud protocol")
        try:
            alignment_raw = values.get(HEADER_ALIGNMENT_TOKENS.lower(), "0")
            return cls(
                request_id=required(HEADER_REQUEST_ID),
                instance_id=required(HEADER_INSTANCE_ID),
                block_size=_parse_ascii_decimal(
                    HEADER_BLOCK_SIZE, required(HEADER_BLOCK_SIZE)
                ),
                hit_blocks=_parse_ascii_decimal(
                    HEADER_HIT_BLOCKS, required(HEADER_HIT_BLOCKS)
                ),
                hit_tokens=_parse_ascii_decimal(
                    HEADER_HIT_TOKENS, required(HEADER_HIT_TOKENS)
                ),
                # Older clouds omit alignment; zero means no re-chunking.
                alignment_tokens=_parse_ascii_decimal(
                    HEADER_ALIGNMENT_TOKENS, alignment_raw
                ),
                cloud_id=(
                    required(HEADER_CLOUD_ID)
                    if named_identities
                    else _parse_ascii_decimal(
                        HEADER_CLOUD_ID, required(HEADER_CLOUD_ID)
                    )
                ),
                engine_index=_parse_ascii_decimal(
                    HEADER_ENGINE_INDEX, required(HEADER_ENGINE_INDEX)
                ),
            )
        except ValueError as exc:
            raise ValueError("cloud prefix result contains invalid integers") from exc


@dataclass(frozen=True)
class LwdUsage:
    """Usage counters returned in the final OpenAI streaming chunk."""

    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int

    def __post_init__(self) -> None:
        if min(self.prompt_tokens, self.completion_tokens, self.cached_tokens) < 0:
            raise ValueError("usage counters must not be negative")
        if self.cached_tokens > self.prompt_tokens:
            raise ValueError("cached_tokens must not exceed prompt_tokens")

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cached_tokens},
        }
