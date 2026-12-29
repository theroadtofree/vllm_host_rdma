# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Edge client for direct DP probes and winner-only usage streams."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterable, AsyncIterator, Mapping, Sequence
from typing import Any

from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_control.lwd_comm.lwd_mm_identity import (
    mm_abi_header_value,
    negotiate_lwd_protocol,
)
from vllm.v1.lwd_control.lwd_comm.lwd_prefix import (
    DIGEST_SIZE,
    HEADER_CLOUD_ID,
    HEADER_EDGE_ID,
    HEADER_ENGINE_INDEX,
    HEADER_MM_ABI,
    HEADER_PROBE_NONCE,
    HEADER_PROTOCOL,
    PROTOCOL_VERSION,
    PROTOCOL_VERSION_MM,
    LwdPrefixHasher,
    LwdPrefixManifest,
    LwdProbeResult,
)

_MAX_CONTROL_MESSAGE_CHARS = 16 * 1024


async def _iter_sse_data(content: AsyncIterable[bytes]) -> AsyncIterator[str]:
    """Read SSE data and comment events, preserving multiline data."""
    data: list[str] = []
    size = 0
    async for raw_line in content:
        line = raw_line.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                payload = "\n".join(data)
                data.clear()
                size = 0
                yield payload
        elif line.startswith(":"):
            yield line
        elif line == "data" or line.startswith("data:"):
            value = line.partition(":")[2].removeprefix(" ")
            size += len(value) + 1
            if size > _MAX_CONTROL_MESSAGE_CHARS:
                raise ValueError(
                    "edge-cloud SSE event exceeds the control message limit"
                )
            data.append(value)
    if data:
        yield "\n".join(data)


class LwdEdgePrefixClient:
    """Client bound to one cloud DP endpoint, not to a logical edge."""

    def __init__(
        self,
        control_url: str,
        block_size: int,
        tenant_key: bytes | None,
        consumer_id: str | None = None,
        connect_timeout: float = 10.0,
        processor_fingerprint: bytes | None = None,
        probe_timeout: float = 30.0,
    ) -> None:
        if not control_url.startswith(("http://", "https://")):
            raise ValueError("control_url must use http:// or https://")
        if probe_timeout <= 0:
            raise ValueError("probe_timeout must be positive")
        self._control_url = control_url
        if tenant_key is None:
            # Pure placement (prefix caching off): no HMAC hasher. The
            # manifest still carries a full-length zero digest chain because
            # the cloud's from_openai_request enforces hash count and length.
            self._hasher: LwdPrefixHasher | None = None
            self._block_size = block_size
        else:
            self._hasher = LwdPrefixHasher(
                tenant_key, block_size, processor_fingerprint
            )
        self._mm_abi_header: str | None = (
            mm_abi_header_value(processor_fingerprint)
            if processor_fingerprint is not None
            else None
        )
        self._consumer_id = consumer_id
        self._connect_timeout = connect_timeout
        self._probe_timeout = probe_timeout
        self._drain_tasks: set[Any] = set()

    @property
    def block_size(self) -> int:
        if self._hasher is None:
            return self._block_size
        return self._hasher.block_size

    def build_manifest(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        media_items: Sequence[Any] = (),
    ) -> LwdPrefixManifest:
        if self._hasher is None:
            prompt_tokens = len(prompt_token_ids)
            count = prompt_tokens // self._block_size
            has_partial_tail = prompt_tokens % self._block_size != 0
            return LwdPrefixManifest(
                request_id=request_id,
                prompt_tokens=prompt_tokens,
                block_size=self._block_size,
                full_block_hashes=(b"\x00" * DIGEST_SIZE,) * count,
                tail_hash=(b"\x00" * DIGEST_SIZE) if has_partial_tail else None,
            )
        return self._hasher.build_manifest(
            request_id, prompt_token_ids, media_items=media_items
        )

    def build_control_request(
        self,
        manifest: LwdPrefixManifest,
        *,
        edge_id: int | str,
        probe_nonce: int | None = None,
        model: str | None = None,
        multimodal: bool = False,
        api_key: str | None = None,
    ) -> tuple[dict[str, str], dict[str, Any]]:
        headers = manifest.to_headers()
        if multimodal:
            if self._mm_abi_header is None:
                raise ValueError(
                    "multimodal probe needs a processor fingerprint for "
                    f"{HEADER_MM_ABI}"
                )
            headers[HEADER_PROTOCOL] = PROTOCOL_VERSION_MM
            headers[HEADER_MM_ABI] = self._mm_abi_header
        headers[HEADER_EDGE_ID] = str(edge_id)
        if probe_nonce is not None:
            headers[HEADER_PROBE_NONCE] = str(probe_nonce)
        headers["Accept"] = "application/json"
        if self._consumer_id:
            headers["X-Mse-Consumer"] = self._consumer_id
        if api_key is not None:
            if (
                not api_key
                or not api_key.isascii()
                or not api_key.isprintable()
                or any(c.isspace() for c in api_key)
            ):
                raise ValueError(
                    "api-key header must contain a non-empty ASCII "
                    "API token without whitespace"
                )
            headers["Authorization"] = f"Bearer {api_key}"
        body: dict[str, Any] = {
            "messages": manifest.to_messages(),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if model is not None:
            body["model"] = model
        return headers, body

    async def probe(
        self,
        session: Any,
        request_id: str,
        prompt_token_ids: list[int],
        *,
        edge_id: int | str,
        cloud_id: int | str,
        dp_idx: int,
        probe_nonce: int,
        manifest: LwdPrefixManifest | None = None,
        media_items: Sequence[Any] = (),
        model: str | None = None,
        api_key: str | None = None,
    ) -> LwdProbeResult:
        """Run one short, read-only probe against this client's DP."""
        if manifest is None:
            manifest = self.build_manifest(request_id, prompt_token_ids, media_items)
        multimodal = bool(media_items)
        headers, body = self.build_control_request(
            manifest,
            edge_id=edge_id,
            probe_nonce=probe_nonce,
            model=model,
            multimodal=multimodal,
            api_key=api_key,
        )
        headers[HEADER_CLOUD_ID] = str(cloud_id)
        headers[HEADER_ENGINE_INDEX] = str(dp_idx)
        response = await self._post("/v1/lwd/probe", session, headers, body)
        try:
            if response.status != 200:
                detail = await self._read_error_body(response)
                raise RuntimeError(
                    f"prefix probe HTTP {response.status} "
                    f"url={self._control_url} body={detail}"
                )
            message = await asyncio.wait_for(response.json(), self._probe_timeout)
            probe = self._parse_probe(message, request_id, prompt_token_ids, multimodal)
            if probe.cloud_id != cloud_id or probe.engine_index != dp_idx:
                raise RuntimeError(
                    "cloud returned a different DP: "
                    f"expected=({cloud_id}, {dp_idx}) "
                    f"actual=({probe.cloud_id}, {probe.engine_index})"
                )
            return probe
        finally:
            response.close()

    async def activate(
        self,
        session: Any,
        request_id: str,
        prompt_token_ids: list[int],
        *,
        edge_id: int | str,
        cloud_id: int | str,
        dp_idx: int,
        probe_nonce: int,
        manifest: LwdPrefixManifest | None = None,
        media_items: Sequence[Any] = (),
        model: str | None = None,
        api_key: str | None = None,
    ) -> asyncio.Task[None]:
        """Register usage before RequestNotify, then drain the winner stream."""
        if manifest is None:
            manifest = self.build_manifest(request_id, prompt_token_ids, media_items)
        multimodal = bool(media_items)
        headers, body = self.build_control_request(
            manifest,
            edge_id=edge_id,
            probe_nonce=probe_nonce,
            model=model,
            multimodal=multimodal,
            api_key=api_key,
        )
        headers["Accept"] = "text/event-stream"
        headers[HEADER_CLOUD_ID] = str(cloud_id)
        headers[HEADER_ENGINE_INDEX] = str(dp_idx)
        response = await self._post("/v1/lwd/activate", session, headers, body)
        if response.status != 200:
            try:
                detail = await self._read_error_body(response)
                raise RuntimeError(
                    f"prefix activate HTTP {response.status} "
                    f"url={self._control_url} body={detail}"
                )
            finally:
                response.close()
        return self._start_drain(request_id, response, _iter_sse_data(response.content))

    async def _post(
        self, path: str, session: Any, headers: dict[str, str], body: dict[str, Any]
    ) -> Any:
        url = f"{self._control_url.rstrip('/')}{path}"
        return await self._post_url(url, session, headers, body)

    async def _post_url(
        self, url: str, session: Any, headers: dict[str, str], body: dict[str, Any]
    ) -> Any:
        import aiohttp

        timeout = aiohttp.ClientTimeout(total=None, connect=self._connect_timeout)
        try:
            return await asyncio.wait_for(
                session.post(
                    url,
                    json=body,
                    headers=headers,
                    timeout=timeout,
                ),
                self._probe_timeout,
            )
        except TimeoutError as exc:
            raise RuntimeError(
                f"control request timed out after {self._probe_timeout}s url={url}"
            ) from exc

    def _decode_probe(self, message: Mapping[str, Any]) -> LwdProbeResult:
        return LwdProbeResult.from_control_message(message)

    def _parse_probe(
        self,
        message: Any,
        request_id: str,
        prompt_token_ids: list[int],
        multimodal: bool,
    ) -> LwdProbeResult:
        expected_protocol = PROTOCOL_VERSION_MM if multimodal else PROTOCOL_VERSION
        protocol = message.get("protocol") if isinstance(message, dict) else None
        mm_abi = message.get("mm_abi") if isinstance(message, dict) else None
        try:
            negotiate_lwd_protocol(
                protocol,
                mm_abi,
                expected_protocol=expected_protocol,
                expected_mm_abi=self._mm_abi_header,
            )
        except ValueError as exc:
            if protocol != expected_protocol:
                raise RuntimeError(
                    f"cloud did not acknowledge {expected_protocol}"
                ) from exc
            if multimodal:
                raise RuntimeError("cloud MM-ABI fingerprint does not match") from exc
            raise RuntimeError("cloud returned MM-ABI for a text-only probe") from exc
        probe = self._decode_probe(message)
        if probe.request_id != request_id:
            raise RuntimeError("cloud returned a different request ID")
        if probe.hit_tokens > len(prompt_token_ids):
            raise RuntimeError("cloud prefix hit exceeds the prompt length")
        return probe

    def _start_drain(
        self, request_id: str, response: Any, sse_data: AsyncIterator[str]
    ) -> asyncio.Task[None]:
        task = asyncio.create_task(self._drain_stream(request_id, response, sse_data))
        self._drain_tasks.add(task)

        def finish(completed: asyncio.Task[None]) -> None:
            self._drain_tasks.discard(completed)
            try:
                response.close()
            except Exception:  # noqa: BLE001
                lwd_logger.debug(
                    "[LWD][edge-client] probe stream close failed req=%s",
                    request_id,
                    exc_info=True,
                )

        task.add_done_callback(finish)
        return task

    async def _drain_stream(
        self, request_id: str, response: Any, sse_data: AsyncIterator[str]
    ) -> None:
        usage: dict | None = None
        unavailable = False
        try:
            async for payload in sse_data:
                if payload == "[DONE]":
                    break
                if (
                    payload.startswith(":")
                    and payload[1:].strip() == "edge-cloud-usage-unavailable"
                ):
                    unavailable = True
                    continue
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage") is not None:
                    usage = chunk["usage"]
            if usage is None:
                if unavailable:
                    lwd_logger.info(
                        "[LWD][edge-client] usage unavailable in stream req=%s",
                        request_id,
                    )
                else:
                    lwd_logger.warning(
                        "[LWD][edge-client] usage missing in probe stream req=%s",
                        request_id,
                    )
                return
            details = usage.get("prompt_tokens_details") or {}
            lwd_logger.info(
                "[LWD][edge-client] usage req=%s prompt=%s completion=%s "
                "total=%s cached=%s",
                request_id,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
                details.get("cached_tokens"),
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            lwd_logger.warning(
                "[LWD][edge-client] probe stream drain failed req=%s",
                request_id,
                exc_info=True,
            )
        finally:
            try:
                response.close()
            except Exception:  # noqa: BLE001
                lwd_logger.debug(
                    "[LWD][edge-client] probe stream close failed req=%s",
                    request_id,
                    exc_info=True,
                )

    @staticmethod
    async def _read_error_body(response: Any, limit: int = 512) -> str:
        try:
            raw = await response.content.read(limit)
            return " ".join(raw.decode("utf-8", "replace").split())
        except Exception as exc:  # noqa: BLE001
            return f"<unreadable: {type(exc).__name__}>"
