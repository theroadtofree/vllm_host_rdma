# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Asynchronous activation through the explicitly configured gateway URL."""

from __future__ import annotations

import queue
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from typing import Any, cast

from vllm.config.lwd.topology import LwdConnectionId
from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_probe import (
    LwdEdgeProbeManager,
    LwdProbeCompletion,
    LwdProbeSubmission,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_gateway_client import (
    LwdGatewayClient,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_probe_runtime import (
    LwdProbeRuntime,
)
from vllm.v1.lwd_control.lwd_comm.lwd_id_adapter import lwd_instance_identity
from vllm.v1.lwd_control.lwd_comm.lwd_messages import LWD_SAMPLING_DEFAULTS
from vllm.v1.lwd_control.lwd_comm.lwd_prefix import (
    FALLBACK_TENANT_KEY,
    PROBE_HEADROOM_S,
    LwdProbeResult,
)
from vllm.v1.lwd_control.lwd_comm.lwd_source_addr import validate_source_ip
from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_connection_pool import (
    LwdOnDemandConnectionPool,
)


@dataclass
class _LwdInflightGateway:
    request: Any
    generation: int
    edge_id: int | str
    media_items: tuple[Any, ...]
    future: Any = None
    connection_id: LwdConnectionId | None = None
    drain_task: Any = None
    prefix_nonce: int = 0
    link_reservation: Any = None


class LwdGatewayActivationManager:
    """Run one gateway stream per request and bind the returned Cloud/DP."""

    def __init__(
        self,
        vllm_config: Any,
        wakeup: Callable[[], None],
        *,
        processor_fingerprint: bytes | None = None,
        connection_pool: LwdOnDemandConnectionPool | None = None,
    ) -> None:
        self._vllm_config = vllm_config
        self._wakeup = wakeup
        coordination = vllm_config.lwd_config.coordination
        self._source_ip = validate_source_ip(
            coordination.source_ip if coordination is not None else None
        )
        self._runtime: LwdProbeRuntime | None = None
        self._done: queue.Queue[tuple[str, int, Any]] = queue.Queue()
        self._inflight: dict[str, _LwdInflightGateway] = {}
        self._generation = 0
        self._clients: dict[tuple[str, int], LwdGatewayClient] = {}
        self._hash_sizes: dict[tuple[int | str, int], int] = {}
        self._processor_fingerprint = processor_fingerprint
        self._connection_pool = connection_pool
        self._tenant_key: bytes | None = None
        # Cloud-grained liveness verdict cached from the heartbeat monitor.
        # One atomic frozenset swap; the monitor re-pushes the empty set on
        # recovery. This is diagnostic state, never a gateway target filter.
        self._silent_clouds: frozenset[int | str] = frozenset()
        self._targets = tuple(
            connection.connection_id
            for connection in vllm_config.lwd_config.initial_connections
        )

    @property
    def enabled(self) -> bool:
        lwd_config = self._vllm_config.lwd_config
        coordination = lwd_config.coordination
        gateway = lwd_config.topology.gateway
        return bool(
            gateway.enabled
            and gateway.url is not None
            and coordination is not None
            and coordination.enabled
        )

    @property
    def pending(self) -> bool:
        return bool(self._inflight) or not self._done.empty()

    def _edge_id(self, request: Any) -> int | str:
        return lwd_instance_identity(self._vllm_config.lwd_config, request.client_index)

    def _key(self) -> bytes:
        if self._tenant_key is not None:
            return self._tenant_key
        path = self._vllm_config.lwd_config.coordination.tenant_key_file
        if not path:
            # Engine assembly already warned via _lwd_check_tenant_key_setup;
            # fall back silently here.
            self._tenant_key = FALLBACK_TENANT_KEY
            return self._tenant_key
        with open(path, "rb") as key_file:
            self._tenant_key = key_file.read()
        return self._tenant_key

    def _client(self, url: str, block_size: int) -> LwdGatewayClient:
        key = (url, block_size)
        client = self._clients.get(key)
        if client is not None:
            return client
        lwd_config = self._vllm_config.lwd_config
        coordination = lwd_config.coordination
        prefix_enabled = bool(self._vllm_config.cache_config.enable_prefix_caching)
        client = LwdGatewayClient(
            url,
            block_size,
            self._key() if prefix_enabled else None,
            consumer_id=coordination.consumer_id,
            connect_timeout=lwd_config.topology.gateway.connect_timeout,
            processor_fingerprint=self._processor_fingerprint,
            probe_timeout=coordination.probe_timeout,
        )
        self._clients[key] = client
        return client

    @property
    def silent_clouds(self) -> frozenset[int | str]:
        """The cached cloud-grained liveness verdict (diagnostic surface)."""
        return self._silent_clouds

    def set_silent_clouds(self, cloud_ids: frozenset[int | str]) -> None:
        """Cache heartbeat liveness for diagnostics without filtering targets.

        The gateway service chooses the Cloud/DP. On-demand ``ensure_link``
        handles a stale incarnation and reports activation failures, so a
        cached silent verdict must not suppress that recovery attempt.
        """
        self._silent_clouds = cloud_ids

    def register_connection(self, connection_id: LwdConnectionId, url: str) -> None:
        """Elastic scale-out: add a runtime-adopted connection to the visible
        target set. The gateway service owns Cloud selection, so the
        per-cloud coordination URL is not used here — only the connection id
        matters for ``_visible_targets``. Idempotent, like the direct probe
        manager's registration.
        """
        del url
        if connection_id not in self._targets:
            self._targets = (*self._targets, connection_id)

    def unregister_connection(self, connection_id: LwdConnectionId) -> None:
        self._targets = tuple(
            target for target in self._targets if target != connection_id
        )
        self._hash_sizes.pop((connection_id.cloud_id, connection_id.dp_idx), None)

    def rotation(self) -> tuple[tuple[int | str, int], ...]:
        """Visible Cloud-DP ids (diagnostics, mirrors the direct manager)."""
        return tuple((target.cloud_id, target.dp_idx) for target in self._targets)

    def _visible_targets(self, edge_id: int | str) -> tuple[LwdConnectionId, ...]:
        # Deliberately unfiltered: the gateway owns selection, and on-demand
        # activation must be able to rebuild a silent cached connection.
        return tuple(target for target in self._targets if target.edge_id == edge_id)

    def _uses_prefix_hit(self, request: Any) -> bool:
        coordination = self._vllm_config.lwd_config.coordination
        return bool(
            self._vllm_config.cache_config.enable_prefix_caching
            and not coordination.placement_only
            and not request.skip_reading_prefix_cache
        )

    async def _ensure_on_demand_link(
        self,
        result: LwdProbeResult,
        edge_id: int | str,
        inflight: _LwdInflightGateway,
    ) -> None:
        pool = self._connection_pool
        assert pool is not None
        cloud_id = result.cloud_id
        engine_index = result.engine_index
        if not isinstance(cloud_id, str) or engine_index is None:
            raise RuntimeError(
                "on-demand gateway must return string cloud_id and engine_index"
            )
        if result.instance_id != cloud_id or edge_id != pool.edge_name:
            raise RuntimeError(
                "on-demand gateway returned a different instance: "
                f"cloud={cloud_id} instance={result.instance_id} edge={edge_id}"
            )
        membership = result.cloud_membership
        if membership is None:
            raise RuntimeError(
                "on-demand gateway result requires cloud_membership for "
                f"({cloud_id}, {engine_index})"
            )
        key = await pool.ensure_link(cloud_id, engine_index, membership)
        reservation = pool.pin(key)
        reservation.__enter__()
        if self._inflight.get(result.request_id) is not inflight:
            reservation.__exit__(None, None, None)
            raise RuntimeError("on-demand gateway activation was superseded")
        inflight.link_reservation = reservation

    @staticmethod
    def _release_link(inflight: _LwdInflightGateway) -> None:
        reservation = inflight.link_reservation
        inflight.link_reservation = None
        if reservation is not None:
            reservation.__exit__(None, None, None)

    def _resolve_connection(
        self, result: LwdProbeResult, edge_id: int | str
    ) -> tuple[LwdConnectionId, LwdProbeResult]:
        visible = self._visible_targets(edge_id)
        cloud_ids = {target.cloud_id for target in visible}
        cloud_id = result.cloud_id
        if cloud_id is None:
            if len(cloud_ids) != 1:
                raise RuntimeError(
                    "gateway must return cloud_id when multiple Clouds are visible"
                )
            cloud_id = next(iter(cloud_ids))
        dp_indices = {
            target.dp_idx for target in visible if target.cloud_id == cloud_id
        }
        if not dp_indices:
            raise RuntimeError(f"gateway returned an unconfigured Cloud: {cloud_id}")
        engine_index = result.engine_index
        if engine_index is None:
            if len(dp_indices) != 1:
                raise RuntimeError(
                    "gateway must return engine_index when multiple DPs are visible"
                )
            engine_index = next(iter(dp_indices))
        connection = next(
            (
                candidate
                for candidate in visible
                if (candidate.cloud_id, candidate.dp_idx) == (cloud_id, engine_index)
            ),
            None,
        )
        if connection is None:
            raise RuntimeError(
                "gateway returned an unconfigured Cloud/DP: "
                f"({cloud_id}, {engine_index})"
            )
        expected_instance_id = (
            str(cloud_id)
            if self._vllm_config.lwd_config.topology.dynamic_membership
            else f"cloud-{cloud_id}"
        )
        if result.instance_id != expected_instance_id:
            raise RuntimeError(
                "gateway returned a different instance: "
                f"expected={expected_instance_id} actual={result.instance_id}"
            )
        normalized = dataclass_replace(
            result, cloud_id=cloud_id, engine_index=engine_index
        )
        return connection, normalized

    def _block_size(self) -> int:
        learned = set(self._hash_sizes.values())
        if len(learned) == 1:
            return learned.pop()
        return self._vllm_config.cache_config.block_size

    def submit(self, request: Any) -> LwdProbeSubmission:
        if request.request_id in self._inflight:
            self.abort(request.request_id)
        if not self.enabled:
            return LwdProbeSubmission.UNAVAILABLE
        edge_id = self._edge_id(request)
        url = self._vllm_config.lwd_config.topology.gateway.url
        assert url is not None
        if self._runtime is None:
            self._runtime = LwdProbeRuntime(source_ip=self._source_ip)
        runtime = self._runtime
        coordination = self._vllm_config.lwd_config.coordination
        self._generation += 1
        generation = self._generation
        media_items = LwdEdgeProbeManager._media_items(request)
        inflight = _LwdInflightGateway(request, generation, edge_id, media_items)
        self._inflight[request.request_id] = inflight
        placement_only = not self._uses_prefix_hit(request)
        max_tokens = getattr(request.sampling_params, "max_tokens", None)
        if max_tokens is None:
            max_tokens = cast(int, LWD_SAMPLING_DEFAULTS["max_tokens"])

        async def job() -> tuple[Any, ...]:
            session = await runtime.ensure_session()
            block_size = self._block_size()
            client = self._client(url, block_size)
            manifest = client.build_manifest(
                request.request_id,
                list(request.prompt_token_ids),
                media_items=media_items,
            )
            activation = await client.activate_gateway(
                session,
                request.request_id,
                list(request.prompt_token_ids),
                edge_id=edge_id,
                manifest=manifest,
                media_items=media_items,
                model=self._model_name(),
                max_tokens=max_tokens,
                api_key=request.lwd_api_key,
            )
            if self._inflight.get(request.request_id) is inflight:
                inflight.drain_task = activation.drain_task
                inflight.prefix_nonce = activation.prefix_nonce
            try:
                if self._connection_pool is not None:
                    await self._ensure_on_demand_link(
                        activation.result, edge_id, inflight
                    )
                connection, result = self._resolve_connection(
                    activation.result, edge_id
                )
            except BaseException:
                runtime.cancel_task(activation.drain_task)
                self._release_link(inflight)
                raise
            if self._inflight.get(request.request_id) is inflight:
                inflight.connection_id = connection
            chain = None if placement_only else list(manifest.full_block_hashes)
            return connection, result, chain, block_size, activation.prefix_nonce, url

        coroutine = job()
        try:
            future = runtime.submit(
                coroutine, timeout=coordination.probe_timeout + PROBE_HEADROOM_S
            )
        except Exception:
            coroutine.close()
            lwd_logger.exception("[LWD] failed to submit gateway activation")
            self._inflight.pop(request.request_id, None)
            return LwdProbeSubmission.FAILED
        inflight.future = future

        def done(future: Any) -> None:
            try:
                outcome = future.result()
            except BaseException as exc:
                outcome = str(exc)
            self._done.put((request.request_id, generation, outcome))
            self._wakeup()

        future.add_done_callback(done)
        return LwdProbeSubmission.SUBMITTED

    def _model_name(self) -> str:
        model_config = self._vllm_config.model_config
        served = model_config.served_model_name
        if isinstance(served, (list, tuple)):
            return str(served[0] if served else model_config.model)
        return str(served or model_config.model)

    def mark_admitted(self, request_id: str, nonce: int) -> None:
        inflight = self._inflight.get(request_id)
        if inflight is not None and inflight.prefix_nonce == nonce:
            self._inflight.pop(request_id, None)
            self._release_link(inflight)

    def abort(self, request_id: str) -> None:
        inflight = self._inflight.pop(request_id, None)
        if inflight is None:
            return
        self._release_link(inflight)
        if inflight.drain_task is None and inflight.future is not None:
            inflight.future.cancel()

    def drain(self) -> list[LwdProbeCompletion]:
        completions: list[LwdProbeCompletion] = []
        while True:
            try:
                request_id, generation, outcome = self._done.get_nowait()
            except queue.Empty:
                break
            inflight = self._inflight.get(request_id)
            if inflight is None or inflight.generation != generation:
                continue
            if isinstance(outcome, str):
                completions.append(
                    LwdProbeCompletion(
                        inflight.request,
                        probe_nonce=inflight.prefix_nonce,
                        connection_id=inflight.connection_id,
                        activated=True,
                        activation_error=outcome,
                    )
                )
                continue
            connection, result, chain, build_size, prefix_nonce, url = outcome
            learned = int(result.block_size)
            dp_id = (connection.cloud_id, connection.dp_idx)
            self._hash_sizes[dp_id] = learned
            if chain is not None and learned != build_size:
                rebuilt = self._client(url, learned).build_manifest(
                    request_id,
                    list(inflight.request.prompt_token_ids),
                    media_items=inflight.media_items,
                )
                chain = list(rebuilt.full_block_hashes)
            completions.append(
                LwdProbeCompletion(
                    inflight.request,
                    probe_nonce=prefix_nonce,
                    connection_id=connection,
                    result=result,
                    chain=chain,
                    activated=True,
                )
            )
        return completions

    def close(self) -> None:
        inflights = list(self._inflight.values())
        self._inflight.clear()
        runtime = self._runtime
        for inflight in inflights:
            self._release_link(inflight)
            if inflight.future is not None:
                inflight.future.cancel()
            if inflight.drain_task is not None and runtime is not None:
                runtime.cancel_task(inflight.drain_task)
        if runtime is not None:
            runtime.stop()
            self._runtime = None
