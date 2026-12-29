# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded request-triggered connection pool contracts."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from typing import Any

import pytest
from lwd_dynamic_membership_under_test import lwd_protocol
from lwd_dynamic_membership_under_test.lwd_connection_pool import (
    LWD_ON_DEMAND_DRAIN_TIMEOUT_S,
    LWD_ON_DEMAND_MAX_CONNECTIONS,
    LWD_ON_DEMAND_REQUEST_WAIT_TIMEOUT_S,
    LwdOnDemandConnectionPool,
)
from lwd_dynamic_membership_under_test.lwd_on_demand import (
    LwdOnDemandEdgeLifecycle,
    lwd_create_on_demand_pool,
)
from lwd_dynamic_membership_under_test.lwd_protocol import LwdRemoteReleaseError
from lwd_dynamic_membership_under_test.lwd_sessions import LwdEdgeMembership
from test_dynamic_edge_driver import _Runtime


def _membership(dp_idx: int) -> Any:
    return lwd_protocol.LwdCloudMembership(
        cloud_dp_size=8,
        coord_port=30100 + dp_idx,
        dp_addr=f"10.30.0.{dp_idx + 1}",
        ctrl_port=30000 + dp_idx,
        data_port=16666 + dp_idx,
        boot_id=f"boot-{dp_idx}",
        config_revision="shared-config",
        capability_digest="shared-capability",
    )


class _Lifecycle:
    def __init__(self) -> None:
        self.connected: list[tuple[str, int]] = []
        self.released: list[tuple[str, int, float]] = []
        self.started = threading.Event()
        self.finish = threading.Event()
        self.block = False
        self.fail = False
        self.block_release = False
        self.release_started = threading.Event()
        self.release_finish = threading.Event()

    def connect(self, key: Any, descriptor: Any) -> Any:
        self.connected.append((key.cloud_name, key.dp_idx))
        self.started.set()
        if self.block and not self.finish.wait(timeout=2):
            raise TimeoutError("test connection was not released")
        if self.fail:
            raise RuntimeError("injected build failure")
        return descriptor

    def release(self, view: Any, *, drain_timeout_s: float) -> None:
        endpoint = view.dp[0]
        self.release_started.set()
        if self.block_release and not self.release_finish.wait(timeout=2):
            raise TimeoutError("test release was not released")
        self.released.append((view.cloud_name, endpoint.dp_idx, drain_timeout_s))


def _pool(lifecycle: _Lifecycle, **kwargs: Any) -> Any:
    options = {
        "edge_name": "edge-a",
        "lifecycle": lifecycle,
        "max_connections": 2,
        "request_wait_timeout_s": 1.0,
        "drain_timeout_s": 0.01,
    }
    return LwdOnDemandConnectionPool(**(options | kwargs))


def test_production_limits_are_fixed_at_thirty_two_fifteen_and_five() -> None:
    assert LWD_ON_DEMAND_MAX_CONNECTIONS == 32
    assert LWD_ON_DEMAND_REQUEST_WAIT_TIMEOUT_S == 15.0
    assert LWD_ON_DEMAND_DRAIN_TIMEOUT_S == 5.0


def test_pool_evicts_lru_only_after_releasing_the_victim() -> None:
    async def exercise() -> None:
        lifecycle = _Lifecycle()
        pool = _pool(lifecycle)
        await pool.ensure_link("cloud-a", 0, _membership(0))
        await pool.ensure_link("cloud-a", 1, _membership(1))

        await pool.ensure_link("cloud-a", 2, _membership(2))

        assert lifecycle.released == [("cloud-a", 0, 0.01)]
        assert lifecycle.connected == [("cloud-a", 0), ("cloud-a", 1), ("cloud-a", 2)]
        assert pool.ready_keys == (("cloud-a", 1), ("cloud-a", 2))
        await pool.close()

    asyncio.run(exercise())


def test_same_key_demand_is_coalesced_while_connecting() -> None:
    async def exercise() -> None:
        lifecycle = _Lifecycle()
        lifecycle.block = True
        pool = _pool(lifecycle)
        first = asyncio.create_task(pool.ensure_link("cloud-a", 0, _membership(0)))
        assert await asyncio.to_thread(lifecycle.started.wait, 1)
        second = asyncio.create_task(pool.ensure_link("cloud-a", 0, _membership(0)))
        await asyncio.sleep(0)

        assert lifecycle.connected == [("cloud-a", 0)]
        lifecycle.finish.set()
        assert await first == await second
        assert lifecycle.connected == [("cloud-a", 0)]
        await pool.close()

    asyncio.run(exercise())


def test_pinned_connection_cannot_be_evicted_and_release_unblocks_waiter() -> None:
    async def exercise() -> None:
        lifecycle = _Lifecycle()
        pool = _pool(lifecycle, max_connections=1)
        key = await pool.ensure_link("cloud-a", 0, _membership(0))
        with pool.pin(key):
            waiting = asyncio.create_task(
                pool.ensure_link("cloud-a", 1, _membership(1))
            )
            await asyncio.sleep(0)
            assert not waiting.done()
            assert lifecycle.released == []

        await waiting
        assert lifecycle.released == [("cloud-a", 0, 0.01)]
        assert pool.ready_keys == (("cloud-a", 1),)
        await pool.close()

    asyncio.run(exercise())


def test_pin_can_be_released_by_the_engine_thread() -> None:
    async def exercise() -> None:
        asyncio.get_running_loop().set_debug(True)
        lifecycle = _Lifecycle()
        pool = _pool(lifecycle, max_connections=1)
        key = await pool.ensure_link("cloud-a", 0, _membership(0))
        reservation = pool.pin(key)
        reservation.__enter__()
        waiting = asyncio.create_task(pool.ensure_link("cloud-a", 1, _membership(1)))
        await asyncio.sleep(0)

        await asyncio.to_thread(reservation.__exit__, None, None, None)
        await asyncio.wait_for(waiting, timeout=1)

        assert pool.ready_keys == (("cloud-a", 1),)
        await pool.close()

    asyncio.run(exercise())


def test_capacity_wait_is_bounded_and_fifo() -> None:
    async def exercise() -> None:
        lifecycle = _Lifecycle()
        pool = _pool(lifecycle, max_connections=1)
        key = await pool.ensure_link("cloud-a", 0, _membership(0))
        with pool.pin(key):
            pool.request_wait_timeout_s = 0.01
            with pytest.raises(TimeoutError, match="capacity"):
                await pool.ensure_link("cloud-a", 1, _membership(1))

        pool.request_wait_timeout_s = 1.0
        with pool.pin(key):
            first = asyncio.create_task(pool.ensure_link("cloud-a", 1, _membership(1)))
            await asyncio.sleep(0)
            second = asyncio.create_task(pool.ensure_link("cloud-a", 2, _membership(2)))
            await asyncio.sleep(0)
        await asyncio.gather(first, second)
        assert lifecycle.connected[-2:] == [("cloud-a", 1), ("cloud-a", 2)]
        await pool.close()

    asyncio.run(exercise())


def test_request_deadline_covers_connecting_without_cancelling_the_build() -> None:
    async def exercise() -> None:
        lifecycle = _Lifecycle()
        lifecycle.block = True
        pool = _pool(lifecycle, request_wait_timeout_s=0.1)
        waiting = asyncio.create_task(pool.ensure_link("cloud-a", 0, _membership(0)))
        assert await asyncio.to_thread(lifecycle.started.wait, 1)

        with pytest.raises(TimeoutError, match="on-demand link"):
            await waiting
        assert lifecycle.connected == [("cloud-a", 0)]

        lifecycle.finish.set()
        pool.request_wait_timeout_s = 1.0
        key = await pool.ensure_link("cloud-a", 0, _membership(0))
        assert pool.ready_keys == ((key.cloud_name, key.dp_idx),)
        await pool.close()

    asyncio.run(exercise())


def test_request_deadline_covers_draining_without_cancelling_the_release() -> None:
    async def exercise() -> None:
        lifecycle = _Lifecycle()
        lifecycle.block_release = True
        pool = _pool(lifecycle, max_connections=1)
        await pool.ensure_link("cloud-a", 0, _membership(0))
        pool.request_wait_timeout_s = 0.01
        waiting = asyncio.create_task(pool.ensure_link("cloud-a", 1, _membership(1)))
        assert await asyncio.to_thread(lifecycle.release_started.wait, 1)

        with pytest.raises(TimeoutError, match="on-demand link"):
            await waiting
        assert lifecycle.connected == [("cloud-a", 0)]

        lifecycle.release_finish.set()
        await pool.close()
        assert lifecycle.released == [("cloud-a", 0, 0.01)]

    asyncio.run(exercise())


def test_failed_build_rolls_back_slot() -> None:
    async def exercise() -> None:
        lifecycle = _Lifecycle()
        lifecycle.fail = True
        pool = _pool(lifecycle, max_connections=1)
        with pytest.raises(RuntimeError, match="injected build failure"):
            await pool.ensure_link("cloud-a", 0, _membership(0))
        assert pool.ready_keys == ()

        lifecycle.fail = False
        key = await pool.ensure_link("cloud-a", 0, _membership(0))
        assert key.dp_idx == 0
        assert pool.ready_keys == (("cloud-a", 0),)
        await pool.close()

    asyncio.run(exercise())


def test_changed_cloud_incarnation_releases_and_rebuilds_the_same_key() -> None:
    async def exercise() -> None:
        lifecycle = _Lifecycle()
        pool = _pool(lifecycle)
        key = await pool.ensure_link("cloud-a", 0, _membership(0))

        assert (
            await pool.ensure_link(
                "cloud-a", 0, replace(_membership(0), boot_id="different-boot")
            )
            == key
        )

        assert lifecycle.released == [("cloud-a", 0, 0.01)]
        assert lifecycle.connected == [("cloud-a", 0), ("cloud-a", 0)]
        assert pool.ready_keys == (("cloud-a", 0),)
        await pool.close()

    asyncio.run(exercise())


def test_changed_cloud_incarnation_ignores_release_for_a_revoked_session() -> None:
    async def exercise() -> None:
        membership, driver, lifecycle = _lifecycle()
        pool = LwdOnDemandConnectionPool(
            "edge-a", lifecycle, request_wait_timeout_s=1.0, drain_timeout_s=0.01
        )
        key = await pool.ensure_link("cloud-a", 0, _membership(0))
        driver.fail_remote_release = True

        assert (
            await pool.ensure_link(
                "cloud-a", 0, replace(_membership(0), boot_id="different-boot")
            )
            == key
        )

        assert driver.released == [0.01]
        assert len(driver.prepared) == 2
        assert driver.prepared[-1][0].boot_id == "different-boot"
        assert membership.ready("cloud-a", 0)
        driver.fail_remote_release = False
        await pool.close()

    asyncio.run(exercise())


def test_revoked_cloud_session_rebuilds_without_a_descriptor_change() -> None:
    async def exercise() -> None:
        _, driver, lifecycle = _lifecycle()
        pool = LwdOnDemandConnectionPool(
            "edge-a", lifecycle, request_wait_timeout_s=1.0, drain_timeout_s=0.01
        )
        key = await pool.ensure_link("cloud-a", 0, _membership(0))
        old_session = lifecycle._views[key].session

        pool.invalidate(key, old_session)
        await pool.ensure_link("cloud-a", 0, _membership(0))

        assert len(driver.prepared) == 2
        assert lifecycle._views[key].session != old_session
        await pool.close()

    asyncio.run(exercise())


def test_late_revocation_for_an_old_session_does_not_release_its_replacement() -> None:
    async def exercise() -> None:
        _, driver, lifecycle = _lifecycle()
        pool = LwdOnDemandConnectionPool(
            "edge-a", lifecycle, request_wait_timeout_s=1.0, drain_timeout_s=0.01
        )
        key = await pool.ensure_link("cloud-a", 0, _membership(0))
        old_session = lifecycle._views[key].session
        restarted = replace(_membership(0), boot_id="different-boot")
        await pool.ensure_link("cloud-a", 0, restarted)
        current_session = lifecycle._views[key].session

        pool.invalidate(key, old_session)
        await pool.ensure_link("cloud-a", 0, restarted)

        assert len(driver.prepared) == 2
        assert lifecycle._views[key].session == current_session
        await pool.close()

    asyncio.run(exercise())


def test_revocation_during_connect_releases_the_old_view_before_retry() -> None:
    async def exercise() -> None:
        _, driver, lifecycle = _lifecycle()
        original_connect = driver.connect
        started = threading.Event()
        finish = threading.Event()

        def blocking_connect(key: Any, request: Any) -> None:
            started.set()
            if not finish.wait(timeout=2):
                raise TimeoutError("test connection was not released")
            original_connect(key, request)

        driver.connect = blocking_connect
        pool = LwdOnDemandConnectionPool(
            "edge-a", lifecycle, request_wait_timeout_s=1.0, drain_timeout_s=0.01
        )
        waiting = asyncio.create_task(pool.ensure_link("cloud-a", 0, _membership(0)))
        assert await asyncio.to_thread(started.wait, 1)
        key = lwd_protocol.LwdConnectionKey("edge-a", "cloud-a", 0)
        old_session = lifecycle._views[key].session

        pool.invalidate(key, old_session)
        finish.set()
        with pytest.raises(RuntimeError, match="revoked while connecting"):
            await waiting
        assert await pool.ensure_link("cloud-a", 0, _membership(0)) == key

        assert driver.released == [0.01]
        assert len(driver.prepared) == 2
        assert lifecycle._views[key].session != old_session
        await pool.close()

    asyncio.run(exercise())


class _Driver:
    def __init__(self, membership: LwdEdgeMembership) -> None:
        self.membership = membership
        self.prepared: list[Any] = []
        self.connected: list[Any] = []
        self.activated: list[Any] = []
        self.released: list[float] = []
        self.fail_connect = False
        self.fail_remote_release = False
        self.fail_local_release = False

    def prepare(self, descriptor: Any, request: Any) -> None:
        self.prepared.append((descriptor, request))

    def connect(self, key: Any, request: Any) -> None:
        self.connected.append((key, request))
        if self.fail_connect:
            self.fail_connect = False
            raise RuntimeError("injected connect failure")

    def on_ready(self, view: Any) -> None:
        self.activated.append(view)

    def release(self, view: Any, *, drain_timeout_s: float) -> None:
        cloud_name = view.descriptor.cloud_name
        assert not self.membership.ready(cloud_name, view.descriptor.dp[0].dp_idx)
        self.released.append(drain_timeout_s)
        if self.fail_remote_release:
            raise LwdRemoteReleaseError(cloud_name)
        if self.fail_local_release:
            raise TimeoutError("injected local release failure")


def _lifecycle() -> tuple[LwdEdgeMembership, _Driver, LwdOnDemandEdgeLifecycle]:
    membership = LwdEdgeMembership("edge-a", "edge-boot")
    driver = _Driver(membership)
    return membership, driver, LwdOnDemandEdgeLifecycle(membership, driver)


def test_lifecycle_builds_only_the_selected_dp() -> None:
    membership, driver, lifecycle = _lifecycle()
    descriptor = _membership(3).to_descriptor("cloud-a", 3)
    key = lwd_protocol.LwdConnectionKey("edge-a", "cloud-a", 3)

    view = lifecycle.connect(key, descriptor)

    request = driver.prepared[0][1]
    assert request.dp_indices == (3,)
    assert driver.connected == [(key, request)]
    assert driver.activated == [view]
    assert membership.ready("cloud-a", 3)


def test_lifecycle_retries_a_failed_build_with_the_same_session() -> None:
    _, driver, lifecycle = _lifecycle()
    descriptor = _membership(0).to_descriptor("cloud-a", 0)
    key = lwd_protocol.LwdConnectionKey("edge-a", "cloud-a", 0)
    driver.fail_connect = True

    with pytest.raises(RuntimeError, match="injected connect failure"):
        lifecycle.connect(key, descriptor)
    view = lifecycle.connect(key, descriptor)

    assert driver.prepared[0][1].session == view.session
    assert driver.prepared[1][1].session == view.session
    assert driver.connected[0][1].session == view.session


def test_lifecycle_completes_local_release_when_remote_down_is_lost() -> None:
    membership, driver, lifecycle = _lifecycle()
    descriptor = _membership(0).to_descriptor("cloud-a", 0)
    key = lwd_protocol.LwdConnectionKey("edge-a", "cloud-a", 0)
    view = lifecycle.connect(key, descriptor)
    driver.fail_remote_release = True

    with pytest.raises(LwdRemoteReleaseError):
        lifecycle.release(view, drain_timeout_s=0.01)

    assert driver.released == [0.01]
    assert membership.view("cloud-a", 0) is None


def test_lifecycle_rebuilds_with_a_new_descriptor_after_local_release_failure() -> None:
    membership, driver, lifecycle = _lifecycle()
    descriptor = _membership(0).to_descriptor("cloud-a", 0)
    key = lwd_protocol.LwdConnectionKey("edge-a", "cloud-a", 0)
    view = lifecycle.connect(key, descriptor)
    driver.fail_local_release = True

    with pytest.raises(TimeoutError, match="injected local release failure"):
        lifecycle.release(view, drain_timeout_s=0.01)

    replacement = lifecycle.connect(key, replace(descriptor, boot_id="new-boot"))

    assert replacement.session != view.session
    assert membership.view("cloud-a", 0) == replacement


def test_on_demand_assembly_creates_only_the_engine_connector_and_fixed_pool() -> None:
    connector, pool = lwd_create_on_demand_pool(
        runtime=object(),
        submit=lambda command: None,
        edge_name="edge-a",
        http_timeout_s=3.0,
        handshake_timeout_s=9.0,
    )

    assert connector._timeout_s == 9.0
    assert pool.max_connections == 32
    assert pool.request_wait_timeout_s == 15.0
    assert pool.drain_timeout_s == 5.0
    assert pool.lifecycle._driver._timeout_s == 3.0


def test_real_driver_completes_selected_dp_ready_and_lru_release() -> None:
    runtime = _Runtime()
    connector: Any = None

    def submit(command: Any) -> None:
        assert connector is not None
        connector.handle(command)
        if command.operation == "connect":
            assert command.key is not None
            connector.note_cloud_params(command.key)

    def post_json(
        addr: str, port: int, path: str, payload: dict[str, Any], timeout: float
    ) -> dict[str, str]:
        status = "PRECONNECTING" if "prepare" in path else "DOWN"
        return {"status": status, "session": payload["session"]}

    async def exercise() -> None:
        nonlocal connector
        connector, pool = lwd_create_on_demand_pool(
            runtime=runtime,
            submit=submit,
            edge_name="edge-a",
            http_timeout_s=1.0,
            handshake_timeout_s=1.0,
            post_json=post_json,
        )
        pool.max_connections = 1
        first = await pool.ensure_link("cloud-a", 3, _membership(3))
        assert runtime.routes == [first]
        assert runtime.control_started[0][2] == 8

        with pool.pin(first):
            waiting = asyncio.create_task(
                pool.ensure_link("cloud-a", 4, _membership(4))
            )
            await asyncio.sleep(0)
            assert runtime.released == []
        await waiting

        assert runtime.released == [first]
        assert len(runtime.host_opened) == 2
        await pool.close()

    asyncio.run(exercise())
    connector.close()
