# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic membership HTTP and bounded cloud-discovery contracts."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import httpx
import pytest
from lwd_config_under_test import LwdTopology
from test_dynamic_membership import descriptor, local_payload, membership, prepare


def test_dp0_descriptor_and_session_routes_enforce_readiness() -> None:
    cloud = membership.LwdLocalCloud(descriptor())
    app = membership.create_lwd_dynamic_membership_app(cloud)

    async def exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://cloud.test"
        ) as client:
            for path in ("/v1/lwd/discovery", "/v1/lwd/descriptor"):
                response = await client.get(path)
                assert response.status_code == 503
                assert response.json()["error"] == "NOT_READY"

            cloud.set_self_ready()
            discovery = await client.get("/v1/lwd/discovery")
            assert discovery.status_code == 200
            assert discovery.json() == {
                "protocol_version": 1,
                "cloud_name": "cloud-a",
                "boot_id": "cloud-boot-a",
                "config_revision": "shared-revision",
                "coord_addr": "10.30.0.23",
                "coord_port": 18000,
            }
            described = await client.get("/v1/lwd/descriptor")
            assert described.status_code == 200
            assert (
                described.headers["ETag"] == f'"{cloud.descriptor.descriptor_revision}"'
            )
            assert [dp["coord_port"] for dp in described.json()["dp"]] == [18000, 18001]

            body = prepare(cloud.descriptor).to_dict()
            accepted = await client.post("/v1/lwd/connections/prepare", json=body)
            assert accepted.status_code == 202
            assert accepted.json() == {
                "status": "PRECONNECTING",
                "session": "session-a",
            }
            assert (
                await client.post("/v1/lwd/connections/prepare", json=body)
            ).json() == accepted.json()
            request = prepare(cloud.descriptor)
            cloud.report_dp_ready(request, 0)
            cloud.report_dp_ready(request, 1)
            status = await client.post("/v1/lwd/connections/status", json=body)
            assert status.status_code == 200
            assert status.json()["status"] == "READY"
            released = await client.post("/v1/lwd/connections/release", json=body)
            assert released.status_code == 202
            assert released.json()["status"] == "DRAINING"
            draining = await client.post("/v1/lwd/connections/status", json=body)
            assert draining.json()["status"] == "DRAINING"
            cloud.report_dp_released(request, 0)
            cloud.report_dp_released(request, 1)
            stale = await client.post("/v1/lwd/connections/status", json=body)
            assert stale.status_code == 200
            assert stale.json()["status"] == "DOWN"

    asyncio.run(exercise())


def test_prepare_reports_cloud_capacity_as_retryable() -> None:
    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    for index in range(64):
        cloud.prepare(
            prepare(
                cloud.descriptor,
                edge_name=f"edge-{index}",
                edge_boot_id=f"edge-boot-{index}",
                session=f"session-{index}",
            )
        )
    app = membership.create_lwd_dynamic_membership_app(cloud)

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://cloud.test"
        ) as client:
            response = await client.post(
                "/v1/lwd/connections/prepare",
                json=prepare(
                    cloud.descriptor,
                    edge_name="edge-overflow",
                    edge_boot_id="edge-boot-overflow",
                    session="session-overflow",
                ).to_dict(),
            )

        assert response.status_code == 503
        assert response.json()["error"] == "CAPACITY_EXCEEDED"

    asyncio.run(exercise())


def test_prepare_does_not_run_connection_builder_on_http_event_loop() -> None:
    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    builder_started = threading.Event()
    finish_builder = threading.Event()
    builder_thread: list[int] = []

    def build(request: Any) -> None:
        builder_thread.append(threading.get_ident())
        builder_started.set()
        assert finish_builder.wait(timeout=2)

    app = membership.create_lwd_dynamic_membership_app(cloud, on_prepare=build)

    async def exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://cloud.test"
        ) as client:
            http_thread = threading.get_ident()
            response = await client.post(
                "/v1/lwd/connections/prepare",
                json=prepare(cloud.descriptor).to_dict(),
            )
            assert response.status_code == 202
            assert builder_started.wait(timeout=1)
            assert builder_thread != [http_thread]
            assert (await client.get("/v1/lwd/descriptor")).status_code == 200
            finish_builder.set()

    try:
        asyncio.run(exercise())
    finally:
        finish_builder.set()


def test_scan_uses_bounded_targets_and_keeps_same_ip_clouds_separate() -> None:
    raw = local_payload("edge")
    raw["discovery"] = {
        "cloud_cidrs": ["10.30.0.23/32"],
        "coord_ports": [18000, 18001, 18002],
        "connect_concurrency": 2,
    }
    topology = LwdTopology.from_dict(raw)
    assert topology.discovery is not None
    calls: list[tuple[str, int, str, float]] = []

    def get_json(addr: str, port: int, path: str, timeout: float) -> dict[str, Any]:
        calls.append((addr, port, path, timeout))
        if port == 18002:
            raise TimeoutError("empty coordination slot")
        name = "cloud-a" if port == 18000 else "cloud-b"
        cloud = membership.LwdCloudDescriptor.from_dict(
            descriptor(name).to_dict() | {"coord_port": port}
        )
        if path == "/v1/lwd/discovery":
            return cloud.discovery_dict()
        assert path == "/v1/lwd/descriptor"
        return cloud.to_dict()

    scanner = membership.LwdCloudScanner(topology.discovery, get_json)
    found = scanner.scan_once()

    assert {cloud.cloud_name for cloud in found} == {"cloud-a", "cloud-b"}
    assert len(calls) == 5
    assert {call[:2] for call in calls} == {
        ("10.30.0.23", 18000),
        ("10.30.0.23", 18001),
        ("10.30.0.23", 18002),
    }


def test_scan_rejects_conflicting_incarnations_of_one_cloud_name() -> None:
    raw = local_payload("edge")
    raw["discovery"] = {
        "cloud_cidrs": ["10.30.0.1/32"],
        "coord_ports": [18000, 18001],
    }
    topology = LwdTopology.from_dict(raw)
    assert topology.discovery is not None

    def get_json(addr: str, port: int, path: str, timeout: float) -> dict[str, Any]:
        boot_id = "cloud-boot-a" if port == 18000 else "cloud-boot-new"
        cloud = membership.LwdCloudDescriptor.from_dict(
            descriptor().to_dict()
            | {"boot_id": boot_id, "coord_addr": addr, "coord_port": port}
        )
        if path == "/v1/lwd/discovery":
            return cloud.discovery_dict()
        return cloud.to_dict()

    scanner = membership.LwdCloudScanner(topology.discovery, get_json)
    with pytest.raises(membership.LwdMembershipError, match="conflict"):
        scanner.scan_once()


def test_dynamic_routes_mount_only_on_dp0_without_replacing_business_routes() -> None:
    from fastapi import FastAPI

    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    app = FastAPI()

    @app.post("/v1/lwd/probe")
    async def probe() -> dict[str, str]:
        return {"owner": "original-dp"}

    membership.mount_lwd_dynamic_membership(app, cloud, dp_idx=1)
    assert not any(
        getattr(route, "path", None) == "/v1/lwd/discovery" for route in app.routes
    )
    membership.mount_lwd_dynamic_membership(app, cloud, dp_idx=0)

    async def exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://cloud.test"
        ) as client:
            discovered = await client.get("/v1/lwd/discovery")
            assert discovered.status_code == 200
            probed = await client.post("/v1/lwd/probe")
            assert probed.json() == {"owner": "original-dp"}

    asyncio.run(exercise())


def test_on_demand_dp_exposes_only_its_public_session_routes() -> None:
    from fastapi import FastAPI

    scoped = descriptor().to_dict()
    scoped["dp"] = [scoped["dp"][1]]
    scoped["cloud_dp_size"] = 2
    cloud = membership.LwdLocalCloud(membership.LwdCloudDescriptor.from_dict(scoped))
    cloud.set_self_ready()
    app = FastAPI()
    membership.mount_lwd_dynamic_membership(app, cloud, dp_idx=1, on_demand=True)

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://cloud.test"
        ) as client:
            assert (await client.get("/v1/lwd/discovery")).status_code == 404
            assert (await client.get("/v1/lwd/descriptor")).status_code == 404
            response = await client.post(
                "/v1/lwd/connections/prepare",
                json=prepare(cloud.descriptor, dp_indices=[1]).to_dict(),
            )
            assert response.status_code == 202
            assert response.json()["status"] == "PRECONNECTING"

    asyncio.run(exercise())


def test_on_demand_startup_needs_only_the_scoped_dp() -> None:
    scoped = descriptor().to_dict()
    scoped["dp"] = [scoped["dp"][1]]
    scoped["cloud_dp_size"] = 2
    cloud = membership.LwdLocalCloud(membership.LwdCloudDescriptor.from_dict(scoped))
    startup = membership.LwdCloudStartup(cloud, dp_indices=(1,))

    with pytest.raises(membership.LwdMembershipError, match="NOT_READY"):
        cloud.describe()
    startup.mark_dp_ready(1)
    assert cloud.describe() == cloud.descriptor


def test_on_demand_startup_group_releases_each_dp_independently() -> None:
    clouds = []
    startups = {}
    for dp_idx in (1, 3):
        scoped = descriptor().to_dict()
        scoped["dp"] = [scoped["dp"][1] | {"dp_idx": dp_idx}]
        scoped["cloud_dp_size"] = 4
        cloud = membership.LwdLocalCloud(
            membership.LwdCloudDescriptor.from_dict(scoped)
        )
        clouds.append(cloud)
        startups[dp_idx] = membership.LwdCloudStartup(cloud, (dp_idx,))
    group = membership.LwdCloudStartupGroup(startups)

    group.mark_dp_ready(3)
    with pytest.raises(membership.LwdMembershipError, match="NOT_READY"):
        clouds[0].describe()
    assert clouds[1].describe() == clouds[1].descriptor
    group.mark_dp_ready(1)
    assert clouds[0].describe() == clouds[0].descriptor


def test_cloud_startup_requires_every_dp_before_descriptor_is_served() -> None:
    cloud = membership.LwdLocalCloud(descriptor())
    startup = membership.LwdCloudStartup(cloud, dp_indices=(0, 1))
    with pytest.raises(membership.LwdMembershipError, match="NOT_READY"):
        cloud.describe()

    startup.mark_dp_ready(0)
    with pytest.raises(membership.LwdMembershipError, match="NOT_READY"):
        cloud.describe()
    startup.mark_dp_ready(0)
    with pytest.raises(membership.LwdMembershipError, match="NOT_READY"):
        cloud.describe()

    startup.mark_dp_ready(1)
    assert cloud.describe() == cloud.descriptor
    with pytest.raises(ValueError, match="unknown DP"):
        startup.mark_dp_ready(2)


def test_edge_discovery_driver_builds_clouds_independently_and_idempotently() -> None:
    raw = local_payload("edge")
    raw["discovery"] = {
        "cloud_cidrs": ["10.30.0.23/32"],
        "coord_ports": [18000, 18001],
        "connect_concurrency": 2,
    }
    topology = LwdTopology.from_dict(raw)
    assert topology.discovery is not None

    def get_json(addr: str, port: int, path: str, timeout: float) -> dict[str, Any]:
        cloud = membership.LwdCloudDescriptor.from_dict(
            descriptor("cloud-a" if port == 18000 else "cloud-b").to_dict()
            | {"coord_port": port}
        )
        return cloud.discovery_dict() if path.endswith("discovery") else cloud.to_dict()

    class Driver:
        def __init__(self) -> None:
            self.prepared: list[str] = []
            self.connected: list[tuple[str, int]] = []
            self.ready: list[str] = []
            self.fail_cloud_b = True

        def prepare(self, desc: Any, request: Any) -> None:
            self.prepared.append(desc.cloud_name)

        def connect(self, key: Any, request: Any) -> None:
            if key.cloud_name == "cloud-b" and self.fail_cloud_b:
                self.fail_cloud_b = False
                raise OSError("cloud-b is still starting")
            self.connected.append((key.cloud_name, key.dp_idx))

        def on_ready(self, view: Any) -> None:
            self.ready.append(view.descriptor.cloud_name)

        def check_session(self, view: Any) -> Any:
            return membership.LwdSessionVerdict.LIVE

    scanner = membership.LwdCloudScanner(topology.discovery, get_json)
    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")
    driver = Driver()
    now = [0.0]
    discovery = membership.LwdEdgeDiscovery(
        scanner, edge, driver, monotonic=lambda: now[0]
    )

    discovery.run_once()
    assert edge.ready("cloud-a", 0)
    assert not edge.ready("cloud-b", 0)
    assert driver.ready == ["cloud-a"]

    now[0] = 1.0
    discovery.run_once()
    assert edge.ready("cloud-b", 1)
    assert driver.ready == ["cloud-a", "cloud-b"]
    assert driver.prepared.count("cloud-a") == 1
    assert driver.connected.count(("cloud-a", 0)) == 1

    discovery.run_once()
    assert driver.prepared.count("cloud-b") == 2
    assert len(driver.connected) == 4


def test_edge_discovery_service_runs_in_background_and_stops() -> None:
    raw = local_payload("edge")
    raw["discovery"] = {
        "cloud_cidrs": ["10.30.0.23/32"],
        "coord_ports": [18000],
    }
    topology = LwdTopology.from_dict(raw)
    assert topology.discovery is not None
    first_scan = threading.Event()

    def get_json(addr: str, port: int, path: str, timeout: float) -> dict[str, Any]:
        first_scan.set()
        cloud = descriptor()
        return cloud.discovery_dict() if path.endswith("discovery") else cloud.to_dict()

    class Driver:
        def prepare(self, desc: Any, request: Any) -> None:
            pass

        def connect(self, key: Any, request: Any) -> None:
            pass

        def on_ready(self, view: Any) -> None:
            pass

        def check_session(self, view: Any) -> Any:
            return membership.LwdSessionVerdict.LIVE

    edge = membership.LwdEdgeMembership("edge-a", "edge-boot-a")
    scanner = membership.LwdCloudScanner(topology.discovery, get_json)
    discovery = membership.LwdEdgeDiscovery(scanner, edge, Driver())
    service = membership.LwdEdgeDiscoveryService(discovery, scan_interval_s=0.05)
    service.start()
    try:
        assert first_scan.wait(timeout=1)
        deadline = threading.Event()
        while not edge.ready("cloud-a", 1):
            assert not deadline.wait(timeout=0.01), "background preconnect timed out"
    finally:
        service.stop()
    assert not service.is_alive()


def test_non_dp0_internal_prepare_does_not_expose_public_discovery() -> None:
    from fastapi import FastAPI

    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    prepared = threading.Event()
    app = FastAPI()
    membership.mount_lwd_dynamic_membership(
        app,
        cloud,
        dp_idx=1,
        on_prepare=lambda request: prepared.set(),
    )

    async def exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://cloud.test"
        ) as client:
            assert (await client.get("/v1/lwd/discovery")).status_code == 404
            response = await client.post(
                "/v1/lwd/internal/connections/prepare",
                json=prepare(cloud.descriptor).to_dict(),
            )
            assert response.status_code == 202

    asyncio.run(exercise())
    assert prepared.wait(timeout=1)


def test_internal_ready_reports_reach_dp0_with_session_fencing() -> None:
    from fastapi import FastAPI

    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    request = prepare(cloud.descriptor)
    cloud.prepare(request)
    app = FastAPI()
    membership.mount_lwd_dynamic_membership(
        app,
        cloud,
        dp_idx=0,
        on_ready=lambda report: cloud.report_dp_ready(report.request, report.dp_idx),
    )

    async def exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://cloud.test"
        ) as client:
            body = {"request": request.to_dict(), "dp_idx": 1}
            first = await client.post("/v1/lwd/internal/connections/ready", json=body)
            assert first.status_code == 202
            assert first.json()["status"] == "PRECONNECTING"
            cloud.report_dp_ready(request, 0)
            ready = await client.post("/v1/lwd/internal/connections/ready", json=body)
            assert ready.status_code == 200
            assert ready.json()["status"] == "READY"

    asyncio.run(exercise())


def test_internal_routes_without_callbacks_fail_instead_of_accepting_work() -> None:
    from fastapi import FastAPI

    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    app = FastAPI()
    membership.mount_lwd_dynamic_membership(app, cloud, dp_idx=0)

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://cloud.test"
        ) as client:
            response = await client.post(
                "/v1/lwd/internal/connections/prepare",
                json=prepare(cloud.descriptor).to_dict(),
            )
            assert response.status_code == 400

    asyncio.run(exercise())


def test_new_edge_boot_releases_the_old_session_instead_of_preparing_the_new_one() -> (
    None
):
    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    old_request = prepare(cloud.descriptor)
    cloud.prepare(old_request)
    new_request = prepare(
        cloud.descriptor, edge_boot_id="edge-boot-new", session="session-new"
    )
    released: list[Any] = []
    prepared: list[Any] = []
    release_called = threading.Event()

    def release(request: Any) -> None:
        released.append(request)
        release_called.set()

    app = membership.create_lwd_dynamic_membership_app(
        cloud, on_prepare=prepared.append, on_release=release
    )

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://cloud.test"
        ) as client:
            response = await client.post(
                "/v1/lwd/connections/prepare", json=new_request.to_dict()
            )
            assert response.status_code == 202
            assert response.json() == {
                "status": "DRAINING",
                "session": old_request.session,
            }

    asyncio.run(exercise())
    assert release_called.wait(timeout=1), "old session was not released"
    assert released == [old_request]
    assert prepared == []


def test_release_drains_every_dp_before_forgetting_the_session() -> None:
    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    request = prepare(cloud.descriptor)
    cloud.prepare(request)
    cloud.report_dp_ready(request, 0)
    cloud.report_dp_ready(request, 1)

    assert cloud.release(request) is membership.LwdSessionState.DRAINING
    with pytest.raises(membership.LwdMembershipError, match="DRAINING"):
        cloud.report_dp_ready(request, 0)
    assert cloud.report_dp_released(request, 0) is membership.LwdSessionState.DRAINING
    assert cloud.status(request).status is membership.LwdSessionState.DRAINING
    assert cloud.report_dp_released(request, 1) is membership.LwdSessionState.DOWN
    assert cloud.status(request).status is membership.LwdSessionState.DOWN


def test_release_route_notifies_datapaths_for_an_active_session() -> None:
    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    request = prepare(cloud.descriptor)
    cloud.prepare(request)
    cloud.report_dp_ready(request, 0)
    cloud.report_dp_ready(request, 1)
    released: list[Any] = []
    app = membership.create_lwd_dynamic_membership_app(
        cloud, on_release=released.append
    )

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://cloud.test"
        ) as client:
            response = await client.post(
                "/v1/lwd/connections/release", json=request.to_dict()
            )
            assert response.status_code == 202
            assert response.json() == {
                "status": "DRAINING",
                "session": request.session,
            }

    asyncio.run(exercise())
    assert released == [request]


def test_release_route_does_not_redrive_a_down_session() -> None:
    cloud = membership.LwdLocalCloud(descriptor())
    cloud.set_self_ready()
    request = prepare(cloud.descriptor)
    cloud.prepare(request)
    cloud.release(request)
    cloud.report_dp_released(request, 0)
    cloud.report_dp_released(request, 1)
    released: list[Any] = []
    app = membership.create_lwd_dynamic_membership_app(
        cloud, on_release=released.append
    )

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://cloud.test"
        ) as client:
            response = await client.post(
                "/v1/lwd/connections/release", json=request.to_dict()
            )
            assert response.status_code == 202
            assert response.json() == {
                "status": "DOWN",
                "session": request.session,
            }

    asyncio.run(exercise())
    assert released == []
