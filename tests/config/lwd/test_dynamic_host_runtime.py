# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic Host UCX bootstrap tests without importing a device runtime."""

from __future__ import annotations
import __future__

import ast
import dataclasses
import enum
import hashlib
import sys
import types
from pathlib import Path
from typing import Any, Literal, Optional, Union

import pytest
from lwd_config_under_test import LwdConfig, LwdTopology
from lwd_config_under_test.topology import (
    LwdConnectionId,
    LwdDP,
    LwdDPConnection,
    LwdQosDataPlane,
)
from test_dynamic_membership import local_payload


class LwdChannelType(enum.Enum):
    UP = "lwd_up"
    DOWN = "lwd_down"


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm/distributed/lwd/host/lwd_host_channels.py"


@dataclasses.dataclass(frozen=True)
class _IoConfig:
    op: Literal["send", "recv"]
    device: str
    up_block_mb: int
    down_block_mb: int
    up_buffer_count: int = 4
    down_buffer_count: int = 4
    host: str = ""
    port: int = 0
    serve: bool = False
    token: int = 0
    listener: Any = None
    transport_mode: str = "embedded"
    transport_backend: str = "uct"
    traffic_class: int | None = None
    sl: int | None = None
    dp_addr: str = ""
    submit_wait_ready_s: float = 5.0
    recv_pairing_timeout_s: float = 60.0
    seqno_gap_timeout_s: float = 5.0


class _Io:
    def __init__(self, channel: LwdChannelType, stream: Any, config: _IoConfig):
        self.channel = channel
        self.config = config
        self.closed = False
        self.wait_results: list[bool] = []
        self.restart_callbacks: list[Any] = []
        self.broken_callbacks: list[Any] = []

    def on_peer_restart(self, callback: Any) -> None:
        self.restart_callbacks.append(callback)

    def on_broken(self, callback: Any) -> None:
        self.broken_callbacks.append(callback)

    def wait_ready(self, timeout: float = 0) -> bool:
        return self.wait_results.pop(0) if self.wait_results else True

    def shutdown(self, timeout: float = 2.0) -> None:
        self.closed = True


class _Listener:
    def __init__(self, addr: str, port: int) -> None:
        self.addr = addr
        self.port = port
        self.started = False

    def start(self) -> None:
        self.started = True

    def close(self) -> None:
        pass


class _Logger:
    def __getattr__(self, name: str) -> Any:
        return lambda *args, **kwargs: None


def _load_host_channels() -> types.SimpleNamespace:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    body = [
        node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    host = types.ModuleType("lwd_dynamic_host_under_test")
    host.__package__ = "vllm.distributed.lwd.host"
    sys.modules[host.__name__] = host
    hook_name = "vllm.v1.lwd_control.lwd_comm.lwd_restart_hooks"
    for package_name in (
        "vllm",
        "vllm.distributed",
        "vllm.distributed.lwd",
        "vllm.distributed.lwd.host",
        "vllm.v1",
        "vllm.v1.lwd_control",
        "vllm.v1.lwd_control.lwd_comm",
    ):
        package = types.ModuleType(package_name)
        package.__path__ = []
        sys.modules[package_name] = package
    hook_module = types.ModuleType(hook_name)
    hook_module.register_cloud_restart_hook = lambda hook: None  # type: ignore[attr-defined]
    sys.modules[hook_name] = hook_module
    data_plane_name = "vllm.distributed.lwd.lwd_data_plane"
    data_plane = types.ModuleType(data_plane_name)
    data_plane.lwd_get_data_plane = lambda: types.SimpleNamespace(  # type: ignore[attr-defined]
        shutdown=lambda timeout: None
    )
    sys.modules[data_plane_name] = data_plane
    namespace = host.__dict__
    namespace.update(
        {
            "annotations": __future__.annotations,
            "Any": Any,
            "Callable": __import__("collections.abc", fromlist=["Callable"]).Callable,
            "Literal": Literal,
            "Optional": Optional,
            "Union": Union,
            "SimpleNamespace": types.SimpleNamespace,
            "dataclass": dataclasses.dataclass,
            "hashlib": hashlib,
            "torch": types.SimpleNamespace(Stream=lambda **kwargs: object()),
            "LwdConnectionId": LwdConnectionId,
            "LwdDP": LwdDP,
            "LwdDPConnection": LwdDPConnection,
            "LwdQosDataPlane": LwdQosDataPlane,
            "LwdChannelType": LwdChannelType,
            "LwdBaseUcxChannelIo": _Io,
            "LwdBaseUcxChannelIoConfig": _IoConfig,
            "LwdUcxListener": _Listener,
            "_ucx_backend": types.SimpleNamespace(
                listener_class=lambda backend: host.LwdUcxListener
            ),
            "get_current_vllm_config": lambda: None,
            "get_tensor_model_parallel_rank": lambda: 0,
            "lwd_logger": _Logger(),
            "hash_layer_count": lambda config: 0,
            "register_data_plane_add_hook": lambda hook: None,
            "ucx_block_policy": types.SimpleNamespace(
                LwdUcxBlockPolicyError=ValueError,
                resolve=lambda **kwargs: types.SimpleNamespace(
                    warnings=(),
                    model_type="test",
                    max_num_batched_tokens=64,
                    per_token_elements=16,
                    raw_mib=0.001,
                    auto_up_block_mb=1,
                    source="test",
                    up_block_mb=1,
                ),
            ),
        }
    )
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return host  # type: ignore[return-value]


@pytest.fixture
def host() -> types.SimpleNamespace:
    return _load_host_channels()


def _dynamic_lwd_config(role: str) -> LwdConfig:
    cloud = role == "cloud"
    topology = LwdTopology.from_dict(
        {
            "deployment": {
                "scene": "lwd_cluster",
                "dynamic_membership": True,
                "data_plane_comm": "host",
                "data_plane_host": {
                    "deployment": "in_process",
                    "up_buffer_size": 1,
                    "down_buffer_size": 1,
                },
            },
            "feature_ctrl": {},
            "name": f"{role}-a",
            "dp": [
                {
                    "dp_idx": 0,
                    "addr": "10.30.0.23" if cloud else "10.10.0.31",
                    **(
                        {"coord_port": 18000, "ctrl_port": 18100, "data_port": 18200}
                        if cloud
                        else {}
                    ),
                },
                *(
                    [
                        {
                            "dp_idx": 1,
                            "addr": "10.30.0.24",
                            "coord_port": 18000,
                            "ctrl_port": 18100,
                            "data_port": 18200,
                        }
                    ]
                    if cloud
                    else []
                ),
            ],
            "coordination": {
                "enabled": True,
                "listen_host": "127.0.0.1",
                "placement_only": not cloud,
            },
            **(
                {}
                if cloud
                else {
                    "discovery": {
                        "cloud_cidrs": ["10.30.0.0/30"],
                        "coord_ports": [18000],
                    }
                }
            ),
        }
    )
    return LwdConfig.from_topology("local.yaml", role, 0, topology)


def _vllm_config(lwd_config: LwdConfig) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        lwd_config=lwd_config,
        device_config=types.SimpleNamespace(device_type="cpu"),
        model_config=types.SimpleNamespace(
            hf_config={
                "model_type": "test",
                "hidden_size": 16,
                "num_hidden_layers": 1,
                "num_hash_layers": 0,
            }
        ),
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=64),
    )


def _dynamic_vllm_config(
    role: str, *, lwd_config: LwdConfig | None = None
) -> types.SimpleNamespace:
    return _vllm_config(lwd_config or _dynamic_lwd_config(role))


def _static_plan_lwd_config() -> LwdConfig:
    topology = LwdTopology.from_dict(
        {
            "deployment": {
                "scene": "edge_share",
                "edges_num": 2,
                "clouds_num": 2,
                "data_plane_comm": "host",
                "data_plane_host": {
                    "deployment": "in_process",
                    "up_buffer_size": 1,
                    "down_buffer_size": 1,
                },
            },
            "feature_ctrl": {},
            "edges": [
                {
                    "id": 0,
                    "api": {"rpc_port": "10.10.0.31:8100"},
                    "dp": [{"dp_idx": 0, "addr": "10.10.0.31"}],
                },
                {"id": 1, "dp": [{"dp_idx": 0, "addr": "10.10.0.32"}]},
            ],
            "clouds": [
                {
                    "id": 0,
                    "coordination": {"enabled": True, "listen_host": "127.0.0.1"},
                    "dp": [
                        {
                            "dp_idx": 0,
                            "addr": "10.30.0.23",
                            "ctrl_port": 18100,
                            "data_port": 18200,
                            "coord_port": 18000,
                        }
                    ],
                },
                {
                    "id": 1,
                    "coordination": {"enabled": True, "listen_host": "127.0.0.1"},
                    "dp": [
                        {
                            "dp_idx": 0,
                            "addr": "10.30.0.24",
                            "ctrl_port": 18100,
                            "data_port": 18201,
                            "coord_port": 18001,
                        }
                    ],
                },
            ],
            "instance_links": [
                {"edge": 0, "cloud": 0},
                {"edge": 1, "cloud": 1},
            ],
        }
    )
    return LwdConfig.from_topology("plan.yaml", "edge", 0, topology)


def _static_plan_vllm_config() -> types.SimpleNamespace:
    return _vllm_config(_static_plan_lwd_config())


def test_dynamic_cloud_without_edges_binds_its_local_shared_listener(
    host: types.SimpleNamespace,
) -> None:
    listeners = []

    class Listener(_Listener):
        def __init__(self, addr: str, port: int) -> None:
            super().__init__(addr, port)
            listeners.append(self)

    host.LwdUcxListener = Listener
    host._my_dp_rank = lambda: 1
    host._my_instance_rank = lambda: 0
    host.lwd_dp_endpoint_rank = lambda: 0
    host.get_current_vllm_config = lambda: _dynamic_vllm_config("cloud")

    host.lwd_init_host_channels()

    assert [(listener.addr, listener.port) for listener in listeners] == [
        ("10.30.0.24", 18200)
    ]
    assert listeners[0].started
    assert host._UCX_CHANNELS_INITIALIZED
    assert host._UCX_IOS == {}


def test_on_demand_cloud_dp1_binds_its_local_shared_listener(
    host: types.SimpleNamespace,
) -> None:
    raw = local_payload("cloud")
    raw.pop("dp")
    raw["gateway"] = {"enabled": True}
    config = LwdConfig.from_topology(
        "local.yaml", "cloud", 0, LwdTopology.from_dict(raw)
    )
    topology = config.topology.with_resolved_local_instance(
        "cloud-a",
        (
            LwdDP(
                dp_idx=1,
                addr="10.30.0.24",
                ctrl_port=30008,
                coord_port=30108,
                data_port=16674,
            ),
        ),
    )
    resolved = dataclasses.replace(
        LwdConfig.from_topology("local.yaml", "cloud", 0, topology),
        cloud_dp_size=2,
    )
    vllm_config = _dynamic_vllm_config("cloud", lwd_config=resolved)
    listeners = []

    class Listener(_Listener):
        def __init__(self, addr: str, port: int) -> None:
            super().__init__(addr, port)
            listeners.append(self)

    host.LwdUcxListener = Listener
    host._my_dp_rank = lambda: 1
    host._my_instance_rank = lambda: 0
    host.lwd_dp_endpoint_rank = lambda: 0
    host.get_current_vllm_config = lambda: vllm_config

    host.lwd_init_host_channels()

    assert [(listener.addr, listener.port) for listener in listeners] == [
        ("10.30.0.24", 16674)
    ]
    assert listeners[0].started
    assert host._UCX_CHANNELS_INITIALIZED


def test_dynamic_cloud_listener_outlives_connection_replacement(
    host: types.SimpleNamespace,
) -> None:
    listeners = []

    class Listener(_Listener):
        def __init__(self, addr: str, port: int) -> None:
            super().__init__(addr, port)
            self.closed = False
            listeners.append(self)

        def close(self) -> None:
            self.closed = True

    host.LwdUcxListener = Listener
    host._my_dp_rank = lambda: 1
    host._my_instance_rank = lambda: 0
    host.lwd_dp_endpoint_rank = lambda: 0
    host.get_current_vllm_config = lambda: _dynamic_vllm_config("cloud")
    host.lwd_init_host_channels()
    listener = listeners[0]

    for edge_name in ("edge-a", "edge-a-restarted"):
        connection = LwdDPConnection(
            LwdConnectionId(edge_name, "cloud-a", 1),
            LwdDP(dp_idx=0, addr="10.10.0.31"),
            LwdDP(dp_idx=1, addr="10.30.0.24", data_port=18200),
        )
        assert host.lwd_add_runtime_connection(connection)
        assert host.lwd_remove_runtime_connection(connection.connection_id)
        assert host.lwd_host_has_listener(1)
        assert host._UCX_LISTENERS[("uct", "cloud-a", 1)] is listener
        assert not listener.closed

    host.lwd_destroy_host_channels()
    assert listener.closed


def test_dynamic_edge_without_clouds_finishes_empty_host_initialization(
    host: types.SimpleNamespace,
) -> None:
    host._my_dp_rank = lambda: 0
    host._my_instance_rank = lambda: 0
    host.lwd_dp_endpoint_rank = lambda: 0
    host.get_current_vllm_config = lambda: _dynamic_vllm_config("edge")
    host.lwd_warm_up_host_channels = lambda: pytest.fail(
        "an edge with no discovered clouds must not warm up"
    )

    host.lwd_init_host_channels()

    assert host._UCX_CHANNELS_INITIALIZED
    assert host._UCX_IOS == {}


def test_static_plan_edge_without_clouds_finishes_empty_host_initialization(
    host: types.SimpleNamespace,
) -> None:
    host._my_dp_rank = lambda: 0
    host._my_instance_rank = lambda: 0
    host.lwd_dp_endpoint_rank = lambda: 0
    host.get_current_vllm_config = lambda: _static_plan_vllm_config()
    host.lwd_warm_up_host_channels = lambda: pytest.fail(
        "a static plan edge with no admitted pairs must not warm up"
    )

    host.lwd_init_host_channels()

    assert host._UCX_CHANNELS_INITIALIZED
    assert host._UCX_IOS == {}
    assert host._CACHED_PLAN is not None


def test_static_plan_edge_adds_host_links_on_runtime_admission(
    host: types.SimpleNamespace,
) -> None:
    host._my_dp_rank = lambda: 0
    host._my_instance_rank = lambda: 0
    host.lwd_dp_endpoint_rank = lambda: 0
    config = _static_plan_vllm_config()
    host.get_current_vllm_config = lambda: config
    host.lwd_warm_up_host_channels = lambda: pytest.fail(
        "a static plan edge with no admitted pairs must not warm up"
    )
    host.lwd_init_host_channels()

    lwd_config = config.lwd_config
    assert lwd_config.initial_connections == ()
    connection = lwd_config.connections[0]
    assert host.lwd_add_runtime_connection(connection) is True

    assert len(host._UCX_IOS) == 2
    assert {key[:3] for key in host._UCX_IOS} == {
        (
            connection.connection_id.edge_id,
            connection.connection_id.cloud_id,
            connection.connection_id.dp_idx,
        )
    }


def test_named_dynamic_token_does_not_collide_with_static_numeric_identity(
    host: types.SimpleNamespace,
) -> None:
    named = host._link_token("0", "0", 0, LwdChannelType.UP)
    numeric = host._link_token(0, 0, 0, LwdChannelType.UP)

    assert named != numeric


def test_runtime_connection_removal_closes_ios_and_returns_memory(
    host: types.SimpleNamespace,
) -> None:
    connection = LwdConnectionId("edge-a", "cloud-a", 0)
    host._UCX_IOS = {
        ("edge-a", "cloud-a", 0, LwdChannelType.UP, "recv"): _Io(
            LwdChannelType.UP, None, _IoConfig("recv", "cpu", 1, 1)
        ),
        ("edge-a", "cloud-a", 0, LwdChannelType.DOWN, "send"): _Io(
            LwdChannelType.DOWN, None, _IoConfig("send", "cpu", 1, 1)
        ),
        ("edge-b", "cloud-a", 0, LwdChannelType.UP, "recv"): _Io(
            LwdChannelType.UP, None, _IoConfig("recv", "cpu", 1, 1)
        ),
    }
    host._ALLOCATED_MB = 24
    # cloud-side cached plan (UP recv / DOWN send): this role's counts make
    # one pair 4*1 + 1*1 = 5 MiB
    host._CACHED_PLAN = types.SimpleNamespace(
        up_block_mb=1, down_block_mb=1, up_buffer_count=4, down_buffer_count=1
    )

    assert host.lwd_remove_runtime_connection(connection) is True

    assert [io.closed for io in host._UCX_IOS.values()] == [False]
    assert list(host._UCX_IOS) == [("edge-b", "cloud-a", 0, LwdChannelType.UP, "recv")]
    assert host._ALLOCATED_MB == 19
    assert host.lwd_remove_runtime_connection(connection) is False


def test_failed_io_shutdown_still_unregisters_but_keeps_memory_counted(
    host: types.SimpleNamespace,
) -> None:
    class FlakyIo(_Io):
        def __init__(self, *args: Any) -> None:
            super().__init__(*args)
            self.failures = 1

        def shutdown(self, timeout: float = 2.0) -> None:
            if self.failures:
                self.failures -= 1
                raise RuntimeError("UCX IO thread did not stop")
            super().shutdown(timeout)

    connection = LwdConnectionId("edge-a", "cloud-a", 0)
    up = _Io(LwdChannelType.UP, None, _IoConfig("recv", "cpu", 1, 1))
    down = FlakyIo(LwdChannelType.DOWN, None, _IoConfig("send", "cpu", 1, 1))
    keys = [
        ("edge-a", "cloud-a", 0, LwdChannelType.UP, "recv"),
        ("edge-a", "cloud-a", 0, LwdChannelType.DOWN, "send"),
    ]
    host._UCX_IOS = dict(zip(keys, (up, down), strict=True))
    host._ALLOCATED_MB = 8
    # cloud-side cached plan (UP recv / DOWN send): this role's counts make
    # one pair 4*1 + 1*1 = 5 MiB
    host._CACHED_PLAN = types.SimpleNamespace(
        up_block_mb=1, down_block_mb=1, up_buffer_count=4, down_buffer_count=1
    )

    with pytest.raises(RuntimeError, match="did not stop"):
        host.lwd_remove_runtime_connection(connection)

    assert up.closed
    # A half-closed IO must never stay registered: the idempotent replay in
    # lwd_add_runtime_connection would route later requests through a dead
    # channel pair instead of rebuilding -- the network-break wedge. The
    # failed direction is dropped together with the successful one.
    assert host._UCX_IOS == {}
    # The failed direction's pinned blocks really are still pinned until
    # its stuck thread unwinds, so the accounting keeps counting them.
    assert host._ALLOCATED_MB == 8
    assert host.lwd_remove_runtime_connection(connection) is False
    assert host._UCX_IOS == {}
    assert host._ALLOCATED_MB == 8


def test_cloud_restart_log_accepts_a_named_cloud(
    host: types.SimpleNamespace,
) -> None:
    reasons = []
    io = types.SimpleNamespace(force_teardown=reasons.append)
    host._UCX_IOS = {
        ("edge-a", "cloud-a", 0, LwdChannelType.UP, "send"): io,
    }
    host._CACHED_PLAN = types.SimpleNamespace(sidecar=False)
    lines = []

    class Logger:
        @staticmethod
        def error(message: str, *args: Any) -> None:
            lines.append(message % args)

    host.lwd_logger = Logger()

    host._teardown_cloud_dp("cloud-a", 0, "boot id changed")

    assert lines == [
        "[LWD] cloud restart hook: tearing down 1 link(s) of "
        "cloud=cloud-a dp=0 (boot id changed)"
    ]
    assert reasons == ["boot id changed"]


def test_runtime_ready_requires_both_ucx_directions(
    host: types.SimpleNamespace,
) -> None:
    connection = LwdConnectionId("edge-a", "cloud-a", 0)
    up = _Io(LwdChannelType.UP, None, _IoConfig("send", "cpu", 1, 1))
    down = _Io(LwdChannelType.DOWN, None, _IoConfig("recv", "cpu", 1, 1))
    up.wait_results = [True]
    down.wait_results = [False]
    host._UCX_IOS = {
        ("edge-a", "cloud-a", 0, LwdChannelType.UP, "send"): up,
        ("edge-a", "cloud-a", 0, LwdChannelType.DOWN, "recv"): down,
    }

    assert host.lwd_wait_runtime_connection(connection, timeout_s=0.01) is False
    assert up.wait_results == []
    assert down.wait_results == []


def test_gpu_edge_worker_delegates_dynamic_host_connection_lifecycle() -> None:
    source = ROOT / "vllm/v1/worker/lwd_edge/lwd_edge_worker.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    worker_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LwdEdgeWorker"
    )
    names = {
        "lwd_build_runtime_connection",
        "lwd_wait_runtime_connection",
        "lwd_remove_runtime_connection",
    }
    methods = [
        node
        for node in worker_class.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                ast.ClassDef(
                    name="LwdEdgeWorkerUnderTest",
                    bases=[],
                    keywords=[],
                    body=methods,
                    decorator_list=[],
                ),
            ],
            type_ignores=[],
        )
    )
    events = []
    connection = LwdDPConnection(
        LwdConnectionId("edge-a", "cloud-a", 0),
        LwdDP(dp_idx=0, addr="10.10.0.31"),
        LwdDP(dp_idx=0, addr="10.30.0.23", data_port=18200),
    )
    host = types.SimpleNamespace(has_io=True)
    host.lwd_add_runtime_connection = lambda target: target == connection
    host.lwd_wait_runtime_connection = lambda target, timeout: (target, timeout)
    host.lwd_host_has_io = lambda: host.has_io
    host.lwd_remove_runtime_connection = (
        lambda target: target == connection.connection_id
    )
    tensor_rank = 0
    scope: dict[str, Any] = {
        "lwd_host_channels": host,
        "get_tensor_model_parallel_rank": lambda: tensor_rank,
    }
    exec(compile(module, str(source), "exec"), scope)
    worker = scope["LwdEdgeWorkerUnderTest"]()
    worker.comm_service = types.SimpleNamespace(
        reset_connection=lambda target: events.append(("reset", target)),
        abort_connection=lambda target, error: events.append(
            ("abort", target, str(error))
        ),
    )

    assert worker.lwd_build_runtime_connection(connection) is True
    assert worker.lwd_wait_runtime_connection(connection.connection_id, 2.5) == (
        connection.connection_id,
        2.5,
    )
    assert worker.lwd_remove_runtime_connection(connection.connection_id) is True
    assert events == [
        ("reset", connection.connection_id),
        (
            "abort",
            connection.connection_id,
            "[LWD] dynamic connection was replaced",
        ),
    ]

    host.has_io = False
    assert worker.lwd_remove_runtime_connection(connection.connection_id) is None
    assert len(events) == 2

    tensor_rank = 1
    assert worker.lwd_build_runtime_connection(connection) is None
    assert worker.lwd_wait_runtime_connection(connection.connection_id, 2.5) is None
    assert len(events) == 2


@pytest.mark.parametrize(
    ("role", "edge_id", "cloud_id", "callback_count"),
    [
        ("cloud", "edge-a", "cloud-a", 0),
        ("edge", "edge-a", "cloud-a", 1),
        ("cloud", 0, 0, 1),
    ],
)
def test_dynamic_cloud_uses_prepare_as_its_only_sequence_reset_boundary(
    host: types.SimpleNamespace,
    role: str,
    edge_id: int | str,
    cloud_id: int | str,
    callback_count: int,
) -> None:
    connection = LwdDPConnection(
        LwdConnectionId(edge_id, cloud_id, 0),
        LwdDP(dp_idx=0, addr="10.10.0.31"),
        LwdDP(dp_idx=0, addr="10.30.0.23", data_port=18200),
    )
    # this role's counts as _resolve_buffer_counts resolves them:
    # cloud up 4, edge up 2, down 1 on both
    plan = host.LwdHostLinkPlan(
        role, "cpu", 1, 1, 4 if role == "cloud" else 2, 1, LwdQosDataPlane(), False
    )

    host._build_connection_ios(connection, None, plan)

    assert [len(io.restart_callbacks) for io in host._UCX_IOS.values()] == [
        callback_count,
        callback_count,
    ]


def test_connection_reset_recovers_sequence_and_failure_state() -> None:
    source = ROOT / "vllm/distributed/lwd/lwd_data_plane.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    plane_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LwdDataPlane"
    )
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                plane_class,
            ],
            type_ignores=[],
        )
    )
    scope: dict[str, Any] = {
        "threading": __import__("threading"),
        "time": __import__("time"),
        "lwd_logger": _Logger(),
        "lwd_observability": types.SimpleNamespace(count=lambda *args: None),
    }
    exec(compile(module, str(source), "exec"), scope)

    class _Queue:
        def __init__(self) -> None:
            self.reset_count = 0
            self.skips: list[int] = []

        def submit(self, request: Any) -> int:
            return request.seqno

        def reset_peer_baseline(self) -> None:
            self.reset_count += 1

        def skip_seqno(self, seqno: int, count_abort: bool = True) -> None:
            self.skips.append(seqno)

        def abort(self, error: BaseException) -> None:
            pass

    queues: list[_Queue] = []

    def next_queue(connection, channel, op) -> _Queue:
        queues.append(_Queue())
        return queues[-1]

    scope["_queue_factory"] = next_queue
    plane = scope["LwdDataPlane"]()
    connection = LwdConnectionId("edge-a", "cloud-a", 0)
    request = types.SimpleNamespace(
        op="recv", connection=connection, channel=LwdChannelType.UP, seqno=0
    )

    assert plane.submit_recv(request) == 0
    plane.reset_connection(connection)
    assert queues[0].reset_count == 1

    plane.abort_connection(connection, RuntimeError("old session failed"))
    plane.skip_seqno(LwdChannelType.UP, 7, connection)
    with pytest.raises(RuntimeError, match="has failed"):
        plane.submit_recv(request)
    plane.reset_connection(connection)

    assert plane.submit_recv(request) == 0
    assert len(queues) == 2
    assert queues[1].skips == []


class _StuckThread:
    def __init__(self) -> None:
        self.running = True

    def join(self, timeout: float) -> None:
        pass

    def is_alive(self) -> bool:
        return self.running


class _CloseRecorder:
    def __init__(self) -> None:
        self.close_count = 0

    def close(self, timeout: float | None = None) -> None:
        self.close_count += 1


def _transport_class(relative_path: str, method_names: tuple[str, ...]) -> Any:
    import contextlib
    import json
    import os
    import queue

    path = ROOT / relative_path
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    source_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name != "LwdUcxTransportPort"
        and any(
            isinstance(method, ast.FunctionDef) and method.name in method_names
            for method in node.body
        )
    )
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ClassDef(
                    name="LwdTransportUnderTest",
                    bases=[],
                    keywords=[],
                    body=[
                        node
                        for node in source_class.body
                        if isinstance(node, ast.FunctionDef)
                        and node.name in method_names
                    ],
                    decorator_list=[],
                )
            ],
            type_ignores=[],
        )
    )
    scope = {
        "contextlib": contextlib,
        "json": json,
        "os": os,
        "queue": queue,
        "_shm": types.SimpleNamespace(CMD_CLOSE=1),
        "_sock": types.SimpleNamespace(c_close=lambda fd: None),
    }
    exec(compile(module, str(path), "exec"), scope)
    return scope["LwdTransportUnderTest"]


def _transport(channel_class: Any, io_thread: _StuckThread) -> Any:
    transport = channel_class()
    transport._name = "test"
    transport._stopped = False
    transport._listener = None
    transport._ready = __import__("threading").Event()
    transport._broken_event = __import__("threading").Event()
    transport._stop_ev = __import__("threading").Event()
    transport._q = __import__("queue").Queue()
    transport._linkq = __import__("queue").Queue()
    transport._thread = io_thread
    transport._sup_thread = None
    transport._acc_thread = None
    transport._srv_fd = None
    transport._link = _CloseRecorder()
    transport._expects = {}
    transport._early = {}
    transport._early_count = 0
    transport._send_reqs = {}
    transport._cancel_posted_recvs = lambda: None
    return transport


@pytest.mark.parametrize(
    "relative_path",
    [
        "vllm/v1/lwd_comm/data_comm/ucx_channel_uct.py",
        "vllm/v1/lwd_comm/data_comm/ucx_channel_ucp.py",
    ],
)
def test_transport_close_keeps_link_until_io_thread_exits(
    relative_path: str,
) -> None:
    channel_class = _transport_class(relative_path, ("close",))
    io_thread = _StuckThread()
    transport = _transport(channel_class, io_thread)

    with pytest.raises(TimeoutError, match="threads still running"):
        transport.close(timeout=0)

    assert transport._link.close_count == 0
    io_thread.running = False
    transport.close(timeout=0)
    assert transport._link is None


@pytest.mark.parametrize(
    "relative_path",
    [
        "vllm/v1/lwd_comm/data_comm/ucx_channel_uct.py",
        "vllm/v1/lwd_comm/data_comm/ucx_channel_ucp.py",
    ],
)
def test_dedicated_server_closes_fd_before_joining_accept_thread(
    relative_path: str,
) -> None:
    events: list[str] = []
    channel_class = _transport_class(relative_path, ("close",))
    channel_class.close.__globals__["_sock"].c_close = lambda fd: events.append(
        "server-fd-closed"
    )
    io_thread = _StuckThread()
    io_thread.running = False
    transport = _transport(channel_class, io_thread)

    class AcceptThread(_StuckThread):
        def join(self, timeout: float) -> None:
            events.append("accept-thread-joined")
            self.running = False

    transport._acc_thread = AcceptThread()
    transport._srv_fd = 8
    transport.close(timeout=0)

    assert events == ["server-fd-closed", "accept-thread-joined"]


def test_host_shutdown_keeps_transport_while_sender_is_alive() -> None:
    import queue
    import threading

    channel_class = _transport_class(
        "vllm/distributed/lwd/host/ucx_io.py", ("shutdown",)
    )
    io = channel_class()
    io._stopped = False
    io._send_thread = _StuckThread()
    io._sq = queue.Queue()
    io._ch = _CloseRecorder()
    io._skip_lock = threading.Lock()
    io._budget_lock = threading.Lock()
    io._recv_cond = threading.Condition()
    io._skip_armed = set()
    io.tag = "up/send"

    with pytest.raises(TimeoutError, match="sender thread still running"):
        io.shutdown(timeout=0)

    assert io._ch.close_count == 0
    io._send_thread.running = False
    io.shutdown(timeout=0)
    assert io._ch.close_count == 1


def test_daemon_close_keeps_attached_resources_until_dispatcher_exits() -> None:
    import threading

    port_class = _transport_class("vllm/v1/lwd_comm/data_comm/ucx_port.py", ("close",))
    port = port_class()
    port._stopped = False
    port._closed = False
    port._disp = _StuckThread()
    port._cmd = lambda kind: None
    port._wake_daemon_w = -1
    port._wake_engine_r = -1
    port._ctl = _CloseRecorder()
    port._ctl.sendall = lambda data: None
    port._seg = _CloseRecorder()
    port._require_seg = lambda: port._seg
    port._key = 1
    port._staging_cond = threading.Condition()

    with pytest.raises(TimeoutError, match="dispatcher still running"):
        port.close(timeout=0)

    assert port._ctl.close_count == 0
    assert port._seg.close_count == 0
    port._disp.running = False
    port.close(timeout=0)
    assert port._ctl.close_count == 1
    assert port._seg.close_count == 1
    assert port._closed
