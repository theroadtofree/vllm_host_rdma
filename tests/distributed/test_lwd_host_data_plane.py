# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-neutral construction of the public LWD host data plane."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.config.lwd.topology import (
    LwdConnectionId,
    LwdDP,
    LwdDPConnection,
    LwdQosDataPlane,
)
from vllm.distributed.lwd.host import lwd_host_channels
from vllm.distributed.lwd.host.ucx_io import (
    LwdBaseUcxChannelIo,
    LwdBaseUcxChannelIoConfig,
)
from vllm.distributed.lwd.lwd_types import LwdChannelType


class _Transport:
    peer_session = None

    def close(self, timeout: float = 2.0) -> None:
        pass


pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize("device", ["cuda", "npu"])
def test_host_io_accepts_cuda_and_npu(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = object()
    monkeypatch.setattr(
        torch,
        "device",
        lambda value: SimpleNamespace(type=value, index=None),
    )
    monkeypatch.setattr(torch, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        "vllm.distributed.lwd.host.ucx_io.open_transport",
        lambda *args, **kwargs: _Transport(),
    )
    config = LwdBaseUcxChannelIoConfig(
        op="recv",
        device=device,
        up_block_mb=1,
        down_block_mb=1,
        token=1,
    )

    io = LwdBaseUcxChannelIo(LwdChannelType.UP, stream, config)

    assert io._device.type == device
    assert io._device_index == 0
    assert io._stream is stream
    assert io._copy_stream is stream
    io.shutdown()


def test_reset_peer_state_clears_dedup_without_stopping_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch, "device", lambda value: SimpleNamespace(type=value, index=None)
    )
    monkeypatch.setattr(torch, "Stream", lambda **kwargs: object())
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        "vllm.distributed.lwd.host.ucx_io.open_transport",
        lambda *args, **kwargs: _Transport(),
    )
    io = LwdBaseUcxChannelIo(
        LwdChannelType.UP,
        object(),
        LwdBaseUcxChannelIoConfig(
            op="recv", device="npu", up_block_mb=1, down_block_mb=1, token=1
        ),
    )
    io._skip_armed.add(0)

    io.reset_peer_state()

    assert io._skip_armed == set()
    assert not io._stopped
    io.shutdown()


@pytest.mark.parametrize("sidecar", [False, True])
def test_cloud_restart_resets_sidecar_fifos_only(
    monkeypatch: pytest.MonkeyPatch, sidecar: bool
) -> None:
    """Embedded keeps its fingerprint callback; sidecar uses the boot-id fence."""

    class _Io:
        def __init__(self) -> None:
            self.reasons: list[str] = []

        def force_teardown(self, reason: str) -> None:
            self.reasons.append(reason)

    up = _Io()
    down = _Io()
    connection = LwdConnectionId(0, 1, 0)
    monkeypatch.setattr(
        lwd_host_channels,
        "_UCX_IOS",
        {
            (0, 1, 0, LwdChannelType.UP, "send"): up,
            (0, 1, 0, LwdChannelType.DOWN, "recv"): down,
        },
    )
    monkeypatch.setattr(
        lwd_host_channels, "_CACHED_PLAN", SimpleNamespace(sidecar=sidecar)
    )
    resets: list[LwdConnectionId] = []
    monkeypatch.setattr(lwd_host_channels, "lwd_reset_peer_connection", resets.append)

    lwd_host_channels._teardown_cloud_dp(1, 0, "boot id changed")

    assert resets == ([connection] if sidecar else [])
    assert up.reasons == ["boot id changed"]
    assert down.reasons == ["boot id changed"]


def test_sidecar_reset_uses_the_worker_data_plane_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The backend-specific Worker owns the queues used by real submissions."""

    class _Io:
        def __init__(self) -> None:
            self.reset_count = 0

        def reset_peer_state(self) -> None:
            self.reset_count += 1

    connection = LwdConnectionId(0, 1, 0)
    up = _Io()
    down = _Io()
    monkeypatch.setattr(
        lwd_host_channels,
        "_UCX_IOS",
        {
            (0, 1, 0, LwdChannelType.UP, "recv"): up,
            (0, 1, 0, LwdChannelType.DOWN, "send"): down,
        },
    )
    resets: list[tuple[LwdConnectionId, LwdChannelType, str, bool]] = []
    monkeypatch.setattr(
        lwd_host_channels,
        "_peer_restart_handler",
        lambda conn, channel, op, drop_early_recv: resets.append(
            (conn, channel, op, drop_early_recv)
        ),
    )
    monkeypatch.setattr(
        "vllm.distributed.lwd.lwd_data_plane.lwd_get_data_plane",
        lambda: pytest.fail("sidecar reset must not use the common base singleton"),
    )

    lwd_host_channels.lwd_reset_peer_connection(connection)

    assert up.reset_count == 1
    assert down.reset_count == 1
    assert resets == [
        (connection, LwdChannelType.UP, "recv", False),
        (connection, LwdChannelType.DOWN, "send", False),
    ]


def test_sidecar_runtime_cloud_build_needs_no_engine_listener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sidecar serve pair uses daemon listener ownership and stays idempotent."""
    connection = LwdDPConnection(
        LwdConnectionId(1, 0, 0),
        LwdDP(dp_idx=0, addr="10.0.0.2"),
        LwdDP(dp_idx=0, addr="10.1.0.1", data_port=5560),
    )
    plan = lwd_host_channels.LwdHostLinkPlan(
        role="cloud",
        device="npu",
        up_block_mb=1,
        down_block_mb=1,
        # this role's counts as _resolve_buffer_counts resolves them:
        # cloud up 4, down 1 -> one pair = 4*1 + 1*1 = 5 MiB
        up_buffer_count=4,
        down_buffer_count=1,
        qos=LwdQosDataPlane(),
        sidecar=True,
    )
    monkeypatch.setattr(lwd_host_channels, "_CACHED_PLAN", plan)
    monkeypatch.setattr(lwd_host_channels, "_UCX_CHANNELS_INITIALIZED", True)
    monkeypatch.setattr(lwd_host_channels, "_UCX_IOS", {})
    monkeypatch.setattr(lwd_host_channels, "_UCX_LISTENERS", {})
    monkeypatch.setattr(lwd_host_channels, "_ALLOCATED_MB", 0)
    monkeypatch.setattr(
        lwd_host_channels,
        "get_current_vllm_config",
        lambda: pytest.fail("runtime-add must not require the current vLLM config"),
    )
    monkeypatch.setattr(torch, "Stream", lambda device, priority: device)

    class _Io:
        def __init__(self, channel, stream, config) -> None:  # noqa: ANN001
            self.channel = channel
            self.stream = stream
            self.config = config
            created.append(self)

        def on_peer_restart(self, callback) -> None:  # noqa: ANN001
            pass

    created: list[_Io] = []
    monkeypatch.setattr(lwd_host_channels, "LwdBaseUcxChannelIo", _Io)

    assert lwd_host_channels.lwd_add_runtime_connection(connection) is True
    assert len(created) == 2
    assert [io.stream for io in created] == ["npu", "npu"]
    assert [io.config.device for io in created] == ["npu", "npu"]
    assert all(io.config.listener is None for io in created)
    assert lwd_host_channels._ALLOCATED_MB == 5
    assert lwd_host_channels.lwd_add_runtime_connection(connection) is True
    assert len(created) == 2


def test_runtime_cloud_build_reuses_the_shared_listener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An embedded cloud scale-out pair lands on the init-bound listener.

    The registry is backend-keyed ((backend, cloud_id, dp_idx)); a lookup
    with the pre-uct/ucp (cloud_id, dp_idx) 2-tuple never matches and
    refuses every runtime link with "no shared listener" (the edge then
    retries its handshake into the listener's "unknown token")."""
    connection = LwdDPConnection(
        LwdConnectionId(1, 0, 0),
        LwdDP(dp_idx=0, addr="10.0.0.2"),
        LwdDP(dp_idx=0, addr="10.1.0.1", data_port=5560),
    )
    plan = lwd_host_channels.LwdHostLinkPlan(
        role="cloud",
        device="npu",
        up_block_mb=1,
        down_block_mb=1,
        up_buffer_count=4,
        down_buffer_count=1,
        qos=LwdQosDataPlane(),
        sidecar=False,
        backend="uct",
    )
    listener = SimpleNamespace(port=5560)
    monkeypatch.setattr(lwd_host_channels, "_CACHED_PLAN", plan)
    monkeypatch.setattr(lwd_host_channels, "_UCX_CHANNELS_INITIALIZED", True)
    monkeypatch.setattr(lwd_host_channels, "_UCX_IOS", {})
    monkeypatch.setattr(lwd_host_channels, "_UCX_LISTENERS", {("uct", 0, 0): listener})
    monkeypatch.setattr(lwd_host_channels, "_ALLOCATED_MB", 0)
    monkeypatch.setattr(
        lwd_host_channels,
        "get_current_vllm_config",
        lambda: pytest.fail("runtime-add must not require the current vLLM config"),
    )
    monkeypatch.setattr(torch, "Stream", lambda device, priority: device)

    class _Io:
        def __init__(self, channel, stream, config) -> None:  # noqa: ANN001
            self.channel = channel
            self.stream = stream
            self.config = config
            created.append(self)

        def on_peer_restart(self, callback) -> None:  # noqa: ANN001
            pass

    created: list[_Io] = []
    monkeypatch.setattr(lwd_host_channels, "LwdBaseUcxChannelIo", _Io)

    assert lwd_host_channels.lwd_add_runtime_connection(connection) is True
    assert len(created) == 2
    assert all(io.config.listener is listener for io in created)
    assert [io.config.op for io in created] == ["recv", "send"]
    assert [io.config.serve for io in created] == [True, True]
    assert lwd_host_channels._ALLOCATED_MB == 5
    assert lwd_host_channels.lwd_add_runtime_connection(connection) is True
    assert len(created) == 2
