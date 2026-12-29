# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared-listener route teardown for dynamically built UCX channels."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from vllm.v1.lwd_comm.data_comm import ucx_channel_uct
from vllm.v1.lwd_comm.data_comm.ucx_channel_uct import (
    LwdUcxChannel,
    LwdUcxConfig,
    LwdUcxListener,
)


def _listener() -> LwdUcxListener:
    listener = object.__new__(LwdUcxListener)
    listener._host = "127.0.0.1"
    listener.port = 0
    listener._fd = None
    listener._stopped = True
    listener._thread = None
    listener._routes = {}
    listener._lock = threading.Lock()
    listener._traffic_class = None
    return listener


def test_unregister_is_idempotent_and_preserves_other_routes() -> None:
    listener = _listener()
    first = object.__new__(LwdUcxChannel)
    first._cfg_traffic_class = None
    second = object.__new__(LwdUcxChannel)
    second._cfg_traffic_class = None
    listener.register(1, first)
    listener.register(2, second)

    listener.unregister(1, second)
    assert listener._routes == {1: first, 2: second}
    listener.unregister(1, first)
    listener.unregister(1, first)
    assert listener._routes == {2: second}


class _PendingLink:
    def __init__(self) -> None:
        self.adopted = threading.Event()
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("wait_kind", ["backoff", "adopt", "accept"])
def test_close_interrupts_background_wait(
    monkeypatch: pytest.MonkeyPatch, wait_kind: str
) -> None:
    channel = LwdUcxChannel(
        LwdUcxConfig(block_mb=1, n_blocks=1), name=f"close-{wait_kind}"
    )
    channel._stop_ev = threading.Event()
    attempted = threading.Event()
    link = _PendingLink()
    if wait_kind == "accept":
        channel._srv_fd = 7

        def refuse_accept(fd: int) -> Any:
            attempted.set()
            raise OSError("injected accept failure")

        monkeypatch.setattr(ucx_channel_uct._sock, "c_accept", refuse_accept)
        monkeypatch.setattr(ucx_channel_uct._sock, "c_close", lambda fd: None)
        target = channel._accept_loop
        args = (16666,)
        thread_attr = "_acc_thread"
    else:

        def build_link(host: str, port: int) -> _PendingLink:
            attempted.set()
            if wait_kind == "adopt":
                return link
            raise OSError("injected connect failure")

        monkeypatch.setattr(channel, "_build_link", build_link)
        target = channel._supervise
        args = ("127.0.0.1", 16666, True)
        thread_attr = "_sup_thread"
    thread = threading.Thread(target=target, args=args, daemon=True)
    setattr(channel, thread_attr, thread)
    thread.start()
    assert attempted.wait(timeout=1.0)

    try:
        close_timeout = 0.3 if wait_kind == "adopt" else 0.05
        channel.close(timeout=close_timeout)

        assert not thread.is_alive()
        if wait_kind == "adopt":
            assert link.closed
    finally:
        channel._stopped = True
        channel._stop_ev.set()
        link.adopted.set()
        thread.join(timeout=1.0)
        channel.close(timeout=1.0)


def test_serve_via_duplicate_closes_new_channel_and_allows_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listener = _listener()
    cfg = LwdUcxConfig(block_mb=1, n_blocks=2, token=7)
    original = LwdUcxChannel.serve_via(listener, cfg=cfg)
    closed: list[LwdUcxChannel] = []
    close = LwdUcxChannel.close

    def record_close(channel: LwdUcxChannel, timeout: float = 2.0) -> None:
        closed.append(channel)
        close(channel, timeout=timeout)

    monkeypatch.setattr(LwdUcxChannel, "close", record_close)
    try:
        with pytest.raises(ValueError, match="duplicate UHC1 token"):
            LwdUcxChannel.serve_via(listener, cfg=cfg)

        assert len(closed) == 1
        assert closed[0] is not original
        assert closed[0]._stopped
        assert not closed[0]._thread.is_alive()
        assert listener._routes[7] is original

        original.close()
        assert 7 not in listener._routes
        replacement = LwdUcxChannel.serve_via(listener, cfg=cfg)
        assert listener._routes[7] is replacement
        replacement.close()
        assert not listener._routes
    finally:
        original.close()
