# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""LwdHostTransferQueue: the host (UCX) implementation of one (dp, channel, op)
FIFO.

Subclasses the shared ``LwdBaseTransferQueue`` and supplies UCX execution.
layer: seqno reorder buffering, skip/abort bookkeeping, snapshot and
reap semantics are inherited unchanged (they are transport-agnostic).
The HCCL-specific device-stream FIFO bridging is replaced by the UCX
link's own ordering (seqno IS the wire tag), so no predecessor event
chaining is needed.

Send path: the base snapshot clone is D2H-copied into a library-pool
staging block by the IO's sender thread (synchronous copy, host-readable
on return) and posted with tag=seqno; the future is bound to a host
completion event set from the lib IO thread.

Recv path: the buffer allocation/validation contract matches the HCCL
queue exactly (exact-size device buffer or the caller's recv_buffer,
aux only on UP); the posted recv's IO-thread callback submits H2D +
descramble onto the channel stream, records the device event and binds the
future — so ``done()``/``wait()`` semantics are identical to HCCL.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any

import torch

from vllm.distributed.lwd.lwd_transfer_future import LwdTransferFuture
from vllm.distributed.lwd.lwd_transfer_queue import (
    LwdBaseTransferQueue,
    lwd_scramble_seed_for,
)
from vllm.lwd_logger import lwd_logger

from ..lwd_data_plane import lwd_set_data_plane_queue_factory
from ..lwd_types import ConnectionId, LwdChannelType, LwdTransferRequest
from .lwd_host_channels import lwd_get_host_io, lwd_init_host_channels
from .ucx_io import LwdBaseUcxChannelIo


class LwdHostTransferQueue(LwdBaseTransferQueue):
    """One FIFO of pending requests for one DP connection, channel and op,
    backed by a UCX host-RoCE link."""

    _lazy_seqno_baseline = True

    def __init__(
        self,
        connection: ConnectionId,
        channel_type: LwdChannelType,
        op: str,
        *,
        device: str,
    ) -> None:
        super().__init__(connection, channel_type, op)
        self.device = device
        self._ucx_io: LwdBaseUcxChannelIo | None = None
        self._wait_up_wire = False
        self._lifecycle_lock = threading.Lock()
        self._shutdown = False
        # True once _io() detached a stopped IO: rebinding after that is a
        # rebuild follow, not the initial bind, and is logged at error for
        # recovery forensics.
        self._io_rebound_once = False

    def submit(self, request: LwdTransferRequest) -> LwdTransferFuture:
        with self._lifecycle_lock:
            if self._shutdown:
                raise RuntimeError(
                    f"host channel {self.channel_type.value} {self.op} is shut down"
                )
            if request.op != "send":
                return super().submit(request)
            io = self._io()
            if io is None:
                return super().submit(request)
            assert request.tensor is not None, "send requires tensor"
            epoch, size = io.reserve_snapshot(request.tensor, request.aux_tensor)
            request = replace(
                request,
                snapshot_epoch=epoch,
                snapshot_bytes=size,
                snapshot_reserved=True,
            )
            return super().submit(request)

    def _release_snapshot(self, request: LwdTransferRequest) -> None:
        if not request.snapshot_reserved:
            return
        request.snapshot_reserved = False
        io = self._ucx_io
        if io is not None:
            io.release_snapshot(request.snapshot_bytes)

    def skip_seqno(self, seqno: int, *, count_abort: bool = True) -> None:
        # Inherited bookkeeping first (held-future failing, hole advance),
        # then arm the wire-level discard recv so the frame (which the
        # peer may already have sent) is dropped instead of occupying a
        # receive block forever.
        super().skip_seqno(seqno, count_abort=count_abort)
        io = self._io()
        if io is not None:
            if self.op == "recv":
                io.add_skipped(seqno)
            else:
                io.discard_send(seqno)
        lwd_logger.info(
            "[LWD] UCX skip submitted: %s %s connection=%s seqno=%d io_ready=%s",
            self.channel_type.value,
            self.op,
            self.connection,
            seqno,
            io is not None,
        )

    def reset_peer_baseline(self) -> None:
        super().reset_peer_baseline()
        if self._ucx_io is not None:
            self._ucx_io.advance_snapshot_epoch()

    def abort(self, error: BaseException) -> None:
        super().abort(error)
        if self._ucx_io is not None:
            self._ucx_io.reset_epoch("connection abort")

    def shutdown(self, timeout: float | None = None) -> list[LwdTransferFuture]:
        with self._lifecycle_lock:
            if self._shutdown:
                return []
            finalized = super().shutdown(timeout=timeout)
            io = self._ucx_io
            if io is not None:
                io.shutdown(timeout=2.0 if timeout is None else float(timeout))
                self._ucx_io = None
            self._shutdown = True
            return finalized

    # ------------------------------------------------------------------ #
    # Execution                                                          #
    # ------------------------------------------------------------------ #

    def _io(self) -> LwdBaseUcxChannelIo | None:
        io = self._ucx_io
        # A released runtime connection shuts its IOs down, but this queue
        # outlives them in the plane registry: the cached IO's threads are
        # gone and its submits would silently vanish. When the connection
        # is rebuilt, the fresh IO lands in _UCX_IOS under the same key --
        # re-resolve so the queue follows the rebuild instead of feeding a
        # dead sender.
        if io is not None and io.stopped:
            self._ucx_io = None
            io = None
            # error level: this queue's IO was shut down (connection
            # removal). Everything until the rebind below fails loudly --
            # the pair of lines brackets whether the queue followed the
            # rebuild.
            self._io_rebound_once = True
            lwd_logger.error(
                "[LWD] transfer queue detached stopped IO conn=%s "
                "channel=%s op=%s; re-resolving on the next submit",
                self.connection,
                self.channel_type.value,
                self.op,
            )
        if io is None:
            try:
                # Resolve the link by the full connection identity: one process
                # holds several (edge, cloud) pairs on multi-edge/multi-cloud
                # topologies, and the bare dp_idx lookup is ambiguous there.
                io = lwd_get_host_io(
                    self.channel_type,
                    self.connection.dp_idx,
                    self.op,
                    edge_id=self.connection.edge_id,
                    cloud_id=self.connection.cloud_id,
                )
            except RuntimeError:
                # Not an endpoint rank of this connection (or channels not
                # initialized): leave it unset; _execute would fail loudly.
                return None
            if self._io_rebound_once:
                lwd_logger.error(
                    "[LWD] transfer queue bound rebuilt IO conn=%s "
                    "channel=%s op=%s tag=%s",
                    self.connection,
                    self.channel_type.value,
                    self.op,
                    getattr(io, "tag", "?"),
                )
            self._ucx_io = io
        return io

    def _execute(
        self,
        req: LwdTransferRequest,
        predecessor: LwdTransferFuture | None,
        into: LwdTransferFuture | None = None,
    ) -> LwdTransferFuture:
        """Issue the channel op on the UCX link (ordering is by wire tag,
        so ``predecessor`` carries no device-ordering duty here)."""
        io = self._io()
        if io is None:
            future = into or LwdTransferFuture(req, [], None)
            future._finalize(
                error=RuntimeError(
                    f"no host {self.op} IO for channel "
                    f"{self.channel_type.value} connection={self.connection}"
                )
            )
            return future
        if req.op == "send":
            return self._execute_send(req, io, into)
        return self._execute_recv(req, io, into)

    def _execute_send(
        self,
        req: LwdTransferRequest,
        io: Any,
        into: LwdTransferFuture | None,
    ) -> LwdTransferFuture:
        assert req.tensor is not None, "send requires tensor"
        if self.channel_type is not LwdChannelType.UP and req.aux_tensor is not None:
            raise RuntimeError("aux payload is only supported on the UP channel")
        # keepalive: the sender thread's task tuple holds the snapshot
        # tensors until its synchronous D2H completes; the future itself
        # needs no device-side keepalive (the staging block is owned by
        # the transport until the send completes).
        future = into or LwdTransferFuture(replace(req, tensor=None), [], None)
        io.submit_send(req.seqno, req.tensor, req.aux_tensor, req, future)
        req.snapshot_reserved = False
        return future

    def _execute_recv(
        self,
        req: LwdTransferRequest,
        io: Any,
        into: LwdTransferFuture | None,
    ) -> LwdTransferFuture:
        # Exact-size buffer, same contract as the HCCL queue (the sender's
        # frame length must match; the IO callback validates on arrival).
        buffer = req.recv_buffer
        if buffer is None:
            buffer = torch.empty(
                req.num_elements, dtype=torch.bfloat16, device=self.device
            )
        else:
            buffer_elements = (
                buffer.numel()
            )  # symbolic-meta-ok: buffer size check, not a meta shape
            if buffer_elements != req.num_elements:
                raise RuntimeError(
                    f"recv_buffer numel {buffer_elements} != requested "
                    f"num_elements {req.num_elements} on channel "
                    f"{self.channel_type.value} seqno={req.seqno}"
                )
        self._validate_stage_segments(req)
        aux_buffer = None
        if req.aux_num_elements > 0:
            if self.channel_type is not LwdChannelType.UP:
                raise RuntimeError("aux payload is only supported on the UP channel")
            aux_buffer = torch.empty(
                req.aux_num_elements,
                dtype=req.aux_dtype or torch.int64,
                device=self.device,
            )
        # Descramble runs on the channel stream after H2D and before the
        # completion event is recorded — the same point the HCCL queue
        # applies it.
        seed = lwd_scramble_seed_for(req)
        post_h2d = None
        if seed is not None:
            from vllm.distributed.lwd.lwd_payload_scrambler import (
                lwd_get_payload_scrambler,
            )

            seed_value = seed

            def post_h2d(tensor: Any, _req: Any, _seed: int = seed_value) -> None:
                lwd_get_payload_scrambler().descramble(tensor, seed=_seed)

        future = into or LwdTransferFuture(req, [], None)
        wire_event = threading.Event() if self._wait_up_wire else None
        if wire_event is not None:
            future.set_wire_event(wire_event)
        io.submit_recv(
            req.seqno,
            req,
            buffer,
            aux_buffer,
            future,
            post_h2d=post_h2d,
            wire_event=wire_event,
        )
        future._mark_posted()
        return future


def lwd_init_host_data_plane(device: str) -> None:
    """Register one host-only backend and initialize its UCX links."""

    def make_queue(
        connection: ConnectionId,
        channel: LwdChannelType,
        op: str,
    ) -> LwdHostTransferQueue:
        return LwdHostTransferQueue(connection, channel, op, device=device)

    lwd_set_data_plane_queue_factory(make_queue)
    lwd_init_host_channels()
