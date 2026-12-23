#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""[LWD] 单边单云 fan-out 容量压测：在 1E1C 上模拟 N 条 DP 连接。

背景：目标规格是 1 边接 8 云 × dp=4 = 32 条连接，但测试环境只有一边一云
（dp=1）。本工具用真实的生产类（LwdBaseUcxChannelIo / LwdUcxListener /
LwdHostTransferQueue / _link_token）在单边上建 N 条连接（每条 UP+DOWN 两
通道、各自的池/MR/线程），流量按 round-robin 轮询发送，验证：

  * 边侧 pinned 内存 ~ N x (up_buffer_size x up_buffer_count
                       + down_buffer_size x down_buffer_count)
  * 边侧线程数   ~ N x 5 (UP/DOWN io 线程 x2 + supervisor x2 + sender x1)
  * 上限：--ramp 递增 N 直到建链/D2H/注册失败

用法（两边同时在各自引擎 venv 里跑，N 用环境变量 LWD_FANOUT 或 --count）：
  # 云侧（--host 是本机对边可达的地址，即 data_port 绑定地址）：
  LWD_FANOUT=32 python fanout_harness.py --role cloud --host <云IP> --port 18200
  # 边侧：
  LWD_FANOUT=32 python fanout_harness.py --role edge --host <云IP> --port 18200 \
      [--ramp 8,16,32,64] [--duration 30]

测量读数（边侧）：
  /proc/self/status: VmRSS / VmLck / VmPin / Threads   （每阶段自动打印）
  [ucx-mr] 日志：每通道注册/等待水位                     （io.mr_stats 汇总打印）
  吞吐：frames/s 与 MiB/s                              （traffic 窗口统计）

注意：本工具覆盖数据面（池/MR/线程/D2H/RDMA/ACK 门控），不含引擎调度与
控制面（ZMQ DEALER 等控制面线程不在测量内——真实部署每连接另有 ~1-2 个）。
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from collections import deque

import torch

from vllm.distributed.lwd.host.lwd_host_channels import _link_token
from vllm.distributed.lwd.host.lwd_host_transfer_queue import LwdHostTransferQueue
from vllm.distributed.lwd.host.ucx_io import (
    LwdBaseUcxChannelIo,
    LwdBaseUcxChannelIoConfig,
)
from vllm.distributed.lwd.lwd_types import (
    LwdChannelType,
    LwdConnectionId,
    LwdTransferRequest,
)
from vllm.v1.lwd_comm.data_comm import ucx_channel as _ucx_backend


# --------------------------------------------------------------------- #
# measurements                                                          #
# --------------------------------------------------------------------- #
def read_status() -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmLck:", "VmPin:", "Threads:")):
                    k, v = line.split(":", 1)
                    out[k.rstrip(":")] = v.strip()
    except OSError:
        pass
    return out


def measure(tag: str) -> None:
    s = read_status()
    print(f"[fanout][{tag}] " + " ".join(f"{k}={v}" for k, v in s.items()), flush=True)


# --------------------------------------------------------------------- #
# connection set: one synthetic DP connection (UP+DOWN)                 #
# --------------------------------------------------------------------- #
class FanoutConn:
    def __init__(self, role: str, args: argparse.Namespace, idx: int, listener):
        dev = torch.device(args.device)
        self.idx = idx
        self.conn_id = LwdConnectionId(0, 0, idx)
        stream = torch.Stream(device=dev, priority=-1)

        def mk(channel: LwdChannelType, op: str) -> LwdBaseUcxChannelIo:
            cfg = LwdBaseUcxChannelIoConfig(
                op=op,
                device=str(dev),
                up_block_mb=args.up_mb,
                down_block_mb=args.down_mb,
                up_buffer_count=args.up_count,
                down_buffer_count=args.down_count,
                host=args.host,
                port=args.port,
                serve=(role == "cloud"),
                token=_link_token(0, 0, idx, channel),
                listener=listener if role == "cloud" else None,
                transport_backend=args.backend,
            )
            return LwdBaseUcxChannelIo(channel, stream, cfg)

        if role == "edge":
            self.up_io, self.down_io = mk(LwdChannelType.UP, "send"), mk(
                LwdChannelType.DOWN, "recv"
            )
        else:
            self.up_io, self.down_io = mk(LwdChannelType.UP, "recv"), mk(
                LwdChannelType.DOWN, "send"
            )
        # the real queue objects (seqno/future bookkeeping), wired straight
        # to the io (no engine registry involvement)
        self.up_q = LwdHostTransferQueue(self.conn_id, LwdChannelType.UP, self.up_io.op, device=str(dev))
        self.down_q = LwdHostTransferQueue(self.conn_id, LwdChannelType.DOWN, self.down_io.op, device=str(dev))
        self.up_q._ucx_io = self.up_io
        self.down_q._ucx_io = self.down_io

    def wait_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        for io in (self.up_io, self.down_io):
            ch = io._ch
            wait = getattr(ch, "wait_ready", None)
            if wait is not None:
                wait(timeout=max(0.1, deadline - time.monotonic()))
            else:
                while not getattr(ch, "ready", True):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"conn {self.idx} link not ready")
                    time.sleep(0.1)

    def shutdown(self) -> None:
        for q in (self.up_q, self.down_q):
            try:
                q.shutdown(timeout=2.0)
            except Exception as exc:  # noqa: BLE001
                print(f"[fanout] conn {self.idx} queue shutdown: {exc!r}", flush=True)


# --------------------------------------------------------------------- #
# cloud role: recv drivers (one thread per connection)                  #
# --------------------------------------------------------------------- #
def cloud_main(args: argparse.Namespace) -> None:
    dev = torch.device(args.device)
    n = args.count
    print(
        f"[fanout] cloud: serving {n} connections on {args.host}:{args.port} "
        f"(up_count={args.up_count} down_count={args.down_count}, "
        f"up={args.up_mb}MiB down={args.down_mb}MiB blocks)",
        flush=True,
    )
    listener = _ucx_backend.listener_class(args.backend)(args.host, args.port)
    conns = [FanoutConn("cloud", args, i, listener) for i in range(n)]
    measure(f"cloud-built-{n}")
    frame_elems = args.frame_mb * 2**20 // 2
    echo = torch.zeros(1024, dtype=torch.bfloat16, device=dev)
    stop = threading.Event()
    recv_n = [0] * n
    errors: list[str] = []

    def driver(conn: FanoutConn) -> None:
        k = 0
        try:
            while not stop.is_set():
                req = LwdTransferRequest(
                    channel=LwdChannelType.UP,
                    op="recv",
                    num_elements=frame_elems,
                    dp_idx=conn.idx,
                    edge_id=0,
                    cloud_id=0,
                    seqno=k,
                    recv_buffer=torch.empty(
                        frame_elems, dtype=torch.bfloat16, device=dev
                    ),
                )
                fut = conn.up_q.submit(req)
                fut.wait(timeout=args.wait_s)
                sreq = LwdTransferRequest(
                    channel=LwdChannelType.DOWN,
                    op="send",
                    num_elements=echo.numel(),
                    dp_idx=conn.idx,
                    seqno=k,
                    tensor=echo,
                )
                conn.down_q.submit(sreq)
                k += 1
                recv_n[conn.idx] = k
        except Exception as exc:  # noqa: BLE001
            errors.append(f"conn{conn.idx} k={k}: {exc!r}")
            stop.set()

    threads = [threading.Thread(target=driver, args=(c,), daemon=True) for c in conns]
    for t in threads:
        t.start()
    try:
        time.sleep(args.duration + args.wait_s)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        time.sleep(1.0)
    for conn, t in zip(conns, threads):
        print(
            f"[fanout] cloud conn{conn.idx}: UP recvs={recv_n[conn.idx]}",
            flush=True,
        )
    if errors:
        print(f"[fanout] cloud driver errors: {errors[:3]}", flush=True)
    measure("cloud-final")
    for c in conns:
        c.shutdown()


# --------------------------------------------------------------------- #
# edge role: incremental build + round-robin traffic (+ ramp)            #
# --------------------------------------------------------------------- #
def edge_traffic(conns: list[FanoutConn], args: argparse.Namespace) -> tuple[int, int]:
    dev = torch.device(args.device)
    frame_elems = args.frame_mb * 2**20 // 2
    echo_elems = 1024
    # per-connection pending window: bounds BOTH the UP sender's staging
    # and the DOWN echo recv buffers to args.window frames per connection
    pending: dict[int, deque] = {i: deque() for i in range(len(conns))}
    k_counters = [0] * len(conns)
    tensors = [
        torch.full((frame_elems,), 0.5, dtype=torch.bfloat16, device=dev)
        for _ in conns
    ]
    sent = done = 0
    byte_mib = 0
    t0 = time.monotonic()
    deadline = t0 + args.duration
    rr = 0
    errors: list[str] = []

    def harvest(pend: deque) -> None:
        nonlocal done
        while pend:
            sf, df = pend.popleft()
            try:
                sf.wait(timeout=args.wait_s)
                df.wait(timeout=args.wait_s)
                done += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{exc!r}")
                raise

    while time.monotonic() < deadline:
        conn = conns[rr % len(conns)]
        rr += 1
        k = k_counters[conn.idx]
        try:
            harvest_if_full = len(pending[conn.idx]) >= args.window
            if harvest_if_full:
                harvest(pending[conn.idx])
            # DOWN echo recv first (the cloud's echo must never arrive unposted)
            dreq = LwdTransferRequest(
                channel=LwdChannelType.DOWN,
                op="recv",
                num_elements=echo_elems,
                dp_idx=conn.idx,
                edge_id=0,
                cloud_id=0,
                seqno=k,
                recv_buffer=torch.empty(
                    echo_elems, dtype=torch.bfloat16, device=dev
                ),
            )
            dfut = conn.down_q.submit(dreq)
            sreq = LwdTransferRequest(
                channel=LwdChannelType.UP,
                op="send",
                num_elements=frame_elems,
                dp_idx=conn.idx,
                edge_id=0,
                cloud_id=0,
                seqno=k,
                tensor=tensors[conn.idx],
            )
            sfut = conn.up_q.submit(sreq)
            pending[conn.idx].append((sfut, dfut))
            k_counters[conn.idx] += 1
            sent += 1
            byte_mib += args.frame_mb
        except Exception as exc:  # noqa: BLE001
            errors.append(f"conn{conn.idx}: {exc!r}")
            deadline = 0.0
    # drain all
    try:
        for pend in pending.values():
            harvest(pend)
    except Exception:  # noqa: BLE001
        pass
    dt = time.monotonic() - t0
    if errors:
        print(f"[fanout] edge traffic errors: {errors[:3]}", flush=True)
    print(
        f"[fanout] edge traffic: conns={len(conns)} frames={sent} "
        f"({byte_mib} MiB in {dt:.1f}s = {byte_mib / max(dt, 0.001):.1f} MiB/s, "
        f"{sent / max(dt, 0.001):.2f} frames/s)",
        flush=True,
    )
    return sent, done


def edge_main(args: argparse.Namespace) -> None:
    dev = torch.device(args.device)
    torch.accelerator.set_device(dev.index if dev.index is not None else 0)
    steps = args.ramp or [args.count]
    conns: list[FanoutConn] = []
    measure("edge-base")
    built = 0
    for step in steps:
        if step > built:
            print(f"[fanout] edge: building connections {built}..{step - 1}", flush=True)
            try:
                for i in range(built, step):
                    conn = FanoutConn("edge", args, i, None)
                    conn.wait_ready(timeout=args.wait_s)
                    conns.append(conn)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[fanout] CEILING: build failed at N={len(conns) + 1}: {exc!r}",
                    flush=True,
                )
                break
            built = step
            measure(f"edge-built-{built}")
        try:
            edge_traffic(conns, args)
        except Exception as exc:  # noqa: BLE001
            print(f"[fanout] CEILING: traffic failed at N={built}: {exc!r}", flush=True)
            break
        measure(f"edge-after-traffic-{built}")
    # per-connection MR stats
    for c in conns:
        try:
            up = c.up_io.mr_stats()
            dn = c.down_io.mr_stats()
            print(
                f"[fanout] conn{c.idx} UP:   {up}", flush=True,
            )
            print(
                f"[fanout] conn{c.idx} DOWN: {dn}", flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[fanout] conn{c.idx} mr_stats: {exc!r}", flush=True)
    expected = built * (args.up_mb * args.up_count + args.down_mb * args.down_count)
    print(
        f"[fanout] edge summary: built={built} connections, "
        f"expected pinned={expected} MiB "
        f"(N x (up {args.up_mb}x{args.up_count} + down {args.down_mb}x"
        f"{args.down_count}))",
        flush=True,
    )
    for c in conns:
        c.shutdown()


# --------------------------------------------------------------------- #
# args                                                                  #
# --------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--role", choices=["edge", "cloud"], required=True)
    ap.add_argument("--host", required=True, help="cloud data_port bind/reach addr")
    ap.add_argument("--port", type=int, default=18200, help="cloud data_port")
    ap.add_argument(
        "--count",
        type=int,
        default=int(os.environ.get("LWD_FANOUT", "32")),
        help="connection count (env LWD_FANOUT, default 32)",
    )
    ap.add_argument("--ramp", default="", help="comma list, e.g. 8,16,32,64 (edge)")
    ap.add_argument("--duration", type=float, default=30.0, help="traffic seconds")
    ap.add_argument(
        "--up-count",
        type=int,
        default=None,
        help="UP blocks (default: edge 1 / cloud 4, mirrors production)",
    )
    ap.add_argument(
        "--down-count",
        type=int,
        default=None,
        help="DOWN blocks (default 1, mirrors production)",
    )
    ap.add_argument("--up-mb", type=int, default=128, help="UP block size MiB")
    ap.add_argument("--down-mb", type=int, default=32, help="DOWN block size MiB")
    ap.add_argument(
        "--frame-mb", type=int, default=32, help="UP traffic frame size MiB"
    )
    ap.add_argument(
        "--window",
        type=int,
        default=2,
        help="per-connection in-flight frames on the edge",
    )
    ap.add_argument("--wait-s", type=float, default=120.0, help="link/op wait")
    ap.add_argument("--device", default="npu", help="torch device (engine env)")
    ap.add_argument("--backend", default="uct", choices=["uct", "ucp"])
    args = ap.parse_args()
    if args.role == "edge" and args.ramp:
        args.ramp = sorted({int(x) for x in args.ramp.split(",") if x.strip()})
        args.count = args.ramp[-1]
    else:
        args.ramp = None
    if args.frame_mb >= args.up_mb:
        ap.error(f"--frame-mb {args.frame_mb} must be < --up-mb {args.up_mb}")
    if args.up_count is None:
        args.up_count = 4 if args.role == "cloud" else 1
    if args.down_count is None:
        args.down_count = 1
    return args


def main() -> None:
    args = parse_args()
    print(
        f"[fanout] role={args.role} N={args.count} "
        f"counts(up/down)=({args.up_count}/{args.down_count}) "
        f"blocks={args.up_mb}/{args.down_mb} MiB frame={args.frame_mb} MiB",
        flush=True,
    )
    if args.role == "cloud":
        cloud_main(args)
    else:
        edge_main(args)


if __name__ == "__main__":
    sys.exit(main())
