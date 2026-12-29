# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UCT link layer for the UHC3 host data plane.

One link = one async context + one UCT worker + one rc_verbs iface + one
connected ep + the block-pool MRs registered on the iface's MD. The
connection model is the "app owns the exchange channel" pattern
(uct_hello_world.c / hcomm):

  * create async ctx + worker + iface on the resolved (dev, tl) resource;
  * create an unconnected ep, get its device/iface/ep addresses;
  * the channel exchanges {device_addr, iface_addr, ep_addr} + caps (the
    packed block-pool rkeys) over the persistent data_port TCP;
  * ``uct_ep_connect_to_ep`` connects the RC QP directly -- no UCP
    wireup, no internal listener, no extra TCP connection anywhere.

Data path (all on this ONE ep -- rc_verbs is full-duplex):
  * small frames (eager + doorbells + acks): ``uct_ep_am_bcopy`` -- the
    AM id routes, the 8-byte tag header travels as the AM header;
  * large frames: ``uct_ep_put_zcopy`` into the peer's pre-published
    slots (addr + unpacked rkey from the handshake caps), followed by a
    doorbell AM.

The receiving side registers one AM handler on the iface; every arriving
message fires it inside ``uct_iface_progress``, which the channel's IO
thread drives exactly where UHC1 drove ``ucp_worker_progress``.
"""

from __future__ import annotations

import contextlib
import ctypes
import struct
import threading
from dataclasses import dataclass
from typing import Any

from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_comm.data_comm import uct as _u
from vllm.v1.lwd_comm.data_comm.uct import (
    UCS_ERR_CANCELED,
    UCS_THREAD_MODE_SERIALIZED,
    UCT_AM_ID_MAX,
    UCT_EP_PARAM_FIELD_IFACE,
    UCT_EP_PARAM_FIELD_PATH_INDEX,
    UCT_IFACE_FLAG_AM_BCOPY,
    UCT_IFACE_FLAG_CONNECT_TO_EP,
    UCT_IFACE_FLAG_ERRHANDLE_PEER_FAILURE,
    UCT_IFACE_FLAG_PUT_ZCOPY,
    UCT_IFACE_OPEN_MODE_DEVICE,
    UCT_IFACE_PARAM_FIELD_DEVICE,
    UCT_IFACE_PARAM_FIELD_ERR_HANDLER,
    UCT_IFACE_PARAM_FIELD_ERR_HANDLER_ARG,
    UCT_IFACE_PARAM_FIELD_OPEN_MODE,
    UCT_PROGRESS_RECV,
    UCT_PROGRESS_SEND,
)

# AM id for all UHC3 messages: the highest valid id (UCT_AM_ID_MAX-1=31,
# a 5-bit field). Safe because this link's iface has no other AM user --
# no UCP worker, no shared handle; both peers run this same code.
_AM_ID = UCT_AM_ID_MAX - 1

# AM header: the 8-byte tag (low 61 bits application, top 3 bits reserved
# for doorbell/ack markers -- same bit layout UHC1 used)
_AM_HDR_FMT = "!Q"
_AM_HDR_SIZE = struct.calcsize(_AM_HDR_FMT)

# Exchangeable-addresses blob: device + iface + one ep address PER PATH.
# Multi-path: each ep is created with a distinct path_index, which
# rc_verbs bakes into the RoCEv2 GRH flow label (ib_iface.c:1051-1056) --
# a different LAG/ECMP hash per ep, UCP's UCX_IB_NUM_PATHS scheme. The
# blob travels as the first part of the UHC3 caps.
_ADDR_FMT = "!IIII"  # dev_len, iface_len, n_eps, ep_len
_ADDR_HDR = struct.calcsize(_ADDR_FMT)


def _pack_addrs(dev: bytes, iface: bytes, eps: list[bytes]) -> bytes:
    """Length-prefixed addresses blob: (dev, iface, ep x n_paths)."""
    return (
        struct.pack(_ADDR_FMT, len(dev), len(iface), len(eps), len(eps[0]))
        + dev
        + iface
        + b"".join(eps)
    )


def _unpack_addrs(blob: bytes) -> tuple[bytes, bytes, list[bytes]]:
    """Split an addresses blob into (dev, iface, [ep per path])."""
    dlen, ilen, n_eps, elen = struct.unpack_from(_ADDR_FMT, blob, 0)
    off = _ADDR_HDR
    dev = blob[off : off + dlen]
    off += dlen
    iface = blob[off : off + ilen]
    off += ilen
    eps = [blob[off + i * elen : off + (i + 1) * elen] for i in range(n_eps)]
    return dev, iface, eps


def addrs_blob_len(blob: bytes) -> int:
    """Total byte length of the leading addresses blob (the caps table
    follows it): 16 + dev + iface + n_eps * ep."""
    dlen, ilen, n_eps, elen = struct.unpack_from(_ADDR_FMT, blob, 0)
    return _ADDR_HDR + dlen + ilen + n_eps * elen


# caps trailer: this side's ACTUAL wire packet size (the QP path MTU from
# attr.cap.put_align_mtu). The MTU fuse: Ethernet has no fragmentation, so
# a two-end path-MTU mismatch means the larger side's RDMA frames are
# silently dropped by the smaller side's NIC -- handshake, doorbells and
# small AMs all pass, only big striped puts blackhole, in one direction.
# Exchanging this at handshake time turns that into a startup warning.
_CAPS_MTU_FMT = "!I"
_CAPS_MTU_SIZE = struct.calcsize(_CAPS_MTU_FMT)


def pack_caps_mtu(mtu: int) -> bytes:
    """Our caps trailer: the wire packet size the peer compares against."""
    return struct.pack(_CAPS_MTU_FMT, mtu)


def parse_caps_mtu(caps: bytes, off: int) -> int | None:
    """Peer's wire packet size from the caps trailer at ``off`` (exactly
    4 bytes from the end), or None when the trailer is absent (short
    body / offset not at the trailer / trailing garbage)."""
    if off + _CAPS_MTU_SIZE != len(caps):
        return None
    return struct.unpack_from(_CAPS_MTU_FMT, caps, off)[0]


def stripe_plan(size: int, n_eps: int, align: int = 4096) -> list[tuple[int, int]]:
    """(offset, length) slice plan for a striped put: min(n_eps,
    size/MIN_RMA_CHUNK) slices, each slice length rounded down to a
    multiple of ``align`` -- the sender's ACTUAL wire packet size (the
    QP path MTU reported by attr.cap.put_align_mtu, which can sit below
    the configured port MTU: ib_iface.c:1626 forces CX4LX/CX5/CX6 ports
    to 2048), so every QP carries whole MTU packets; 4096 is also a
    multiple of opt_zcopy_align (512, the NIC's PCIe DMA alignment), so
    slice START addresses stay aligned given an aligned base. The last
    slice takes the remainder. sum(lengths) == size, offsets ascending.
    ``align <= 1`` disables rounding."""
    if align <= 1:
        align = 1
    n_active = max(1, min(n_eps, size // _u.MIN_RMA_CHUNK))
    if n_active > 1:
        chunk = (size // n_active) // align * align
        if chunk == 0:
            n_active = 1
    if n_active == 1:
        return [(0, size)]
    plan = [(chunk * j, chunk) for j in range(n_active - 1)]
    plan.append((chunk * (n_active - 1), size - chunk * (n_active - 1)))
    return plan


# generous bound for a packed rkey (rc_verbs rkeys are small); the exact
# size comes from md_attr.rkey_packed_size at link construction
_RKEY_MAX = 64


@dataclass(frozen=True)
class UctQos:
    """Traffic class / SL injected into the iface config before open --
    the same keys UCP's ucp_apply_uct_config_list writes; rc_verbs reads
    them at QP creation and they reach the wire via the GRH."""

    traffic_class: int | None = None
    sl: int | None = None


# --------------------------------------------------------------------- #
# Device-address source extraction for callers without a UCT iface     #
# --------------------------------------------------------------------- #
_DEV_ADDR_IP_LOCK = threading.Lock()
_DEV_ADDR_IP_CACHE: dict[tuple[str, str], str | None] = {}


def dev_addr_ipv4(dev_name: str, tl_name: str = "rc_verbs") -> str | None:
    """Source IPv4 of a device, read from a throwaway UCT iface's device
    address -- the public-API path to the GID UCX itself selected (the
    bytes uct_iface_get_device_address returns are parsed by
    uct._dev_addr_ipv4 as [flags][selected GID]).

    Meant for the UCP backend, which owns no UCT iface handles: GID
    selection is deterministic (same device + env + the same
    uct_ib_device_select_gid rules), so the throwaway iface's selected
    GID equals the ones inside libucp's ifaces. The iface (eps/QPs
    included) lives only for this address read and is never connected;
    the shared discovery md is NOT closed here (UctLink.close knows it).
    The result is cached per (dev, tl) -- devices are static, and UCP
    link rebuilds must not reopen an iface on every reconnect. None on
    anything un-derivable (no libuct, no RoCE/v4 GID): the caller falls
    back to the sysfs derivation.
    """
    with _DEV_ADDR_IP_LOCK:
        key = (dev_name, tl_name)
        if key in _DEV_ADDR_IP_CACHE:
            return _DEV_ADDR_IP_CACHE[key]
        ip: str | None = None
        try:
            link = UctLink(dev_name, tl_name)
            try:
                ip = _u._dev_addr_ipv4(bytes(link._dev_addr))
            finally:
                link.close()
        except Exception:
            ip = None
        _DEV_ADDR_IP_CACHE[key] = ip
        return ip


class UctLink:
    """One UHC3 link's UCT resources.

    Lifecycle: resolve(dev,tl) -> open (async+worker+iface+ep, addresses)
    -> exchange addresses+caps over the channel's TCP -> connect() ->
    send/recv until close. A single IO thread owns every post and every
    progress call (UHC1's strict hand-off rule unchanged).
    """

    def __init__(
        self,
        dev_name: str,
        tl_name: str,
        *,
        err_cb=None,
        am_cb=None,
        am_arg=None,
        qos=None,
        n_paths: int = 0,
        n_lanes: int = 0,
    ) -> None:
        u = _u._require_uct()
        self._u = u
        # every teardown-touched attribute is initialized BEFORE the
        # first call that can fail: a failure anywhere below runs close(),
        # which must not AttributeError on half-built state
        self._component: Any = None
        self._md: Any = None
        self._async: Any = None
        self._worker: Any = None
        self._iface: Any = None
        self._ep: Any = None  # AM/control ep == _eps[0]
        self._eps: list[Any] = []  # eps: min(lane cap, dev_num_paths)
        self._ep_addrs: list[Any] = []
        self.n_paths = 1  # network path diversity (dev_num_paths)
        self.n_lanes = 1  # UCP lane count = min(cap, paths)
        self.n_eps = 1  # created ep count == n_lanes (lane i rides path i)
        self.n_eps_eff = 1  # after connect: min(local, peer)
        self._attr: Any = None
        self._dev_addr: Any = None
        self._iface_addr: Any = None
        self._ep_addr: Any = None
        self._err_cb_closure: Any = None
        self._am_cb_closure: Any = None
        self._md_shared = False
        self._rkey_packed_size = 0
        self.device_addr_len = 0
        self.iface_addr_len = 0
        self.ep_addr_len = 0
        self.am_max_bcopy = 0
        self.put_max_zcopy = 0
        self.block_memh: dict[int, ctypes.c_void_p] = {}
        self.block_rkey: dict[int, bytes] = {}
        self.block_addr: dict[int, int] = {}
        # unpacked peer rkey bundles (rkey value + the handle that keeps
        # it valid); released in close()
        self._peer_bundles: list[Any] = []
        # pre-published receive targets: (addr, length) -> (memh, rkey blob)
        # -- the UCP-rcache model, MR held for the buffer's life so
        # repeat publishes of the same consumer buffer cost nothing
        self._target_regs: dict[tuple[int, int], tuple[Any, bytes]] = {}
        # in-flight zcopy completion holders (freed by their callbacks)
        self._pending_comps: list[_CompHolder] = []
        self._closable = False

        res = _u.uct_find_resource(dev_name, tl_name)
        self._component = res["component"]
        self._md = res["md"]
        # the md comes from the process-wide discovery cache: one md per
        # component shared by every link (the UCP model). UctLink.close
        # must NOT close it -- only the process teardown abandons it.
        self._md_shared = bool(res.get("md_shared", False))
        self.dev_name = res["dev_name"]
        self.tl_name = res["tl_name"]
        self._rkey_packed_size = int(res["rkey_packed_size"] or 0)
        if not 0 < self._rkey_packed_size <= _RKEY_MAX:
            # md attr unavailable: probe once via a fresh query
            md_attr = _u._MdAttr()
            if u.uct_md_query(self._md, ctypes.byref(md_attr)) == _u._UCS_OK:
                self._rkey_packed_size = int(md_attr.rkey_packed_size)
        if not 0 < self._rkey_packed_size <= _RKEY_MAX:
            self.close()
            raise RuntimeError(
                f"bad rkey_packed_size {self._rkey_packed_size} from "
                f"uct_md_query({self.dev_name}/{self.tl_name})"
            )

        # the worker REQUIRES a real async context (uct.h:1982 "Must not
        # be NULL"; uct_worker.c:56-58 returns INVALID_PARAM otherwise) --
        # exactly the uct_hello_world.c:611-618 sequence
        self._async = _u.async_context_create()
        self._worker = ctypes.c_void_p()
        rc = u.uct_worker_create(
            self._async,
            UCS_THREAD_MODE_SERIALIZED,
            ctypes.byref(self._worker),
        )
        if rc != _u._UCS_OK:
            self.close()
            raise RuntimeError(f"uct_worker_create failed {_u.status_name(rc)}")

        # read the iface config so open gets the env-provided defaults,
        # then inject QoS (IB_TRAFFIC_CLASS / IB_SL) -- the function is
        # uct_md_iface_config_read (md is the first arg)
        iface_config = ctypes.c_void_p()
        rc = u.uct_md_iface_config_read(
            self._md, tl_name.encode(), None, None, ctypes.byref(iface_config)
        )
        if rc != _u._UCS_OK:
            self.close()
            raise RuntimeError(f"uct_md_iface_config_read failed {_u.status_name(rc)}")
        try:
            if qos is not None:
                for key, value in qos.items():
                    rc = u.uct_config_modify(
                        iface_config, key.encode(), str(value).encode()
                    )
                    if rc != _u._UCS_OK:
                        lwd_logger.warning(
                            "uct_config_modify(%s=%s) failed %s",
                            key,
                            value,
                            _u.status_name(rc),
                        )

            params = _u._IfaceParams()
            params.field_mask = (
                UCT_IFACE_PARAM_FIELD_OPEN_MODE
                | UCT_IFACE_PARAM_FIELD_DEVICE
                | UCT_IFACE_PARAM_FIELD_ERR_HANDLER
                | UCT_IFACE_PARAM_FIELD_ERR_HANDLER_ARG
            )
            params.open_mode = UCT_IFACE_OPEN_MODE_DEVICE
            params.tl_name = tl_name.encode()
            params.dev_name = self.dev_name.encode()
            # error level on purpose: this is the exact device string that
            # reaches uct_ib_device_find_port (ib_iface.c:1717) -- the
            # "failed to find port" error prints this very name
            lwd_logger.info(
                "[uct][iface-open] md=%s tl=%r dev=%r (from resource "
                "discovery; ':port' suffix included is expected)",
                "shared" if self._md_shared else "own",
                tl_name,
                self.dev_name,
            )
            self._err_cb_closure = _u._ErrHandler(err_cb) if err_cb else None
            params.err_handler = (
                ctypes.cast(self._err_cb_closure, ctypes.c_void_p)
                if self._err_cb_closure
                else None
            )
            params.err_handler_arg = ctypes.c_void_p(id(self))

            self._iface = ctypes.c_void_p()
            rc = u.uct_iface_open(
                self._md,
                self._worker,
                ctypes.byref(params),
                iface_config,
                ctypes.byref(self._iface),
            )
            if rc != _u._UCS_OK:
                self.close()
                lwd_logger.error(
                    "[uct][iface-open] dev=%r tl=%r FAILED: %s "
                    "(a preceding UCX 'failed to find port' line means the "
                    "dev_name's port is not usable on this NIC)",
                    self.dev_name,
                    tl_name,
                    _u.status_name(rc),
                )
                raise RuntimeError(
                    f"uct_iface_open({self.dev_name}/{self.tl_name}) failed "
                    f"{_u.status_name(rc)}"
                )
            lwd_logger.info(
                "[uct][iface-open] dev=%r tl=%r OK",
                self.dev_name,
                tl_name,
            )
        finally:
            # UCP releases the config right after uct_iface_open
            # (ucp_worker.c:1489); leaking it leaks the parsed config tree
            u.uct_config_release(iface_config)

        # enable progress: without this the iface is inert (the inline
        # function is called through the ops struct -- see uct.py)
        rc = _u._iface_progress_enable(
            self._iface.value, UCT_PROGRESS_SEND | UCT_PROGRESS_RECV
        )
        if rc != _u._UCS_OK:
            self.close()
            raise RuntimeError(f"uct_iface_progress_enable failed {_u.status_name(rc)}")

        # query attributes (address lengths, caps) and sanity-check the
        # flags this transport must provide
        self._attr = _u._IfaceAttr()
        rc = u.uct_iface_query(self._iface, ctypes.byref(self._attr))
        if rc != _u._UCS_OK:
            self.close()
            raise RuntimeError(f"uct_iface_query failed {_u.status_name(rc)}")
        flags = self._attr.cap.flags
        required = (
            UCT_IFACE_FLAG_CONNECT_TO_EP
            | UCT_IFACE_FLAG_AM_BCOPY
            | UCT_IFACE_FLAG_PUT_ZCOPY
            | UCT_IFACE_FLAG_ERRHANDLE_PEER_FAILURE
        )
        if (flags & required) != required:
            self.close()
            raise RuntimeError(
                f"{self.dev_name}/{self.tl_name} lacks required caps "
                f"(flags={flags:#x} need={required:#x})"
            )
        self.device_addr_len = self._attr.device_addr_len
        self.iface_addr_len = self._attr.iface_addr_len
        self.ep_addr_len = self._attr.ep_addr_len
        self.am_max_bcopy = self._attr.cap.am_max_bcopy
        self.put_max_zcopy = self._attr.cap.put_max_zcopy
        # wire packet size = the QP path MTU as the transport reports it
        # (may sit BELOW the configured port MTU: ib_iface.c:1626 forces
        # CX4LX/CX5/CX6 ports down to 2048); stripe_plan rounds slices
        # to a multiple of this. opt_zcopy_align (PCIe DMA alignment)
        # divides every MTU the verbs enum can report, so it is implied.
        self.put_align_mtu = self._attr.cap.put_align_mtu or 4096
        # ep set: UCP lane semantics (wireup/select.c:1885-1975) -- the
        # lane pool per device is capped by its path count, lane i rides
        # path i, and a path never carries a second lane. The cap is
        # UCX_MAX_RNDV_LANES (rndv_lanes_hint) and the path count is
        # UCX_IB_NUM_PATHS (already parsed into dev_num_paths), so the
        # set is one-dimensional: min(cap, paths) eps -- the exact
        # topology UCP builds for the same env (PATHS=2 + LANES=2 ->
        # 2 QPs on paths 0,1). Bound: UCP_MAX_LANES_LEGACY
        # (ucp_types.h:43), UCP's classic per-ep lane cap.
        self.n_paths = max(1, min(n_paths or self._attr.dev_num_paths or 1, 4))
        self.n_lanes = max(
            1,
            min(
                n_lanes or _u.rndv_lanes_hint(),
                self.n_paths,
                16,  # UCP_MAX_LANES_LEGACY
            ),
        )
        self.n_eps = self.n_lanes
        self.n_eps_eff = self.n_eps
        lwd_logger.info(
            "[uct][iface-attr] dev=%r flags=%#x cap.am_max_bcopy=%d "
            "cap.put_max_zcopy=%d cap.put_align_mtu=%d "
            "addr_len(dev/iface/ep)=%d/%d/%d "
            "dev_num_paths=%d -> n_paths=%d n_lanes=%d n_eps=%d",
            self.dev_name,
            flags,
            self.am_max_bcopy,
            self.put_max_zcopy,
            self.put_align_mtu,
            self.device_addr_len,
            self.iface_addr_len,
            self.ep_addr_len,
            self._attr.dev_num_paths,
            self.n_paths,
            self.n_lanes,
            self.n_eps,
        )

        # register the AM receive handler (fires inside progress)
        self._am_cb_closure = _u._AmCallback(am_cb) if am_cb else None
        rc = u.uct_iface_set_am_handler(
            self._iface,
            _AM_ID,
            self._am_cb_closure,
            ctypes.c_void_p(am_arg) if am_arg is not None else None,
            0,  # cb_flags: 0 = invoked from progress (our IO thread)
        )
        if rc != _u._UCS_OK:
            self.close()
            lwd_logger.error(
                "[uct][am-handler] dev=%r id=%d FAILED: %s",
                self.dev_name,
                _AM_ID,
                _u.status_name(rc),
            )
            raise RuntimeError(f"uct_iface_set_am_handler failed {_u.status_name(rc)}")
        lwd_logger.info("[uct][am-handler] dev=%r id=%d OK", self.dev_name, _AM_ID)

        # create the eps: lane i rides path i (UCP's dev_count scheme,
        # wireup/select.c:1926) -- n_eps <= n_paths always, so the index
        # IS the path. rc_verbs bakes path_index into the RoCEv2 flow
        # label / UDP source port (ib_iface.c:1050-1056), so the network
        # hashes the QPs onto different LAG/ECMP members
        for i in range(self.n_eps):
            ep_params = _u._EpParams()
            ep_params.field_mask = (
                UCT_EP_PARAM_FIELD_IFACE | UCT_EP_PARAM_FIELD_PATH_INDEX
            )
            ep_params.iface = self._iface
            ep_params.path_index = i
            ep = ctypes.c_void_p()
            rc = u.uct_ep_create(ctypes.byref(ep_params), ctypes.byref(ep))
            if rc != _u._UCS_OK:
                self.close()
                lwd_logger.error(
                    "[uct][ep-create] dev=%r ep=%d FAILED: %s",
                    self.dev_name,
                    i,
                    _u.status_name(rc),
                )
                raise RuntimeError(f"uct_ep_create failed {_u.status_name(rc)}")
            self._eps.append(ep)
            ep_addr = ctypes.create_string_buffer(self.ep_addr_len)
            rc = u.uct_ep_get_address(ep, ctypes.addressof(ep_addr))
            if rc != _u._UCS_OK:
                self.close()
                lwd_logger.error(
                    "[uct][addr] dev=%r ep=%d ep_get_address FAILED: %s",
                    self.dev_name,
                    i,
                    _u.status_name(rc),
                )
                raise RuntimeError(f"uct_ep_get_address failed {_u.status_name(rc)}")
            self._ep_addrs.append(ep_addr)
        self._ep = self._eps[0]
        lwd_logger.info(
            "[uct][ep-create] dev=%r created %d ep(s) = min(UCX_MAX_RNDV_LANES, "
            "dev_num_paths=%d); ep i rides path i; AM/control rides ep[0], "
            "put stripes across all",
            self.dev_name,
            self.n_eps,
            self._attr.dev_num_paths,
        )

        self._dev_addr = ctypes.create_string_buffer(self.device_addr_len)
        rc = u.uct_iface_get_device_address(
            self._iface, ctypes.addressof(self._dev_addr)
        )
        if rc != _u._UCS_OK:
            self.close()
            raise RuntimeError(
                f"uct_iface_get_device_address failed {_u.status_name(rc)}"
            )
        self._iface_addr = (
            ctypes.create_string_buffer(self.iface_addr_len)
            if self.iface_addr_len
            else None
        )
        if self._iface_addr is not None:
            rc = u.uct_iface_get_address(
                self._iface, ctypes.addressof(self._iface_addr)
            )
            if rc != _u._UCS_OK:
                self.close()
                raise RuntimeError(f"uct_iface_get_address failed {_u.status_name(rc)}")
        lwd_logger.info(
            "[uct][addr] dev=%r addresses captured (dev %d B, %d x ep %d B) "
            "-- UctLink construction complete",
            self.dev_name,
            self.device_addr_len,
            self.n_eps,
            self.ep_addr_len,
        )
        self._closable = True

    # ------------------------------------------------------------------ #
    # address / handshake helpers                                        #
    # ------------------------------------------------------------------ #
    def pack_addresses(self) -> bytes:
        """Our exchangeable addresses as the UHC3 handshake body:
        (device_addr + iface_addr + ep_addr x n_paths)."""
        return _pack_addrs(
            bytes(self._dev_addr),
            bytes(self._iface_addr) if self._iface_addr is not None else b"",
            [bytes(addr) for addr in self._ep_addrs],
        )

    def connect(self, peer_addrs: bytes) -> None:
        """Connect every local ep to the peer's exchanged ep addresses
        (ep i <-> peer ep i). The effective ep count is the minimum of
        both sides -- the receiver does not care which QP a put arrives
        on (shared iface AM handler and slots), so a smaller peer simply
        narrows the sender's stripe width."""
        u = self._u
        dev, _iface, peer_eps = _unpack_addrs(peer_addrs)
        n = min(len(self._eps), len(peer_eps))
        if n < 1:
            raise ConnectionError(
                f"peer exchanged {len(peer_eps)} ep address(es) on {self.dev_name}"
            )
        dev_buf = ctypes.create_string_buffer(dev, len(dev))
        for i in range(n):
            ep_buf = ctypes.create_string_buffer(peer_eps[i], len(peer_eps[i]))
            rc = u.uct_ep_connect_to_ep(
                self._eps[i],
                ctypes.addressof(dev_buf),
                ctypes.addressof(ep_buf),
            )
            if rc != _u._UCS_OK:
                lwd_logger.error(
                    "[uct][connect] dev=%r path=%d connect_to_ep FAILED: %s",
                    self.dev_name,
                    i,
                    _u.status_name(rc),
                )
                raise RuntimeError(f"uct_ep_connect_to_ep failed {_u.status_name(rc)}")
            lwd_logger.info(
                "[uct][connect] dev=%r ep=%d/%d connect_to_ep OK (RC QP transitioned)",
                self.dev_name,
                i,
                n - 1,
            )
        self.n_eps_eff = n
        if n != self.n_eps:
            lwd_logger.warning(
                "[uct][connect] dev=%r ep count negotiated %d -> %d "
                "(local/peer mismatch; extras idle)",
                self.dev_name,
                self.n_eps,
                n,
            )

    # ------------------------------------------------------------------ #
    # rkey handling                                                       #
    # ------------------------------------------------------------------ #
    def register_blocks(self, blocks) -> bytes:
        """Register every pool block as an MR on the iface's MD and pack
        the caps payload: per block (addr u64, rkey_len u32, rkey blob).
        The memh stays local (self.block_memh) for zcopy sends."""
        u = self._u
        caps = b""
        n_ok = 0
        for blk in blocks:
            if blk.index in self.block_memh:
                raise RuntimeError(f"block {blk.index} registered twice")
            memh = ctypes.c_void_p()
            rc = u.uct_md_mem_reg(
                self._md,
                ctypes.c_void_p(blk.addr),
                len(blk.buf),
                _u.UCT_MD_MEM_ACCESS_RMA,  # remote put/get + local r/w:
                # the pool serves both the send (source) and the recv
                # (peer's put target) role
                ctypes.byref(memh),
            )
            if rc != _u._UCS_OK:
                lwd_logger.error(
                    "[uct][mem-reg] dev=%r block %d (%d bytes) FAILED: %s",
                    self.dev_name,
                    blk.index,
                    len(blk.buf),
                    _u.status_name(rc),
                )
                raise RuntimeError(
                    f"uct_md_mem_reg failed for block {blk.index}: {_u.status_name(rc)}"
                )
            rkey_buf = ctypes.create_string_buffer(self._rkey_packed_size)
            rc = u.uct_md_mkey_pack(self._md, memh, ctypes.addressof(rkey_buf))
            if rc != _u._UCS_OK:
                raise RuntimeError(
                    f"uct_md_mkey_pack failed for block {blk.index}: "
                    f"{_u.status_name(rc)}"
                )
            rkey = bytes(rkey_buf.raw)
            self.block_memh[blk.index] = memh
            self.block_rkey[blk.index] = rkey
            self.block_addr[blk.index] = blk.addr
            caps += struct.pack("!QI", blk.addr, self._rkey_packed_size) + rkey
            n_ok += 1
        lwd_logger.info(
            "[uct][mem-reg] dev=%r registered %d block(s) x %d bytes "
            "(rkey_packed_size=%d, caps %d bytes)",
            self.dev_name,
            n_ok,
            len(blocks[0].buf) if blocks else 0,
            self._rkey_packed_size,
            len(caps),
        )
        return caps

    def unpack_rkey(self, blob: bytes) -> int:
        """Unpack one peer rkey blob with THIS link's component; returns
        the u64 rkey value for put_zcopy. The bundle is kept alive on the
        link (the rkey is only valid while its handle lives) and released
        in close()."""
        u = self._u
        buf = ctypes.create_string_buffer(blob, len(blob))
        bundle = _u._RkeyBundle()
        rc = u.uct_rkey_unpack(
            self._component, ctypes.addressof(buf), ctypes.byref(bundle)
        )
        if rc != _u._UCS_OK:
            raise RuntimeError(f"uct_rkey_unpack failed {_u.status_name(rc)}")
        self._peer_bundles.append(bundle)
        return int(bundle.rkey)

    def register_target(self, addr: int, length: int) -> bytes | None:
        """Register a CONSUMER buffer for direct peer puts (the UCP-rndv
        zero-copy scheme): the receiver publishes (addr, rkey) for the
        sender, which put_zcopy's straight into the final destination --
        no intermediate slot, no copy-out. Cached by (addr, length): the
        MR is held for the buffer's life (UCP's rcache model), so repeat
        publishes of the same long-lived buffer are free. Returns the
        packed rkey blob, or None when registration fails (the caller
        falls back to the slot path)."""
        key = (addr, length)
        cached = self._target_regs.get(key)
        if cached is not None:
            return cached[1]
        u = self._u
        memh = ctypes.c_void_p()
        rc = u.uct_md_mem_reg(
            self._md,
            ctypes.c_void_p(addr),
            length,
            _u.UCT_MD_MEM_ACCESS_RMA,
            ctypes.byref(memh),
        )
        if rc != _u._UCS_OK:
            lwd_logger.warning(
                "[uct][tgt-reg] dev=%r buffer %#x+%d FAILED: %s "
                "(receiver falls back to slot delivery)",
                self.dev_name,
                addr,
                length,
                _u.status_name(rc),
            )
            return None
        rkey_buf = ctypes.create_string_buffer(self._rkey_packed_size)
        rc = u.uct_md_mkey_pack(self._md, memh, ctypes.addressof(rkey_buf))
        if rc != _u._UCS_OK:
            with contextlib.suppress(Exception):
                u.uct_md_mem_dereg(self._md, memh)
            lwd_logger.warning(
                "[uct][tgt-reg] dev=%r buffer %#x mkey_pack FAILED: %s",
                self.dev_name,
                addr,
                _u.status_name(rc),
            )
            return None
        blob = bytes(rkey_buf.raw)
        self._target_regs[key] = (memh, blob)
        lwd_logger.info(
            "[uct][tgt-reg] dev=%r consumer buffer %#x+%d registered "
            "(rkey %d B, cache %d)",
            self.dev_name,
            addr,
            length,
            self._rkey_packed_size,
            len(self._target_regs),
        )
        return blob

    # ------------------------------------------------------------------ #
    # data path (IO thread only)                                         #
    # ------------------------------------------------------------------ #
    def am_bcopy(self, tag: int, payload: bytes) -> None:
        """Send one small AM message (doorbell / ack / eager small frame):
        the 8-byte tag header travels in the AM header, payload as bcopy
        (UCT copies it into a bounce buffer -- no registration needed).
        bcopy returns when the payload is copied; completion is tracked
        by the transport's internal flow."""
        hdr = struct.pack(_AM_HDR_FMT, tag)
        holder = {"data": hdr + payload, "pos": 0}

        def pack_cb(dest, arg):  # noqa: ANN001
            d = holder["data"]
            ctypes.memmove(dest, d, len(d))
            return len(d)

        pack_closure = _u._PackCb(pack_cb)
        # keep the closure alive across the call
        self._pack_closures = getattr(self, "_pack_closures", [])
        self._pack_closures.append(pack_closure)
        try:
            # inline function: called through the ops struct
            n = _u._ep_am_bcopy(
                self._ep.value,
                _AM_ID,
                ctypes.cast(pack_closure, ctypes.c_void_p).value or 0,
                0,
                0,
            )
        finally:
            self._pack_closures.pop()
        if n < 0:
            raise RuntimeError(f"uct_ep_am_bcopy failed {_u.status_name(int(n))}")

    def am_zcopy(self, tag: int, addr: int, size: int, blk_index: int, on_done) -> None:
        """Send an eager frame from a registered block (no copy): the tag
        travels as the 8-byte AM header buffer, the block is the zcopy
        payload. ``on_done`` (callable, IO thread) fires when UCT reports
        completion -- inside progress()."""
        hdr_buf = ctypes.create_string_buffer(
            struct.pack(_AM_HDR_FMT, tag), _AM_HDR_SIZE
        )
        iov = _u._Iov()
        iov.buffer = ctypes.c_void_p(addr)
        iov.length = size
        iov.memh = self.block_memh.get(blk_index)
        iov.stride = 0
        iov.count = 1
        holder = self._make_comp(on_done, hdr_buf, [iov])
        # inline function: called through the ops struct (the header is a
        # buffer + length, NOT a u64 immediate)
        rc = _u._ep_am_zcopy(
            self._ep.value,
            _AM_ID,
            ctypes.addressof(holder.hdr),
            _AM_HDR_SIZE,
            ctypes.addressof(holder.iovs[0]),
            1,
            0,
            ctypes.addressof(holder.comp),
        )
        if rc != _u._UCS_OK and rc != _u._UCS_INPROGRESS:
            self._drop_comp(holder)
            raise RuntimeError(f"uct_ep_am_zcopy failed {_u.status_name(rc)}")

    def put_zcopy_striped(
        self,
        addr: int,
        size: int,
        blk_index: int,
        remote_addr: int,
        rkey: int,
        on_done,
        spread: int = 0,
    ) -> None:
        """Large frame: one-sided RDMA WRITE into the peer's published
        slot, STRIPED across the ep grid (UCP's multi-lane scheme).

        The frame splits into n_active slices (n_active = clamped
        eps x size/MIN_RMA_CHUNK, 4K-aligned slice boundaries); slice j
        goes to ep[(spread + j) % n_eps_eff], so every stripe covers the
        whole grid -- lane-level QP parallelism AND flow-label path
        spread at once. ONE uct_completion_t aggregates all slices
        (count = n_active): UCT decrements it per completed slice and
        fires the callback once, when every slice has landed (RC CQEs
        mean the data is on the peer) -- only then ``on_done`` sends the
        doorbell.

        Failure rule: if any slice fails to POST, the holder stays on
        the pending list (already-posted slices keep decrementing it;
        the count will never reach zero) and the exception propagates --
        the channel treats it as a broken link. The holder must NOT be
        dropped: its iov/comp memory is referenced by in-flight WRs."""
        memh = self.block_memh.get(blk_index)
        n_eps = self.n_eps_eff
        # align = THIS link's actual wire packet size (attr.put_align_mtu):
        # slice lengths land on whole MTU packets per QP; the old hardcoded
        # 4K was the same idea, but read from the transport instead
        plan = stripe_plan(size, n_eps, self.put_align_mtu)
        n_active = len(plan)
        iovs = []
        for off, ln in plan:
            iov = _u._Iov()
            iov.buffer = ctypes.c_void_p(addr + off)
            iov.length = ln
            iov.memh = memh
            iov.stride = 0
            iov.count = 1
            iovs.append(iov)
        holder = self._make_comp(on_done, None, iovs)
        holder.comp.count = n_active
        for j, (off, _ln) in enumerate(plan):
            ep = self._eps[(spread + j) % n_eps]
            # inline function: called through the ops struct
            rc = _u._ep_put_zcopy(
                ep.value,
                ctypes.addressof(iovs[j]),
                1,
                remote_addr + off,
                rkey,
                ctypes.addressof(holder.comp),
            )
            if rc != _u._UCS_OK and rc != _u._UCS_INPROGRESS:
                # NOT dropped: in-flight sibling slices still reference
                # the holder; the never-zero count parks it until the
                # link teardown clears pending comps
                raise RuntimeError(
                    f"uct_ep_put_zcopy slice {j}/{n_active} failed {_u.status_name(rc)}"
                )

    # ------------------------------------------------------------------ #
    # zcopy completion plumbing                                           #
    # ------------------------------------------------------------------ #
    def _make_comp(self, on_done, hdr, iovs) -> _CompHolder:
        """Build one uct_completion_t whose callback (fired inside
        progress) removes the holder from the pending list and calls
        ``on_done(comp.status)``. hdr and every iov are kept alive on the
        holder: UCT requires the header buffer and the iov structs to
        stay valid until completion. The caller sets comp.count to the
        number of transport operations sharing this completion (1 for AM,
        the slice count for striped puts).

        The completion's status ALWAYS reaches on_done, including
        error statuses: uct_completion_update_status keeps the FIRST
        failure status, so a slice that failed at RC-retry-exhaustion
        and was then purged at ep destroy (UCS_ERR_CANCELED per
        rc_verbs_ep cleanup) fires with the first status, not CANCELED.
        The send wrappers must settle their op on every status (error
        settlements keep staging released and futures progressing) and
        must never post follow-up traffic (doorbells) on an error --
        see am_zcopy_send / put_zcopy_send in the channel."""
        holder = _CompHolder(on_done, hdr, iovs)
        link = self

        def _cb(_comp_ptr):  # noqa: ANN001
            with contextlib.suppress(ValueError):
                link._pending_comps.remove(holder)
            if holder.comp.status == UCS_ERR_CANCELED:
                # Purged at link teardown: uct_ep_destroy cancels every
                # outstanding op and invokes its completion synchronously.
                # The affected send ops were already settled by the
                # channel's failure path -- the side effects must not run
                # twice. (The holder and this closure must stay alive
                # through the purge: close() keeps _pending_comps intact
                # until every ep is destroyed.)
                return
            try:
                on_done(holder.comp.status)
            except Exception:  # noqa: BLE001
                lwd_logger.exception("[uct] zcopy completion callback error")

        holder.closure = _u._CompletionCb(_cb)
        holder.comp.func = ctypes.cast(holder.closure, ctypes.c_void_p).value
        holder.comp.count = 1
        holder.comp.status = 0
        self._pending_comps.append(holder)
        return holder

    def _drop_comp(self, holder: _CompHolder) -> None:
        """Remove a holder on the post-failure path (before its completion
        can ever fire)."""
        with contextlib.suppress(ValueError):
            self._pending_comps.remove(holder)

    def progress(self) -> int:
        """Drive completions (AM receive callbacks + zcopy completions
        fire inside this call). Returns the number of operations advanced
        -- the same contract as UHC1's link.progress()."""
        return int(_u._iface_progress(self._iface.value))

    # ------------------------------------------------------------------ #
    # teardown                                                            #
    # ------------------------------------------------------------------ #
    def close(self) -> None:
        u = self._u
        # NOTE: _pending_comps is deliberately NOT cleared here. The
        # in-flight holders (each uct_completion_t plus its ctypes
        # closure) must stay valid while uct_ep_destroy purges
        # outstanding ops below and invokes their completions with
        # CANCELED -- clearing the list first freed the comp structs and
        # closures mid-purge and segfaulted the worker inside
        # uct_invoke_completion (use-after-free). The CANCELED branch in
        # the completion callback skips the side effects (the channel's
        # failure path already settled the affected ops); the holders
        # die with this link object once close() returns and the
        # channel drops its reference.
        if getattr(self, "_peer_bundles", None):
            for bundle in self._peer_bundles:
                with contextlib.suppress(Exception):
                    u.uct_rkey_release(self._component, ctypes.byref(bundle))
            self._peer_bundles = []
        for memh in self.block_memh.values():
            with contextlib.suppress(Exception):
                u.uct_md_mem_dereg(self._md, memh)
        self.block_memh.clear()
        for memh, _blob in self._target_regs.values():
            with contextlib.suppress(Exception):
                u.uct_md_mem_dereg(self._md, memh)
        self._target_regs.clear()
        self.block_rkey.clear()
        self.block_addr.clear()
        for ep in getattr(self, "_eps", None) or []:
            if ep is not None and ep.value:
                with contextlib.suppress(Exception):
                    u.uct_ep_destroy(ep)
        self._eps = []
        self._ep_addrs = []
        self._ep = None
        if getattr(self, "_iface", None) and self._iface.value:
            with contextlib.suppress(Exception):
                u.uct_iface_close(self._iface)
        self._iface = None
        if getattr(self, "_worker", None) and self._worker.value:
            with contextlib.suppress(Exception):
                u.uct_worker_destroy(self._worker)
        self._worker = None
        if getattr(self, "_async", None) and self._async.value:
            _u.async_context_destroy(self._async)
        self._async = None
        if getattr(self, "_md", None) and self._md.value and not self._md_shared:
            with contextlib.suppress(Exception):
                u.uct_md_close(self._md)
        self._md = None


class _CompHolder:
    """One in-flight zcopy completion: the ctypes uct_completion_t, the
    CFUNCTYPE closure that UCT invokes inside progress, the header
    buffer and every iov struct that must outlive the post until
    completion (one per stripe slice; a single completion aggregates
    them all -- comp.count == number of transport operations)."""

    __slots__ = ("on_done", "hdr", "iovs", "comp", "closure")

    def __init__(self, on_done, hdr, iovs) -> None:
        self.on_done = on_done
        self.hdr = hdr
        self.iovs = iovs
        self.comp = _u._Completion()
        self.closure: Any = None  # set by UctLink._make_comp
