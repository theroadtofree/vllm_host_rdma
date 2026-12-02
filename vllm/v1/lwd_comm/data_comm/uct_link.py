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
import logging
import struct
from dataclasses import dataclass
from typing import Any

from vllm.v1.lwd_comm.data_comm import uct as _u
from vllm.v1.lwd_comm.data_comm.uct import (
    UCS_THREAD_MODE_SERIALIZED,
    UCT_AM_ID_MAX,
    UCT_EP_PARAM_FIELD_IFACE,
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

logger = logging.getLogger(__name__)

# AM id for all UHC3 messages: the highest valid id (UCT_AM_ID_MAX-1=31,
# a 5-bit field). Safe because this link's iface has no other AM user --
# no UCP worker, no shared handle; both peers run this same code.
_AM_ID = UCT_AM_ID_MAX - 1

# AM header: the 8-byte tag (low 61 bits application, top 3 bits reserved
# for doorbell/ack markers -- same bit layout UHC1 used)
_AM_HDR_FMT = "!Q"
_AM_HDR_SIZE = struct.calcsize(_AM_HDR_FMT)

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
        self._ep: Any = None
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
            raise RuntimeError(
                f"uct_md_iface_config_read failed {_u.status_name(rc)}"
            )
        try:
            if qos is not None:
                for key, value in qos.items():
                    rc = u.uct_config_modify(
                        iface_config, key.encode(), str(value).encode()
                    )
                    if rc != _u._UCS_OK:
                        logger.warning(
                            "uct_config_modify(%s=%s) failed %s",
                            key, value, _u.status_name(rc),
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
            logger.error(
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
                logger.error(
                    "[uct][iface-open] dev=%r tl=%r FAILED: %s "
                    "(a preceding UCX 'failed to find port' line means the "
                    "dev_name's port is not usable on this NIC)",
                    self.dev_name, tl_name, _u.status_name(rc),
                )
                raise RuntimeError(
                    f"uct_iface_open({self.dev_name}/{self.tl_name}) failed "
                    f"{_u.status_name(rc)}"
                )
            logger.error(
                "[uct][iface-open] dev=%r tl=%r OK",
                self.dev_name, tl_name,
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
            raise RuntimeError(
                f"uct_iface_progress_enable failed {_u.status_name(rc)}"
            )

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
        logger.error(
            "[uct][iface-attr] dev=%r flags=%#x cap.am_max_bcopy=%d "
            "cap.put_max_zcopy=%d addr_len(dev/iface/ep)=%d/%d/%d",
            self.dev_name, flags, self.am_max_bcopy, self.put_max_zcopy,
            self.device_addr_len, self.iface_addr_len, self.ep_addr_len,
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
            logger.error(
                "[uct][am-handler] dev=%r id=%d FAILED: %s",
                self.dev_name, _AM_ID, _u.status_name(rc),
            )
            raise RuntimeError(
                f"uct_iface_set_am_handler failed {_u.status_name(rc)}"
            )
        logger.error("[uct][am-handler] dev=%r id=%d OK", self.dev_name, _AM_ID)

        # create the (unconnected) ep and snapshot our addresses
        ep_params = _u._EpParams()
        ep_params.field_mask = UCT_EP_PARAM_FIELD_IFACE
        ep_params.iface = self._iface
        self._ep = ctypes.c_void_p()
        rc = u.uct_ep_create(ctypes.byref(ep_params), ctypes.byref(self._ep))
        if rc != _u._UCS_OK:
            self.close()
            logger.error(
                "[uct][ep-create] dev=%r FAILED: %s",
                self.dev_name, _u.status_name(rc),
            )
            raise RuntimeError(f"uct_ep_create failed {_u.status_name(rc)}")
        logger.error("[uct][ep-create] dev=%r OK", self.dev_name)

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
                raise RuntimeError(
                    f"uct_iface_get_address failed {_u.status_name(rc)}"
                )
        self._ep_addr = ctypes.create_string_buffer(self.ep_addr_len)
        rc = u.uct_ep_get_address(
            self._ep, ctypes.addressof(self._ep_addr)
        )
        if rc != _u._UCS_OK:
            self.close()
            logger.error(
                "[uct][addr] dev=%r ep_get_address FAILED: %s",
                self.dev_name, _u.status_name(rc),
            )
            raise RuntimeError(
                f"uct_ep_get_address failed {_u.status_name(rc)}"
            )
        logger.error(
            "[uct][addr] dev=%r addresses captured (dev %d B, ep %d B) "
            "-- UctLink construction complete",
            self.dev_name, self.device_addr_len, self.ep_addr_len,
        )
        self._closable = True

    # ------------------------------------------------------------------ #
    # address / handshake helpers                                        #
    # ------------------------------------------------------------------ #
    def pack_addresses(self) -> bytes:
        """Our exchangeable addresses as the UHC3 handshake body:
        (device_addr + iface_addr + ep_addr), length-prefixed."""
        parts = [bytes(self._dev_addr)]
        parts.append(
            bytes(self._iface_addr) if self._iface_addr is not None else b""
        )
        parts.append(bytes(self._ep_addr))
        return (
            struct.pack("!III", len(parts[0]), len(parts[1]), len(parts[2]))
            + b"".join(parts)
        )

    def connect(self, peer_addrs: bytes) -> None:
        """Connect the ep to the peer's exchanged addresses."""
        dlen, ilen, elen = struct.unpack_from("!III", peer_addrs, 0)
        off = 12
        dev = peer_addrs[off : off + dlen]
        off += dlen
        off += ilen  # iface_addr: unused by connect_to_ep (rc path uses
        # device + ep addresses; kept in the blob for future iface-mode
        # transports)
        ep = peer_addrs[off : off + elen]
        dev_buf = ctypes.create_string_buffer(dev, dlen)
        ep_buf = ctypes.create_string_buffer(ep, elen)
        rc = self._u.uct_ep_connect_to_ep(
            self._ep,
            ctypes.addressof(dev_buf),
            ctypes.addressof(ep_buf),
        )
        if rc != _u._UCS_OK:
            logger.error(
                "[uct][connect] dev=%r connect_to_ep FAILED: %s "
                "(peer dev_addr %d B, ep_addr %d B)",
                self.dev_name, _u.status_name(rc), dlen, elen,
            )
            raise RuntimeError(
                f"uct_ep_connect_to_ep failed {_u.status_name(rc)}"
            )
        logger.error(
            "[uct][connect] dev=%r connect_to_ep OK (RC QP transitioned)",
            self.dev_name,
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
                logger.error(
                    "[uct][mem-reg] dev=%r block %d (%d bytes) FAILED: %s",
                    self.dev_name, blk.index, len(blk.buf), _u.status_name(rc),
                )
                raise RuntimeError(
                    f"uct_md_mem_reg failed for block {blk.index}: "
                    f"{_u.status_name(rc)}"
                )
            rkey_buf = ctypes.create_string_buffer(self._rkey_packed_size)
            rc = u.uct_md_mkey_pack(
                self._md, memh, ctypes.addressof(rkey_buf)
            )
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
        logger.error(
            "[uct][mem-reg] dev=%r registered %d block(s) x %d bytes "
            "(rkey_packed_size=%d, caps %d bytes)",
            self.dev_name, n_ok, len(blocks[0].buf) if blocks else 0,
            self._rkey_packed_size, len(caps),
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
            raise RuntimeError(
                f"uct_ep_am_bcopy failed {_u.status_name(int(n))}"
            )

    def am_zcopy(self, tag: int, addr: int, size: int, blk_index: int,
                 on_done) -> None:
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
        holder = self._make_comp(on_done, hdr_buf, iov)
        # inline function: called through the ops struct (the header is a
        # buffer + length, NOT a u64 immediate)
        rc = _u._ep_am_zcopy(
            self._ep.value,
            _AM_ID,
            ctypes.addressof(holder.hdr),
            _AM_HDR_SIZE,
            ctypes.addressof(holder.iov),
            1,
            0,
            ctypes.addressof(holder.comp),
        )
        if rc != _u._UCS_OK and rc != -1:  # -1 = UCS_IN_PROGRESS
            self._drop_comp(holder)
            raise RuntimeError(
                f"uct_ep_am_zcopy failed {_u.status_name(rc)}"
            )

    def put_zcopy(
        self, addr: int, size: int, blk_index: int, remote_addr: int,
        rkey: int, on_done
    ) -> None:
        """Large frame: one-sided RDMA WRITE into the peer's published
        slot. ``rkey`` is the unpacked u64 rkey value (from unpack_rkey).
        ``on_done`` (callable, IO thread) fires when the data has landed
        (RC CQE, inside progress)."""
        iov = _u._Iov()
        iov.buffer = ctypes.c_void_p(addr)
        iov.length = size
        iov.memh = self.block_memh.get(blk_index)
        iov.stride = 0
        iov.count = 1
        holder = self._make_comp(on_done, None, iov)
        # inline function: called through the ops struct
        rc = _u._ep_put_zcopy(
            self._ep.value,
            ctypes.addressof(holder.iov),
            1,
            remote_addr,
            rkey,
            ctypes.addressof(holder.comp),
        )
        if rc != _u._UCS_OK and rc != -1:  # -1 = UCS_IN_PROGRESS
            self._drop_comp(holder)
            raise RuntimeError(
                f"uct_ep_put_zcopy failed {_u.status_name(rc)}"
            )

    # ------------------------------------------------------------------ #
    # zcopy completion plumbing                                           #
    # ------------------------------------------------------------------ #
    def _make_comp(self, on_done, hdr, iov) -> _CompHolder:
        """Build one uct_completion_t whose callback (fired inside
        progress) removes the holder from the pending list and calls
        on_done. hdr/iov are kept alive on the holder: UCT requires the
        header buffer and the iov array to stay valid until completion."""
        holder = _CompHolder(on_done, hdr, iov)
        link = self

        def _cb(_comp_ptr):  # noqa: ANN001
            with contextlib.suppress(ValueError):
                link._pending_comps.remove(holder)
            try:
                on_done()
            except Exception:  # noqa: BLE001
                logger.exception("[uct] zcopy completion callback error")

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

    def _fail_pending_comps(self) -> None:
        """Link teardown: nothing fires anymore -- drop the pending
        holders (their ops are settled by the channel's failure path)."""
        self._pending_comps.clear()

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
        # nothing can fire after teardown: drop the pending completions
        # (the channel's failure path settles the affected ops)
        self._fail_pending_comps()
        if getattr(self, "_peer_bundles", None):
            for bundle in self._peer_bundles:
                with contextlib.suppress(Exception):
                    u.uct_rkey_release(self._component, ctypes.byref(bundle))
            self._peer_bundles = []
        for memh in self.block_memh.values():
            with contextlib.suppress(Exception):
                u.uct_md_mem_dereg(self._md, memh)
        self.block_memh.clear()
        self.block_rkey.clear()
        self.block_addr.clear()
        if getattr(self, "_ep", None) and self._ep.value:
            with contextlib.suppress(Exception):
                u.uct_ep_destroy(self._ep)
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
        if (
            getattr(self, "_md", None)
            and self._md.value
            and not self._md_shared
        ):
            with contextlib.suppress(Exception):
                u.uct_md_close(self._md)
        self._md = None


class _CompHolder:
    """One in-flight zcopy completion: the ctypes uct_completion_t, the
    CFUNCTYPE closure that UCT invokes inside progress, and the header
    buffer / iov struct that must outlive the post until completion."""

    __slots__ = ("on_done", "hdr", "iov", "comp", "closure")

    def __init__(self, on_done, hdr, iov) -> None:
        self.on_done = on_done
        self.hdr = hdr
        self.iov = iov
        self.comp = _u._Completion()
        self.closure: Any = None  # set by UctLink._make_comp
