# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UCT link layer for the UHC3 host data plane.

One link = one UCT worker + one rc_verbs iface + one connected ep + the
block-pool MRs registered on the iface's MD. The connection model is the
"app owns the exchange channel" pattern (hello_world.c / hcomm):

  * create worker + iface on the resolved (dev, tl) resource;
  * create an unconnected ep, get its device/iface/ep addresses;
  * the channel exchanges {device_addr, iface_addr, ep_addr} + caps (the
    packed block-pool rkeys) over the persistent data_port TCP;
  * ``uct_ep_connect_to_ep`` connects the RC QP directly -- no UCP
    wireup, no internal listener, no extra TCP connection anywhere.

Data path (all on this ONE ep -- rc_verbs is full-duplex):
  * small frames (eager + doorbells + acks): ``uct_ep_am_bcopy`` / a
    zcopy variant -- the AM id routes, the 8-byte header carries the tag;
  * large frames: ``uct_ep_put_zcopy`` into the peer's pre-published
    slots (addr+rkey from the handshake caps), followed by a doorbell AM.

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

from vllm.v1.lwd_comm.data_comm import uct as _u
from vllm.v1.lwd_comm.data_comm.uct import (
    UCS_THREAD_MODE_SERIALIZED,
    UCT_AM_ID_PRIV_BASE,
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

# AM id for all UHC3 messages (private range, well below protocol ids)
_AM_ID = UCT_AM_ID_PRIV_BASE + 1

# AM header layout: the 8-byte tag (same bit layout UHC1 used: low 61
# bits application, top 3 bits reserved for doorbell/ack markers)
_AM_HDR_FMT = "!Q"
_AM_HDR_SIZE = struct.calcsize(_AM_HDR_FMT)

# caps entry per registered block: remote slot addr + the packed rkey
# length + the rkey blob itself (variable-length, the handshake header
# carries the total caps length)
_RKEY_MAX = 64  # rc_verbs rkeys are small; generous bound

# Eager threshold: frames at or below this size go AM (bcopy packs them
# into a bounce buffer); larger frames go put_zcopy into the peer's slot.
_DEFAULT_EAGER_BYTES = 65536


@dataclass(frozen=True)
class UctQos:
    """Traffic class / SL applied via UCX env (UCT reads them at iface
    open from IB_TRAFFIC_CLASS / IB_SL), same values both peers."""

    traffic_class: int | None = None
    sl: int | None = None


class UctLink:
    """One UHC3 link's UCT resources.

    Lifecycle: resolve(dev,tl) -> open (worker+iface+ep, get addresses)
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
        res = _u.uct_find_resource(dev_name, tl_name)
        self._component = res["component"]
        self._md = res["md"]
        self.dev_name = res["dev_name"]
        self.tl_name = res["tl_name"]

        self._worker = ctypes.c_void_p()
        rc = u.uct_worker_create(
            None,  # default async context
            UCS_THREAD_MODE_SERIALIZED,
            ctypes.byref(self._worker),
        )
        if rc != _u._UCS_OK:
            self.close()
            raise RuntimeError(
                f"uct_worker_create failed {u.status_name(rc)}"
            )

        # read the iface config so open gets the env-provided defaults;
        # then inject QoS (IB_TRAFFIC_CLASS / IB_SL) into the config
        # exactly as UCP's ucp_apply_uct_config_list does (ucp_context.c:
        # 989-1002) -- these keys are read by rc_verbs at QP creation
        # (ib_iface.c:178/1047) and reach the wire via GRH traffic_class.
        # The function is uct_md_iface_config_read (md is the first arg).
        iface_config = ctypes.c_void_p()
        rc = u.uct_md_iface_config_read(
            self._md, tl_name.encode(), None, None, ctypes.byref(iface_config)
        )
        if rc != _u._UCS_OK:
            self.close()
            raise RuntimeError(
                f"uct_md_iface_config_read failed {u.status_name(rc)}"
            )
        if qos is not None:
            for key, value in qos.items():
                rc = u.uct_config_modify(
                    iface_config, key.encode(), str(value).encode()
                )
                if rc != _u._UCS_OK:
                    logger.warning(
                        "uct_config_modify(%s=%s) failed %s",
                        key, value, u.status_name(rc),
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
        params.dev_name = dev_name.encode()
        self._err_cb_closure = _u._ErrHandler(err_cb) if err_cb else None
        params._err_handler_cb = (
            ctypes.cast(self._err_cb_closure, ctypes.c_void_p)
            if self._err_cb_closure
            else None
        )
        params._err_handler_arg = ctypes.c_void_p(id(self))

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
            raise RuntimeError(
                f"uct_iface_open({dev_name}/{tl_name}) failed "
                f"{u.status_name(rc)}"
            )
        # release the config handle: UCP does this immediately after
        # uct_iface_open (ucp_worker.c:1489); leaking it leaks the
        # parsed env/config tree
        u.uct_config_release(iface_config)

        # enable progress: without this the iface is inert and
        # uct_iface_progress returns 0 forever (ucp_worker.c:609).
        # uct_iface_progress_enable is a header-inline (not exported from
        # libuct.so) -- we call it through the struct's ops function
        # pointer (see uct.py's _iface_progress_enable)
        rc = _u._iface_progress_enable(
            self._iface.value, UCT_PROGRESS_SEND | UCT_PROGRESS_RECV
        )
        if rc != _u._UCS_OK:
            self.close()
            raise RuntimeError(
                f"uct_iface_progress_enable failed {u.status_name(rc)}"
            )

        # query attributes (address lengths, caps) and sanity-check the
        # flags this transport must provide
        self._attr = _u._IfaceAttr()
        rc = u.uct_iface_query(self._iface, ctypes.byref(self._attr))
        if rc != _u._UCS_OK:
            self.close()
            raise RuntimeError(f"uct_iface_query failed {u.status_name(rc)}")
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
                f"{dev_name}/{tl_name} lacks required caps "
                f"(flags={flags:#x} need={required:#x})"
            )
        self.device_addr_len = self._attr.device_addr_len
        self.iface_addr_len = self._attr.iface_addr_len
        self.ep_addr_len = self._attr.ep_addr_len
        self.am_max_bcopy = self._attr.cap.am_max_bcopy
        self.put_max_zcopy = self._attr.cap.put_max_zcopy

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
            raise RuntimeError(
                f"uct_iface_set_am_handler failed {u.status_name(rc)}"
            )

        # create the (unconnected) ep and snapshot our addresses
        ep_params = _u._EpParams()
        ep_params.field_mask = UCT_EP_PARAM_FIELD_IFACE
        ep_params.iface = self._iface
        self._ep = ctypes.c_void_p()
        rc = u.uct_ep_create(ctypes.byref(ep_params), ctypes.byref(self._ep))
        if rc != _u._UCS_OK:
            self.close()
            raise RuntimeError(f"uct_ep_create failed {u.status_name(rc)}")

        self._dev_addr = ctypes.create_string_buffer(self.device_addr_len)
        rc = u.uct_iface_get_device_address(
            self._iface, ctypes.addressof(self._dev_addr)
        )
        if rc != _u._UCS_OK:
            self.close()
            raise RuntimeError(
                f"uct_iface_get_device_address failed {u.status_name(rc)}"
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
                    f"uct_iface_get_address failed {u.status_name(rc)}"
                )
        self._ep_addr = ctypes.create_string_buffer(self.ep_addr_len)
        rc = u.uct_ep_get_address(
            self._ep, ctypes.addressof(self._ep_addr)
        )
        if rc != _u._UCS_OK:
            self.close()
            raise RuntimeError(
                f"uct_ep_get_address failed {u.status_name(rc)}"
            )

        # per-block MRs (registered at register_blocks; packed rkeys go
        # to the handshake caps, memh stays local for zcopy sends)
        self.block_memh: dict[int, ctypes.c_void_p] = {}
        self.block_rkey: dict[int, bytes] = {}
        self.block_addr: dict[int, int] = {}
        self._closable = True

    # ------------------------------------------------------------------ #
    # address / handshake helpers                                        #
    # ------------------------------------------------------------------ #
    def pack_addresses(self) -> bytes:
        """Our exchangeable addresses as the UHC3 handshake body:
        (device_addr + iface_addr + ep_addr), length-prefixed."""
        parts = [bytes(self._dev_addr)]
        if self._iface_addr is not None:
            parts.append(bytes(self._iface_addr))
        else:
            parts.append(b"")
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
        _iface_addr = peer_addrs[off : off + ilen]
        off += ilen
        ep = peer_addrs[off : off + elen]
        dev_buf = ctypes.create_string_buffer(dev, dlen)
        ep_buf = ctypes.create_string_buffer(ep, elen)
        rc = self._u.uct_ep_connect_to_ep(
            self._ep,
            ctypes.addressof(dev_buf),
            ctypes.addressof(ep_buf),
        )
        if rc != _u._UCS_OK:
            raise RuntimeError(
                f"uct_ep_connect_to_ep failed {self._u.status_name(rc)}"
            )

    def register_blocks(self, blocks) -> bytes:
        """Register every pool block as an MR on the iface's MD and pack
        the caps payload: per block (addr u64, rkey_len u32, rkey blob).
        The memh stays local (self.block_memh) for zcopy sends."""
        caps = b""
        for blk in blocks:
            if blk.index in self.block_memh:
                raise RuntimeError(f"block {blk.index} registered twice")
            memh = ctypes.c_void_p()
            rc = self._u.uct_md_mem_reg(
                self._md,
                ctypes.c_void_p(blk.addr),
                len(blk.buf),
                0,  # no special flags: local write + remote write implied
                ctypes.byref(memh),
            )
            if rc != _u._UCS_OK:
                raise RuntimeError(
                    f"uct_md_mem_reg failed for block {blk.index}: "
                    f"{self._u.status_name(rc)}"
                )
            rkey_buf = ctypes.create_string_buffer(_RKEY_MAX)
            rc = self._u.uct_md_mkey_pack(
                self._md, memh, ctypes.addressof(rkey_buf)
            )
            if rc != _u._UCS_OK:
                raise RuntimeError(
                    f"uct_md_mkey_pack failed for block {blk.index}: "
                    f"{self._u.status_name(rc)}"
                )
            # the packed rkey is a variable-length blob; its length is
            # component-specific, discovered by reading the packed size
            # (md_attr.rkey_packed_size -- we over-allocate and find it)
            rkey_len = self._find_rkey_size(rkey_buf)
            rkey = bytes(rkey_buf.raw[:rkey_len])
            self.block_memh[blk.index] = memh
            self.block_rkey[blk.index] = rkey
            self.block_addr[blk.index] = blk.addr
            caps += struct.pack("!QI", blk.addr, rkey_len) + rkey
        return caps

    def _find_rkey_size(self, buf) -> int:
        """The rkey blob's length: query the md attr once and cache."""
        if not hasattr(self, "_rkey_packed_size"):
            # the packed rkey length comes from the md attr; for rc_verbs
            # it is 4-8 bytes. Probe by trying to unpack progressively
            # larger prefixes until uct_rkey_unpack succeeds.
            self._rkey_packed_size = None
            for size in range(1, _RKEY_MAX + 1):
                rkey = ctypes.c_uint32()
                rc = self._u.uct_rkey_unpack(
                    ctypes.addressof(buf), rkey
                )
                if rc == _u._UCS_OK:
                    self._u.uct_rkey_release(rkey)
                    self._rkey_packed_size = size
                    break
                # zero the rkey handle to retry cleanly
                rkey = ctypes.c_uint32()
            if self._rkey_packed_size is None:
                raise RuntimeError("cannot determine the packed rkey size")
        return self._rkey_packed_size

    # ------------------------------------------------------------------ #
    # data path (IO thread only)                                         #
    # ------------------------------------------------------------------ #
    def am_bcopy(self, tag: int, payload: bytes) -> None:
        """Send one small AM message (doorbell / ack / eager small frame):
        the 8-byte tag header travels in the AM header, payload as bcopy
        (UCT copies it into a bounce buffer -- no registration needed).

        This is a blocking-style call: bcopy returns when the payload is
        copied into the transport buffer; completion is tracked by the
        transport's internal flow, no user completion object needed."""
        u = self._u
        # pack the tag into the AM header via a small ctypes buffer that
        # the pack callback copies from
        hdr = struct.pack(_AM_HDR_FMT, tag)

        # UCT bcopy: we provide a pack callback that copies header+payload
        # into the transport-provided buffer
        holder = {"data": hdr + payload, "pos": 0}

        def pack_cb(dest, arg):  # noqa: ANN001
            d = holder["data"]
            ctypes.memmove(dest, d, len(d))
            return len(d)

        pack_closure = _PackCb(pack_cb)
        # keep the closure alive across the call
        self._pack_closures = getattr(self, "_pack_closures", [])
        self._pack_closures.append(pack_closure)
        # uct_ep_am_bcopy is inline: call through the ops struct
        n = _u._ep_am_bcopy(
            self._ep.value,
            _AM_ID,
            ctypes.cast(pack_closure, ctypes.c_void_p).value or 0,
            0,
            0,
        )
        self._pack_closures.pop()
        if n < 0:
            raise RuntimeError(
                f"uct_ep_am_bcopy failed {u.status_name(int(n))}"
            )

    def am_zcopy(self, tag: int, addr: int, size: int, blk_index: int, comp) -> None:
        """Send an eager frame from a registered block (no copy): the
        tag travels in the AM header, the block is the zcopy payload.
        ``comp`` is a _Completion whose callback fires on completion."""
        u = self._u
        hdr_buf = struct.pack(_AM_HDR_FMT, tag)
        iov = _u._Iov()
        iov.buffer = ctypes.c_void_p(addr)
        iov.length = size
        iov.memh = self.block_memh.get(blk_index)
        iov.stride = 0
        iov.count = 1
        hdr = ctypes.create_string_buffer(hdr_buf, len(hdr_buf))
        # uct_ep_am_zcopy is inline: call through the ops struct
        rc = _u._ep_am_zcopy(
            self._ep.value,
            _AM_ID,
            tag,  # header (the tag IS the AM header)
            ctypes.addressof(hdr),
            ctypes.addressof(iov),
            1,
            0,
            ctypes.addressof(comp) if comp else 0,
        )
        if rc < 0 and rc != -1:  # -1 = IN_PROGRESS (ok)
            raise RuntimeError(
                f"uct_ep_am_zcopy failed {u.status_name(rc)}"
            )

    def put_zcopy(
        self, addr: int, size: int, blk_index: int, remote_addr: int, rkey: int, comp
    ) -> None:
        """Large frame: one-sided RDMA WRITE into the peer's published
        slot. ``comp`` fires when the data has landed (RC CQE)."""
        u = self._u
        iov = _u._Iov()
        iov.buffer = ctypes.c_void_p(addr)
        iov.length = size
        iov.memh = self.block_memh.get(blk_index)
        iov.stride = 0
        iov.count = 1
        # uct_ep_put_zcopy is inline: call through the ops struct
        rc = _u._ep_put_zcopy(
            self._ep.value,
            ctypes.addressof(iov),
            1,
            remote_addr,
            rkey,
            ctypes.addressof(comp) if comp else 0,
        )
        if rc < 0 and rc != -1:  # -1 = IN_PROGRESS (ok)
            raise RuntimeError(
                f"uct_ep_put_zcopy failed {u.status_name(rc)}"
            )

    def progress(self) -> int:
        """Drive completions (AM receive callbacks + zcopy completions
        fire inside this call). Returns the number of operations
        advanced -- the same contract as UHC1's link.progress().
        Calls through the struct's ops function pointer (the inline
        uct_iface_progress is not exported from libuct.so)."""
        return int(_u._iface_progress(self._iface.value))

    # ------------------------------------------------------------------ #
    # teardown                                                            #
    # ------------------------------------------------------------------ #
    def close(self) -> None:
        u = self._u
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
        if getattr(self, "_md", None) and self._md.value:
            with contextlib.suppress(Exception):
                u.uct_md_close(self._md)
        self._md = None


# pack callback type for am_bcopy: ssize_t (*)(void *dest, void *arg)
_PackCb = ctypes.CFUNCTYPE(
    ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_void_p
)
