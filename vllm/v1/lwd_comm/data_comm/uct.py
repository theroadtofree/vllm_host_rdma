# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""libuct/libucs ctypes bindings for the LWD host data plane.

UHC3 replaces the UCP wireup kernel with UCT-level connection management:
UCP's random-port wireup is bypassed by opening a ``rc_verbs`` iface and
calling ``uct_ep_connect_to_ep`` with addresses exchanged over our own
data_port TCP handshake -- the same "app owns the exchange channel" model
as CANN hcomm and libfabric. libuct handles the container-specific
libibverbs ABI underneath, so this file binds only UCX's public C API.

Every struct layout, field-mask bit, and function signature below was
verified line-by-line against the UCX source tree (C:\\ucx\\ucx):
  structs      : uct.h / uct_def.h / api/tl.h / ucs/type/cpu_set.h
  call pattern : examples/uct_hello_world.c (two-phase component query,
                 md_config_read -> md_open -> config_release, async ctx)

Inline functions (UCT_INLINE_API -- compiled into the caller, NOT exported
from libuct.so) are replaced by direct calls through the function pointers
they dereference:
  uct_iface_progress* / uct_ep_am_* / uct_ep_put_zcopy -> ops struct
  (offsets computed from uct_iface_ops_t's field order in api/tl.h).
"""

from __future__ import annotations

import ctypes
import os
import socket
import struct
import threading

import regex as re

try:  # normal deployment: the vllm package loggers
    from vllm.logger import init_logger
    from vllm.lwd_logger import lwd_file_logger, lwd_logger

    logger = init_logger(__name__)
except ImportError:  # standalone (walk-test loads this file by path)
    import logging

    logger = logging.getLogger("vllm.v1.lwd_comm.data_comm.uct")
    lwd_file_logger = logger
    lwd_logger = logger

# --------------------------------------------------------------------- #
# library loading (libuct + libucs, same names UCP loads)                #
# --------------------------------------------------------------------- #
_uct: ctypes.CDLL | None
_ucs: ctypes.CDLL | None


def _load(name: str) -> ctypes.CDLL | None:
    for candidate in (name, name + ".0"):
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            continue
    return None


_uct = _load("libuct.so")
_ucs = _load("libucs.so")

# revision marker: logged once at first use so the deployment log proves
# WHICH uct.py revision is actually running on the machine (rev 3 adds
# UCX_NET_DEVICES-aware device selection and serialized one-shot
# discovery; a log without this line means an older file is in place)
_REV = "2026-12-18 rev21 (dp.addr vs device-derived source mismatch watchdog)"

_rev_logged = False


def _log_rev_once() -> None:
    global _rev_logged
    if not _rev_logged:
        _rev_logged = True
        # error level on purpose: the deployment log must prove which
        # revision is running without any log-level tuning
        lwd_file_logger.info("[uct] libuct bindings loaded: %s", _REV)
        negate, entries = _net_devices_entries()
        lwd_file_logger.info(
            "[uct] UCX_NET_DEVICES=%r -> %d entry(ies) %r%s",
            os.environ.get("UCX_NET_DEVICES", ""),
            len(entries),
            entries,
            " (negate)" if negate else "",
        )


def _require_uct() -> ctypes.CDLL:
    if _uct is None:
        raise RuntimeError(
            "libuct.so not found: the UHC3 host data plane requires the "
            "UCX runtime (set LD_LIBRARY_PATH to the UCX install lib "
            "directory, same as the previous UCP-based transport)"
        )
    _log_rev_once()
    return _uct


_UCS_OK = 0
# ucs_status_t (ucs/type/status.h:44-53): UCS_OK=0 and UCS_INPROGRESS=+1
# are POSITIVE-domain successes (operation queued, completion fires in
# progress); failures are negative, starting at -1 = UCS_ERR_NO_MESSAGE.
# rev2-rev9 treated -1 as IN_PROGRESS and rejected +1, so a successfully
# queued am_zcopy raised "failed status-1".
_UCS_INPROGRESS = 1

# --------------------------------------------------------------------- #
# constants (verified against uct.h / uct_def.h)                         #
# --------------------------------------------------------------------- #
# progress enable flags (uct.h): UCP calls
# uct_iface_progress_enable(iface, UCT_PROGRESS_SEND|UCT_PROGRESS_RECV)
# after iface_open -- without this the iface is inert
UCT_PROGRESS_SEND = 1 << 0
UCT_PROGRESS_RECV = 1 << 1

UCT_IFACE_OPEN_MODE_DEVICE = 1 << 0

# uct.h enum uct_iface_params_field
UCT_IFACE_PARAM_FIELD_CPU_MASK = 1 << 0
UCT_IFACE_PARAM_FIELD_OPEN_MODE = 1 << 1
UCT_IFACE_PARAM_FIELD_DEVICE = 1 << 2
UCT_IFACE_PARAM_FIELD_RX_HEADROOM = 1 << 5
UCT_IFACE_PARAM_FIELD_ERR_HANDLER_ARG = 1 << 6
UCT_IFACE_PARAM_FIELD_ERR_HANDLER = 1 << 7

# uct.h enum uct_ep_params_field
UCT_EP_PARAM_FIELD_IFACE = 1 << 0
UCT_EP_PARAM_FIELD_DEV_ADDR = 1 << 2
UCT_EP_PARAM_FIELD_IFACE_ADDR = 1 << 3
UCT_EP_PARAM_FIELD_PATH_INDEX = 1 << 12  # uct.h:979

# uct.h iface capability flags (UCT_RESOURCE_IFACE_CAP)
UCT_IFACE_FLAG_CONNECT_TO_IFACE = 1 << 0
UCT_IFACE_FLAG_CONNECT_TO_EP = 1 << 1
UCT_IFACE_FLAG_PUT_ZCOPY = 1 << 3
UCT_IFACE_FLAG_AM_BCOPY = 1 << 5
UCT_IFACE_FLAG_AM_ZCOPY = 1 << 7
UCT_IFACE_FLAG_ERRHANDLE_PEER_FAILURE = 1 << 10

# thread/async modes
UCS_THREAD_MODE_SERIALIZED = 1
UCS_ASYNC_MODE_THREAD_SPINLOCK = 1  # ucs/config/types.h enum order

# AM id range (uct_def.h:25-26): UCT_AM_ID_BITS=5 -> UCT_AM_ID_MAX=32.
# uct_iface_set_am_handler validates id < UCT_AM_ID_MAX (uct_iface.c:115)
# -- a fabricated "private base 128" fails with "active message id
# out-of-range". We own this iface exclusively (no UCP worker shares it),
# so the highest valid id is the clean choice.
UCT_AM_ID_MAX = 32


def rndv_lanes_hint() -> int:
    """Multi-lane striping width from UCX_MAX_RNDV_LANES (the deployment
    pins it for the UCP path; UCP's alias MAX_RNDV_RAILS defaults to 2,
    but we stay opt-in: unset -> 1, i.e. single-QP put)."""
    try:
        value = int(os.environ.get("UCX_MAX_RNDV_LANES", "1"))
    except ValueError:
        return 1
    return max(1, value)


# stripe split granularity: UCP's MIN_RMA_CHUNK_SIZE default (ucp_context.c
# "Minimum chunk size to split the message sent with RMA protocol on
# multiple rails") -- frames below this times the lane count stay whole
MIN_RMA_CHUNK = 8192

# uct.h enum uct_md_mem_flags: remote put + remote get + local read +
# local write (verbs MRs get full device access by default, ib_md.c:1594;
# this marks the RMA intent explicitly)
UCT_MD_MEM_ACCESS_RMA = 0x360

# ucs_status_t decode (subset, values verified against status.h:44-88)
_STATUS_NAMES = {
    0: "OK",
    1: "IN_PROGRESS",
    -1: "NO_MESSAGE",
    -2: "NO_RESOURCE",
    -3: "IO_ERROR",
    -4: "NO_MEMORY",
    -5: "INVALID_PARAM",
    -6: "UNREACHABLE",
    -7: "INVALID_ADDR",
    -8: "NOT_IMPLEMENTED",
    -9: "MESSAGE_TRUNCATED",
    -12: "NO_ELEM",
    -14: "NO_DEVICE",
    -15: "BUSY",
    -16: "CANCELED",
    -18: "ALREADY_EXISTS",
    -20: "TIMED_OUT",
    -22: "UNSUPPORTED",
    -23: "REJECTED",
    -24: "NOT_CONNECTED",
    -25: "CONNECTION_RESET",
}


def status_name(status: int) -> str:
    return _STATUS_NAMES.get(int(status), f"status-{status}")


# --------------------------------------------------------------------- #
# structures (layouts verified against the UCX headers)                  #
# --------------------------------------------------------------------- #
class _ComponentAttr(ctypes.Structure):
    """uct_component_attr_t (uct.h:245-280): field_mask(u64) + name[16] +
    md_resource_count(u32) + pad + md_resources(ptr) + flags(u64)."""

    _fields_ = [
        ("field_mask", ctypes.c_uint64),
        ("name", ctypes.c_char * 16),  # UCT_COMPONENT_NAME_MAX
        ("md_resource_count", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("md_resources", ctypes.c_void_p),  # uct_md_resource_desc_t[]
        ("flags", ctypes.c_uint64),
    ]


class _MdResourceDesc(ctypes.Structure):
    """uct_md_resource_desc_t: { char md_name[16] }."""

    _fields_ = [
        ("md_name", ctypes.c_char * 16),  # UCT_MD_NAME_MAX
    ]


class _TlResourceDesc(ctypes.Structure):
    """uct_tl_resource_desc_t (uct.h:328-335): tl_name[10] is IMMEDIATELY
    followed by dev_name[32] -- char arrays align to 1, there is NO
    padding between them (dev_name at offset 10, dev_type 4-aligned at
    44, sizeof 52). The rev2-rev4 binding inserted a phantom 6-byte pad,
    so dev_name read as the real name minus its first 6 chars
    ('rocep131s0f1:1' -> '31s0f1:1') and the array stride was 56 instead
    of 52, garbling every entry after the first. That truncated name is
    exactly the '31s0f0:1: failed to find port' on the edge: it never
    matched the md's real device name at uct_iface_open."""

    _fields_ = [
        ("tl_name", ctypes.c_char * 10),  # UCT_TL_NAME_MAX
        ("dev_name", ctypes.c_char * 32),  # UCT_DEVICE_NAME_MAX, offset 10
        ("dev_type", ctypes.c_int),  # offset 44 (auto 4-alignment)
        ("sys_device", ctypes.c_int),  # offset 48
    ]


class _CpuSet(ctypes.Structure):
    """ucs_cpu_set_t (ucs/type/cpu_set.h): unsigned long[16] = 128 bytes
    (1024 CPUs)."""

    _fields_ = [("_bits", ctypes.c_uint64 * 16)]


class _IfaceParams(ctypes.Structure):
    """uct_iface_params_t (uct.h:1208+). The mode union is the size of its
    sockaddr branch (ucs_sock_addr_t 16 + conn_request_arg 8 +
    conn_request_cb 8 + cb_flags 4 padded to 8 = 40 bytes), so stats_root
    lands at 184 -- NOT sequentially after the 16-byte device branch."""

    _fields_ = [
        ("field_mask", ctypes.c_uint64),  # 0
        ("cpu_mask", _CpuSet),  # 8 (128 bytes)
        ("open_mode", ctypes.c_uint64),  # 136
        ("tl_name", ctypes.c_char_p),  # 144 mode.device.tl_name
        ("dev_name", ctypes.c_char_p),  # 152 mode.device.dev_name
        ("_mode_tail", ctypes.c_uint8 * 24),  # 160..184 rest of union
        ("stats_root", ctypes.c_void_p),  # 184
        ("rx_headroom", ctypes.c_size_t),  # 192
        ("err_handler_arg", ctypes.c_void_p),  # 200
        ("err_handler", ctypes.c_void_p),  # 208
        ("err_handler_flags", ctypes.c_uint32),  # 216
        ("_pad0", ctypes.c_uint32),  # 220
        ("eager_arg", ctypes.c_void_p),  # 224
        ("eager_cb", ctypes.c_void_p),  # 232
        ("rndv_arg", ctypes.c_void_p),  # 240
        ("rndv_cb", ctypes.c_void_p),  # 248
        ("async_event_arg", ctypes.c_void_p),  # 256
        ("async_event_cb", ctypes.c_void_p),  # 264
        ("keepalive_interval", ctypes.c_int64),  # 272
        ("am_alignment", ctypes.c_size_t),  # 280
        ("am_align_offset", ctypes.c_size_t),  # 288
        ("features", ctypes.c_uint64),  # 296
    ]


class _EpParams(ctypes.Structure):
    """uct_ep_params_t (uct.h, flat -- no union): the fields we set are
    field_mask/iface/dev_addr/iface_addr (offsets 0/8/24/32)."""

    _fields_ = [
        ("field_mask", ctypes.c_uint64),  # 0
        ("iface", ctypes.c_void_p),  # 8
        ("user_data", ctypes.c_void_p),  # 16
        ("dev_addr", ctypes.c_void_p),  # 24
        ("iface_addr", ctypes.c_void_p),  # 32
        ("sockaddr", ctypes.c_void_p),  # 40
        ("sockaddr_cb_flags", ctypes.c_uint32),  # 48
        ("_pad", ctypes.c_uint32),  # 52
        ("sockaddr_pack_cb", ctypes.c_void_p),  # 56
        ("cm", ctypes.c_void_p),  # 64
        ("conn_request", ctypes.c_void_p),  # 72
        ("sockaddr_cb_client", ctypes.c_void_p),  # 80
        ("sockaddr_cb_server", ctypes.c_void_p),  # 88
        ("disconnect_cb", ctypes.c_void_p),  # 96
        ("path_index", ctypes.c_uint32),  # 104
        ("_pad2", ctypes.c_uint32),  # 108
    ]


class _IfaceAttrCap(ctypes.Structure):
    """uct_iface_attr_t.cap (uct.h:1069+): put(7) + get(7) + am(8) +
    tag.recv(4) + tag.eager(4) + tag.rndv(3) + atomic32(2) + atomic64(2) +
    flags + event_flags = 312 bytes."""

    _fields_ = [
        # put: 0..56
        ("put_max_short", ctypes.c_size_t),
        ("put_max_bcopy", ctypes.c_size_t),
        ("put_min_zcopy", ctypes.c_size_t),
        ("put_max_zcopy", ctypes.c_size_t),
        ("put_opt_zcopy_align", ctypes.c_size_t),
        ("put_align_mtu", ctypes.c_size_t),
        ("put_max_iov", ctypes.c_size_t),
        # get: 56..112
        ("get_max_short", ctypes.c_size_t),
        ("get_max_bcopy", ctypes.c_size_t),
        ("get_min_zcopy", ctypes.c_size_t),
        ("get_max_zcopy", ctypes.c_size_t),
        ("get_opt_zcopy_align", ctypes.c_size_t),
        ("get_align_mtu", ctypes.c_size_t),
        ("get_max_iov", ctypes.c_size_t),
        # am: 112..176
        ("am_max_short", ctypes.c_size_t),
        ("am_max_bcopy", ctypes.c_size_t),
        ("am_min_zcopy", ctypes.c_size_t),
        ("am_max_zcopy", ctypes.c_size_t),
        ("am_opt_zcopy_align", ctypes.c_size_t),
        ("am_align_mtu", ctypes.c_size_t),
        ("am_max_hdr", ctypes.c_size_t),
        ("am_max_iov", ctypes.c_size_t),
        # tag.recv: 176..208
        ("tag_recv_min_recv", ctypes.c_size_t),
        ("tag_recv_max_zcopy", ctypes.c_size_t),
        ("tag_recv_max_iov", ctypes.c_size_t),
        ("tag_recv_max_outstanding", ctypes.c_size_t),
        # tag.eager: 208..240
        ("tag_eager_max_short", ctypes.c_size_t),
        ("tag_eager_max_bcopy", ctypes.c_size_t),
        ("tag_eager_max_zcopy", ctypes.c_size_t),
        ("tag_eager_max_iov", ctypes.c_size_t),
        # tag.rndv: 240..264
        ("tag_rndv_max_zcopy", ctypes.c_size_t),
        ("tag_rndv_max_hdr", ctypes.c_size_t),
        ("tag_rndv_max_iov", ctypes.c_size_t),
        # atomics: 264..296
        ("atomic32_op_flags", ctypes.c_uint64),
        ("atomic32_fop_flags", ctypes.c_uint64),
        ("atomic64_op_flags", ctypes.c_uint64),
        ("atomic64_fop_flags", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),  # 296
        ("event_flags", ctypes.c_uint64),  # 304
    ]


class _IfaceAttr(ctypes.Structure):
    """uct_iface_attr_t: cap(312) + the three address lengths we read
    (312/320/328) + the remaining members laid out in order."""

    _fields_ = [
        ("cap", _IfaceAttrCap),
        ("device_addr_len", ctypes.c_size_t),  # 312
        ("iface_addr_len", ctypes.c_size_t),  # 320
        ("ep_addr_len", ctypes.c_size_t),  # 328
        ("max_conn_priv", ctypes.c_size_t),  # 336
        ("listen_sockaddr", ctypes.c_uint8 * 128),  # 344 sockaddr_storage
        ("overhead", ctypes.c_double),  # 472
        ("bandwidth", ctypes.c_double * 2),  # 480
        ("latency", ctypes.c_double * 2),  # 496
        ("priority", ctypes.c_uint8),  # 512
        ("_pad", ctypes.c_uint8 * 7),
        ("max_num_eps", ctypes.c_size_t),  # 520
        ("dev_num_paths", ctypes.c_uint32),  # 528
        ("ctl_device", ctypes.c_int32),  # 532
    ]


class _MdAttr(ctypes.Structure):
    """uct_md_attr_t (uct.h:1579+): cap(56) + reg_cost(16) +
    component_name[16] + rkey_packed_size + local_cpus(128)."""

    _fields_ = [
        ("max_alloc", ctypes.c_uint64),
        ("max_reg", ctypes.c_size_t),
        ("flags", ctypes.c_uint64),
        ("reg_mem_types", ctypes.c_uint64),
        ("detect_mem_types", ctypes.c_uint64),
        ("alloc_mem_types", ctypes.c_uint64),
        ("access_mem_types", ctypes.c_uint64),
        ("reg_cost", ctypes.c_double * 2),  # ucs_linear_func_t
        ("component_name", ctypes.c_char * 16),
        ("rkey_packed_size", ctypes.c_size_t),
        ("local_cpus", _CpuSet),
    ]


class _RkeyBundle(ctypes.Structure):
    """uct_rkey_bundle_t: { uct_rkey_t rkey (uintptr_t, 8 bytes);
    void *handle; void *type; }. The rkey value is what put_zcopy takes;
    the bundle must stay alive (and be released) for the rkey to stay
    valid."""

    _fields_ = [
        ("rkey", ctypes.c_uint64),
        ("handle", ctypes.c_void_p),
        ("type", ctypes.c_void_p),
    ]


class _Iov(ctypes.Structure):
    """uct_iov_t (uct_def.h): buffer/length/memh/stride/count."""

    _fields_ = [
        ("buffer", ctypes.c_void_p),
        ("length", ctypes.c_size_t),
        ("memh", ctypes.c_void_p),
        ("stride", ctypes.c_size_t),
        ("count", ctypes.c_uint),
    ]


class _Completion(ctypes.Structure):
    """uct_completion_t (uct.h:1773): { func FIRST, then count, status }.
    Set count=1 and status=0 before posting; UCT decrements count inside
    progress and invokes func(self) when it reaches 0. The struct must
    stay alive until the callback fires."""

    _fields_ = [
        ("func", ctypes.c_void_p),  # uct_completion_callback_t
        ("count", ctypes.c_int),
        ("status", ctypes.c_int),
    ]


# callback prototypes (held at module level to prevent GC)
_AmCallback = ctypes.CFUNCTYPE(
    ctypes.c_int,  # ucs_status_t
    ctypes.c_void_p,  # arg
    ctypes.c_void_p,  # data
    ctypes.c_size_t,  # length
    ctypes.c_uint,  # flags
)  # uct_am_callback_t
_CompletionCb = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,  # uct_completion_t*
)  # uct_completion_callback_t
_ErrHandler = ctypes.CFUNCTYPE(
    ctypes.c_int,  # ucs_status_t return
    ctypes.c_void_p,  # arg
    ctypes.c_void_p,  # ep
    ctypes.c_int,  # ucs_status_t error
)  # uct_error_handler_t
_PackCb = ctypes.CFUNCTYPE(
    ctypes.c_size_t,  # size_t -- NOT ssize_t (uct_def.h:603)
    ctypes.c_void_p,  # dest
    ctypes.c_void_p,  # arg
)  # uct_pack_callback_t


# --------------------------------------------------------------------- #
# function bindings                                                       #
# --------------------------------------------------------------------- #
def _bind_uct() -> None:
    u = _uct
    if u is None:
        return
    # component discovery
    u.uct_query_components.argtypes = [
        ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    u.uct_query_components.restype = ctypes.c_int
    u.uct_release_component_list.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    u.uct_component_query.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ComponentAttr),
    ]
    u.uct_component_query.restype = ctypes.c_int
    # md
    u.uct_md_config_read.argtypes = [
        ctypes.c_void_p,  # component
        ctypes.c_char_p,  # env_prefix
        ctypes.c_char_p,  # filename
        ctypes.POINTER(ctypes.c_void_p),
    ]
    u.uct_md_config_read.restype = ctypes.c_int
    u.uct_md_open.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    u.uct_md_open.restype = ctypes.c_int
    u.uct_md_close.argtypes = [ctypes.c_void_p]
    u.uct_md_close.restype = None
    u.uct_md_query.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_MdAttr),
    ]
    u.uct_md_query.restype = ctypes.c_int
    u.uct_md_query_tl_resources.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(_TlResourceDesc)),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    u.uct_md_query_tl_resources.restype = ctypes.c_int
    u.uct_release_tl_resource_list.argtypes = [ctypes.POINTER(_TlResourceDesc)]
    u.uct_release_tl_resource_list.restype = None
    # worker
    u.uct_worker_create.argtypes = [
        ctypes.c_void_p,  # ucs_async_context_t* -- MUST be non-NULL
        ctypes.c_int,  # thread mode
        ctypes.POINTER(ctypes.c_void_p),
    ]
    u.uct_worker_create.restype = ctypes.c_int
    u.uct_worker_destroy.argtypes = [ctypes.c_void_p]
    u.uct_worker_destroy.restype = None
    # iface config (uct_md_iface_config_read is the real symbol; see
    # uct_hello_world.c -- there is no uct_iface_config_read export)
    u.uct_md_iface_config_read.argtypes = [
        ctypes.c_void_p,  # md
        ctypes.c_char_p,  # tl_name
        ctypes.c_char_p,  # env_prefix
        ctypes.c_char_p,  # filename
        ctypes.POINTER(ctypes.c_void_p),
    ]
    u.uct_md_iface_config_read.restype = ctypes.c_int
    u.uct_config_release.argtypes = [ctypes.c_void_p]
    u.uct_config_release.restype = None
    u.uct_config_modify.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    u.uct_config_modify.restype = ctypes.c_int
    u.uct_iface_open.argtypes = [
        ctypes.c_void_p,  # md
        ctypes.c_void_p,  # worker
        ctypes.POINTER(_IfaceParams),
        ctypes.c_void_p,  # iface_config
        ctypes.POINTER(ctypes.c_void_p),
    ]
    u.uct_iface_open.restype = ctypes.c_int
    u.uct_iface_close.argtypes = [ctypes.c_void_p]
    u.uct_iface_close.restype = None
    u.uct_iface_query.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_IfaceAttr),
    ]
    u.uct_iface_query.restype = ctypes.c_int
    u.uct_iface_get_address.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    u.uct_iface_get_address.restype = ctypes.c_int
    u.uct_iface_get_device_address.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    u.uct_iface_get_device_address.restype = ctypes.c_int
    # NOTE: uct_iface_progress / progress_enable are UCT_INLINE_API (not
    # exported) -- called through the ops struct (see below)
    u.uct_iface_set_am_handler.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint8,
        _AmCallback,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    u.uct_iface_set_am_handler.restype = ctypes.c_int
    # ep
    u.uct_ep_create.argtypes = [
        ctypes.POINTER(_EpParams),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    u.uct_ep_create.restype = ctypes.c_int
    u.uct_ep_destroy.argtypes = [ctypes.c_void_p]
    u.uct_ep_destroy.restype = None
    u.uct_ep_get_address.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    u.uct_ep_get_address.restype = ctypes.c_int
    u.uct_ep_connect_to_ep.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,  # dev_addr
        ctypes.c_void_p,  # ep_addr
    ]
    u.uct_ep_connect_to_ep.restype = ctypes.c_int
    # memory
    u.uct_md_mem_reg.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    u.uct_md_mem_reg.restype = ctypes.c_int
    u.uct_md_mem_dereg.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    u.uct_md_mem_dereg.restype = ctypes.c_int
    u.uct_md_mkey_pack.argtypes = [
        ctypes.c_void_p,  # md
        ctypes.c_void_p,  # memh
        ctypes.c_void_p,  # rkey_buffer (size from md_attr.rkey_packed_size)
    ]
    u.uct_md_mkey_pack.restype = ctypes.c_int
    # rkey: both take the COMPONENT handle (uct.h:2784/2825)
    u.uct_rkey_unpack.argtypes = [
        ctypes.c_void_p,  # component
        ctypes.c_void_p,  # packed rkey buffer
        ctypes.POINTER(_RkeyBundle),
    ]
    u.uct_rkey_unpack.restype = ctypes.c_int
    u.uct_rkey_release.argtypes = [
        ctypes.c_void_p,  # component
        ctypes.POINTER(_RkeyBundle),
    ]
    u.uct_rkey_release.restype = ctypes.c_int


def _bind_ucs() -> None:
    if _ucs is None:
        return
    _ucs.ucs_async_context_create.argtypes = [
        ctypes.c_int,  # ucs_async_mode_t
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _ucs.ucs_async_context_create.restype = ctypes.c_int
    _ucs.ucs_async_context_destroy.argtypes = [ctypes.c_void_p]
    _ucs.ucs_async_context_destroy.restype = None


_bind_uct()
_bind_ucs()


# --------------------------------------------------------------------- #
# async context (required by uct_worker_create: "Must not be NULL")      #
# --------------------------------------------------------------------- #
def async_context_create() -> ctypes.c_void_p:
    """Create the async context every UCT worker needs (uct.h:1982 says
    the worker's async arg must not be NULL; uct_worker.c:56 returns
    UCS_ERR_INVALID_PARAM otherwise). UCS_ASYNC_MODE_THREAD_SPINLOCK is
    what uct_hello_world.c uses."""
    if _ucs is None:
        raise RuntimeError("libucs.so not found (needed for the UCT worker)")
    ctx = ctypes.c_void_p()
    rc = _ucs.ucs_async_context_create(
        UCS_ASYNC_MODE_THREAD_SPINLOCK, ctypes.byref(ctx)
    )
    if rc != _UCS_OK or not ctx.value:
        raise RuntimeError(f"ucs_async_context_create failed {status_name(rc)}")
    return ctx


def async_context_destroy(ctx: ctypes.c_void_p) -> None:
    if _ucs is not None and ctx is not None and ctx.value:
        _ucs.ucs_async_context_destroy(ctx)


# --------------------------------------------------------------------- #
# inline-function replacements (direct ops-struct access)                #
# --------------------------------------------------------------------- #
# uct_iface_t (api/tl.h): { uct_iface_ops_t ops; } -- the ops table is
# inline at offset 0. uct_ep_t (api/tl.h): { uct_iface_h iface; } -- the
# iface pointer is the ep's only member, at offset 0.
#
# uct_iface_ops_t field order (api/tl.h:296-375), 8 bytes per pointer:
#   [2]  ep_put_zcopy          -> ops + 16
#   [8]  ep_am_bcopy           -> ops + 64
#   [9]  ep_am_zcopy           -> ops + 72
#   [40] iface_progress_enable -> ops + 320
#   [42] iface_progress        -> ops + 336
_ProgressEnableFn = ctypes.CFUNCTYPE(
    ctypes.c_int,  # ucs_status_t
    ctypes.c_void_p,  # iface
    ctypes.c_uint,  # flags
)
_ProgressFn = ctypes.CFUNCTYPE(
    ctypes.c_uint,  # number of ops progressed
    ctypes.c_void_p,  # iface
)
# ep_put_zcopy: (ep, iov*, iovcnt, remote_addr u64, rkey u64, comp*)
_PutZcopyFn = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_uint64,
    ctypes.c_uint64,  # uct_rkey_t = uintptr_t
    ctypes.c_void_p,
)
# ep_am_bcopy: (ep, id u8, pack_cb, arg, flags) -> ssize_t
_AmBcopyFn = ctypes.CFUNCTYPE(
    ctypes.c_ssize_t,
    ctypes.c_void_p,
    ctypes.c_uint8,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint,
)
# ep_am_zcopy: (ep, id u8, header ptr, header_len u32, iov*, iovcnt,
#               flags, comp*) -> ucs_status_t   (api/tl.h:88-95 -- there
# is NO u64 immediate header; the header is a buffer + length)
_AmZcopyFn = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_uint8,
    ctypes.c_void_p,
    ctypes.c_uint,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_uint,
    ctypes.c_void_p,
)

_IFACE_PROGRESS_ENABLE_OFF = 320
_IFACE_PROGRESS_OFF = 336
_OPS_PUT_ZCOPY_OFF = 16
_OPS_AM_BCOPY_OFF = 64
_OPS_AM_ZCOPY_OFF = 72


def _iface_progress_enable(iface: int, flags: int) -> int:
    ptr = ctypes.c_void_p.from_address(iface + _IFACE_PROGRESS_ENABLE_OFF).value
    fn = _ProgressEnableFn(ptr)
    return fn(ctypes.c_void_p(iface), flags)


def _iface_progress(iface: int) -> int:
    ptr = ctypes.c_void_p.from_address(iface + _IFACE_PROGRESS_OFF).value
    fn = _ProgressFn(ptr)
    return fn(ctypes.c_void_p(iface))


def _ep_put_zcopy(
    ep: int, iov: int, iovcnt: int, remote_addr: int, rkey: int, comp: int
) -> int:
    iface = ctypes.c_void_p.from_address(ep).value
    ptr = ctypes.c_void_p.from_address(iface + _OPS_PUT_ZCOPY_OFF).value
    fn = _PutZcopyFn(ptr)
    return fn(
        ctypes.c_void_p(ep),
        ctypes.c_void_p(iov),
        iovcnt,
        remote_addr,
        rkey,
        ctypes.c_void_p(comp),
    )


def _ep_am_bcopy(ep: int, am_id: int, pack_cb: int, arg: int, flags: int) -> int:
    iface = ctypes.c_void_p.from_address(ep).value
    ptr = ctypes.c_void_p.from_address(iface + _OPS_AM_BCOPY_OFF).value
    fn = _AmBcopyFn(ptr)
    return fn(
        ctypes.c_void_p(ep),
        am_id,
        ctypes.c_void_p(pack_cb),
        ctypes.c_void_p(arg),
        flags,
    )


def _ep_am_zcopy(
    ep: int,
    am_id: int,
    header: int,
    header_len: int,
    iov: int,
    iovcnt: int,
    flags: int,
    comp: int,
) -> int:
    iface = ctypes.c_void_p.from_address(ep).value
    ptr = ctypes.c_void_p.from_address(iface + _OPS_AM_ZCOPY_OFF).value
    fn = _AmZcopyFn(ptr)
    return fn(
        ctypes.c_void_p(ep),
        am_id,
        ctypes.c_void_p(header),
        header_len,
        ctypes.c_void_p(iov),
        iovcnt,
        flags,
        ctypes.c_void_p(comp),
    )


# --------------------------------------------------------------------- #
# resource discovery (mirrors uct_hello_world.c's walk)                  #
# --------------------------------------------------------------------- #
_COMPONENT_ATTR_FIELD_NAME = 1 << 0
_COMPONENT_ATTR_FIELD_MD_COUNT = 1 << 1
_COMPONENT_ATTR_FIELD_MD_RESOURCES = 1 << 2


# --------------------------------------------------------------------- #
# discovery serialization + cache                                        #
# --------------------------------------------------------------------- #
# uct_component_query -> verbs query_md_resources -> ibv_get_device_list.
# In normal UCX usage the component query runs ONCE, single-threaded, at
# context init. The channel warm-up constructs several links at once and
# every one of them walked the whole component -> md -> tl tree from its
# own thread, driving concurrent ibv_get_device_list calls inside the
# vendor libibverbs -- that raced and produced garbage source pointers
# for the phase-2 memcpy (the uct_component.c:114 segfault that survived
# the two-phase fix). The lock serializes the walk; the cache makes it
# run exactly once per process (resources are static, and one shared md
# is precisely the UCP model: one md per component, many ifaces).
_DISCOVER_LOCK = threading.Lock()
_DISCOVER_CACHE: dict[tuple[str, str], dict] = {}


_NET_DEV_RANGE_RE = re.compile(r"^([^\[\]]*)\[([0-9]+)-([0-9]+)\]([^\[\]]*)$")


def _net_devices_entries() -> tuple[bool, list[str]]:
    """UCX_NET_DEVICES parsed with UCP's semantics (ucp_context.c:643
    ucp_config_table / :1091 ucp_is_resource_in_device_list): an
    allow-list -- order not meaningful, every entry is checked against
    every resource, "^" negates, "all" allows everything, and
    "mlx5_[0-3]:1"-style ranges expand (UCS WITH_RANGES regex,
    parser.c:846). Deliberate deviation from UCP: entries are stripped
    -- UCP's parser (strsep + strcmp) does NOT trim, so
    "mlx5_1:1, enp195s0f1np1" silently disables the second entry there.

    Returns (negate, entries); (False, []) means "no hint / allow all"."""
    value = os.environ.get("UCX_NET_DEVICES", "")
    if not value:
        return False, []
    negate = value.startswith("^")
    if negate:
        value = value[1:]
    entries: list[str] = []
    for raw in value.split(","):
        entry = raw.strip()
        if not entry:
            continue
        if entry == "all":
            return False, []
        m = _NET_DEV_RANGE_RE.match(entry)
        if m:
            entries += [f"{m[1]}{j}{m[4]}" for j in range(int(m[2]), int(m[3]) + 1)]
        else:
            entries.append(entry)
    return negate, entries


def _entry_hits(resource_dev: str, entries: list[str]) -> int | None:
    """Index of the first UCX_NET_DEVICES entry matching the resource,
    UCP-style: entry == resource full name ("mlx5_1:1") or entry ==
    resource basename ("mlx5_1" hits "mlx5_1:1" AND "mlx5_1:2").
    Netdev entries ("enp195s0f1np1") hit nothing -- exactly like UCP,
    where they select the socket/CM transports this data plane never
    opens."""
    base = resource_dev.partition(":")[0]
    for i, entry in enumerate(entries):
        if entry in (resource_dev, base):
            return i
    return None


def _dev_matches(resource_dev: str, want: str) -> bool:
    """Match a resource dev_name ("dev" or "dev:port") against a wanted
    "dev" or "dev:port" (port only compared when both sides carry one)."""
    if resource_dev == want:
        return True
    r_dev, _, r_port = resource_dev.partition(":")
    w_dev, _, w_port = want.partition(":")
    if r_dev != w_dev:
        return False
    return not w_port or not r_port or r_port == w_port


# --------------------------------------------------------------------- #
# Source-IP derivation for the handshake TCP (source-policy routing)    #
# --------------------------------------------------------------------- #
# The handshake TCP connects unbound, so the kernel resolves the route
# with an unspecified source: a "from <ip>" rule (ip rule) never matches
# and the lookup lands on main's default route -- the handshake exits
# the wrong NIC while the RDMA data plane (whose GID/neighbor lookups
# carry the device's own source IP) rides the custom table. Binding the
# socket to the selected device's source IP makes the connect lookup
# carry that address, so one device choice (UCX_NET_DEVICES / dev_name)
# drives the egress of BOTH planes.

# Linux SIOCGIFADDR (asm-generic/sockios.h): uniform on x86/arm/aarch64;
# alpha/mips/ppc/sparc use different values, non-Linux POSIX (macOS/BSD)
# too -- every mismatch fails the ioctl and degrades to None.
_SIOCGIFADDR = 0x8915
_IFNAMSIZ = 16  # Linux interface-name limit including NUL
_SIN_ADDR_OFF = 20  # ifr_name[16] + sin_family(2) + sin_port(2)

# uct_ib_address_t wire constants (vendored UCX 1.22, ib_device.h:115-153
# / ib_iface.c:433-446): [flags(1B)][selected GID(16B)][optional tail].
# NOT a stable ABI -- re-verify against the vendored tree on a UCX
# upgrade (this layout doubles as the UHC3 handshake wire format, so a
# mismatch breaks the link loudly, not silently).
_IB_ADDR_FLAG_LINK_LAYER_ETH = 0x08  # UCS_BIT(3)
_IB_ADDR_HDR_LEN = 1  # the flags byte
_GID_LEN = 16
# ::ffff:0:0/96 -- the RFC 4291 IPv4-mapped prefix.
_V4_MAPPED_PREFIX = bytes(10) + b"\xff\xff"


def _ifaddr_ipv4(if_name: str) -> str | None:
    """First IPv4 address of a netdev (SIOCGIFADDR ioctl); None on any
    failure (no IPv4 on the interface, non-Linux platform)."""
    try:
        import fcntl  # POSIX-only: lazy so the module imports anywhere
    except ImportError:
        return None
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            packed = fcntl.ioctl(
                s.fileno(),
                _SIOCGIFADDR,
                struct.pack("256s", if_name[: _IFNAMSIZ - 1].encode()),
            )
        finally:
            s.close()
        return socket.inet_ntoa(packed[_SIN_ADDR_OFF : _SIN_ADDR_OFF + 4])
    except OSError:
        return None


def _dev_to_bind_ip(dev_name: str) -> str | None:
    """RDMA resource name ("dev" or "dev:port") -> the source IPv4 the
    device's RDMA traffic uses, by the same sysfs chain UCX itself walks
    (ib_device.h UCT_IB_DEVICE_SYSFS_GID_NDEV_FMT): each GID's ndevs file
    names the netdev behind that GID (a bond's GID names the bond
    device), and that netdev's IPv4 is the address the QP GRH carries.
    Binding the handshake TCP to it keeps TCP and RDMA on the same
    egress under source-based policy routing. None = nothing derivable
    (bare IB device, unreadable sysfs, no IPv4): the caller skips the
    bind and keeps kernel routing.
    """
    base, _, port = dev_name.partition(":")
    ndev_dir = f"/sys/class/infiniband/{base}/ports/{port or '1'}/gid_attrs/ndevs"
    try:
        gids = sorted((g for g in os.listdir(ndev_dir) if g.isdigit()), key=int)
    except OSError:
        return None
    for gid in gids:
        try:
            with open(f"{ndev_dir}/{gid}", encoding="ascii", errors="replace") as f:
                ndev = f.read().strip()
        except OSError:
            continue
        if ndev:
            ip = _ifaddr_ipv4(ndev)
            if ip:
                return ip
    return None


def _dev_addr_ipv4(dev_addr: bytes) -> str | None:
    """UCT device-address bytes -> the source IPv4 UCX actually selected.

    The bytes are uct_iface_get_device_address output -- uct_ib_address_t
    (ib_device.h:138, packed by ib_iface.c:433): [flags(1B)][selected GID
    (16B)][optional path_mtu/gid_index/pkey]. flags bit3 = Ethernet link
    layer, bit4 = RoCE IPv6; the GID is the one uct_ib_device_select_gid
    picked for this iface, so a v4-mapped GID's low 32 bits ARE the RDMA
    source -- byte-exact on multi-IP netdevs too, unlike the sysfs
    first-IPv4 derivation. None = nothing derivable (IB link layer,
    IPv6/link-local GID, short buffer): the caller falls back to sysfs.
    """
    hdr = _IB_ADDR_HDR_LEN
    if len(dev_addr) < hdr + _GID_LEN or not (
        dev_addr[0] & _IB_ADDR_FLAG_LINK_LAYER_ETH
    ):
        return None
    gid = dev_addr[hdr : hdr + _GID_LEN]
    if not gid.startswith(_V4_MAPPED_PREFIX):
        return None  # not IPv4-mapped (link-local fe80::, IB, real IPv6)
    return ".".join(str(b) for b in gid[len(_V4_MAPPED_PREFIX) :])


# Warned (bind_ip, dp_addr) pairs: links rebuild on reconnect and the
# mismatch would re-print on every rebuild otherwise. Plain set: the
# idempotent add is GIL-atomic, and a duplicate warning is harmless.
_SOURCE_MISMATCH_WARNED: set[tuple[str, str]] = set()


def warn_source_mismatch(bind_ip: str, dp_addr: str, dev_name: str) -> None:
    """Mismatch watchdog: the device-derived handshake source vs the yaml
    ``edges.dp[].addr``.

    In the typical deployment they are the same address, so a mismatch
    means source-policy routing keyed on the yaml address (ip rule from
    <dp.addr>) will not match the real egress -- a silent misroute.

    Logged at WARNING through the STANDARD vllm logger (VLLM_LOGGING_
    LEVEL, default INFO shows it), NOT through lwd_logger: that channel
    is a debug knob whose default level is disable, which would swallow
    the warning in every default deployment. Logged once per (bind_ip,
    dp_addr) pair (links rebuild on reconnect); an empty dp_addr (unset
    -- embedded callers, older daemons) skips the check.
    """
    if not dp_addr or bind_ip == dp_addr:
        return
    key = (bind_ip, dp_addr)
    if key in _SOURCE_MISMATCH_WARNED:
        return
    _SOURCE_MISMATCH_WARNED.add(key)
    logger.warning(
        "[LWD] data-plane handshake source %s (derived from device %r) "
        "differs from edges.dp[].addr %r: source-policy routing keyed on "
        "the yaml address will not match the actual egress -- align them, "
        "or pin the source explicitly (bind_host / UCX_NET_DEVICES).",
        bind_ip,
        dev_name,
        dp_addr,
    )


def uct_find_resource(dev_name: str, tl_name: str) -> dict:
    """Walk components -> MDs -> transport resources to find the
    (component, md, tl_resource) matching dev_name/tl_name.

    Two-phase component query exactly as uct_hello_world.c:329-337 does
    it: first MD_RESOURCE_COUNT alone (the array is not yet allocated),
    then allocate md_resource_count entries and query again with
    MD_RESOURCES -- passing MD_RESOURCES with a NULL array makes
    uct_component_query memcpy to NULL.

    Selection when dev_name is empty: UCX_NET_DEVICES parsed with UCP's
    allow-list semantics (order not meaningful, every entry checked
    against every resource's full name and basename, "^" negates,
    "mlx5_[0-3]:1" ranges expand); the winner is the resource hit by the
    earliest-matching entry (enumeration order breaks ties), and a hint
    that matches NOTHING is a hard error -- never a silent fallback to
    the first device (the 1210 edge incident: bus-order fallback landed
    on an IP-less NIC). The result is cached
    and serialized (see _DISCOVER_LOCK): concurrent callers get the SAME
    open md ("md_shared": True -- do not close it from the link).

    Returns {component, md, tl_name, dev_name, rkey_packed_size,
    md_shared}.
    """
    key = (dev_name, tl_name)
    with _DISCOVER_LOCK:
        cached = _DISCOVER_CACHE.get(key)
        if cached is not None:
            return cached
        result = _uct_find_resource_unlocked(dev_name, tl_name)
        _DISCOVER_CACHE[key] = result
        return result


def _uct_find_resource_unlocked(dev_name: str, tl_name: str) -> dict:
    auto = not dev_name
    negate, entries = _net_devices_entries()
    if auto:
        lwd_file_logger.info(
            "[uct][discover] dev_name not configured: filtering %d "
            "UCX_NET_DEVICES entry(ies) %r (UCP allow-list semantics, "
            "order not meaningful)",
            len(entries),
            entries,
        )
    else:
        lwd_file_logger.info(
            "[uct][discover] dev_name configured: %r",
            dev_name,
        )
    u = _require_uct()
    _log_rev_once()
    components = ctypes.POINTER(ctypes.c_void_p)()
    n_components = ctypes.c_uint32(0)
    rc = u.uct_query_components(ctypes.byref(components), ctypes.byref(n_components))
    if rc != _UCS_OK or not components or n_components.value <= 0:
        raise RuntimeError("uct_query_components returned no components")
    lwd_file_logger.info(
        "[uct][discover] uct_query_components: %d component(s)",
        n_components.value,
    )
    available: list[str] = []
    # every tl-matching resource, each carrying its OPEN md; the winner is
    # picked after the walk (prefer the wanted device, else the first)
    candidates: list[dict] = []
    try:
        for ci in range(n_components.value):
            comp = components[ci]
            # phase 1: count only (never the MD_RESOURCES bit here -- the
            # array does not exist yet, and uct_component.c:114 would
            # memcpy to NULL)
            attr = _ComponentAttr()
            attr.field_mask = (
                _COMPONENT_ATTR_FIELD_NAME | _COMPONENT_ATTR_FIELD_MD_COUNT
            )
            rc1 = u.uct_component_query(comp, ctypes.byref(attr))
            if rc1 != _UCS_OK:
                # name is only filled when query_md_resources succeeds,
                # so decode whatever is there (may be empty)
                lwd_logger.warning(
                    "[uct][discover] component[%d] phase1 (NAME|COUNT) "
                    "query failed: %s (partial name %r)",
                    ci,
                    status_name(rc1),
                    attr.name.decode(errors="replace"),
                )
                continue
            count = attr.md_resource_count
            if count == 0:
                lwd_file_logger.info(
                    "[uct][discover] component[%d] %s: 0 md resources",
                    ci,
                    attr.name.decode(errors="replace"),
                )
                continue
            comp_name = attr.name.decode(errors="replace")
            lwd_file_logger.info(
                "[uct][discover] component[%d] %s: %d md resource(s)",
                ci,
                comp_name,
                count,
            )
            # phase 2: allocate the array (+8 slack entries against a
            # resource-count change between the two calls), then query
            # with MD_RESOURCES
            md_array = (_MdResourceDesc * (count + 8))()
            attr.md_resources = ctypes.cast(md_array, ctypes.c_void_p)
            attr.field_mask = (
                _COMPONENT_ATTR_FIELD_MD_COUNT | _COMPONENT_ATTR_FIELD_MD_RESOURCES
            )
            rc = u.uct_component_query(comp, ctypes.byref(attr))
            if rc != _UCS_OK:
                lwd_logger.warning(
                    "[uct][discover] component[%d] %s phase2 query failed: %s",
                    ci,
                    comp_name,
                    status_name(rc),
                )
                continue
            if attr.md_resource_count != count:
                lwd_logger.warning(
                    "[uct] component[%d] %s md count changed %d -> %d",
                    ci,
                    comp_name,
                    count,
                    attr.md_resource_count,
                )
                count = min(count, attr.md_resource_count)
            for mi in range(count):
                md_name = md_array[mi].md_name
                # uct_md_config_read takes env_prefix/filename -- NOT the
                # md name (uct_hello_world.c:343-345)
                lwd_file_logger.info(
                    "[uct][discover] component[%d] %s: opening md %r",
                    ci,
                    comp_name,
                    md_name.decode(errors="replace"),
                )
                md_config = ctypes.c_void_p()
                if (
                    u.uct_md_config_read(comp, None, None, ctypes.byref(md_config))
                    != _UCS_OK
                ):
                    lwd_logger.warning(
                        "[uct][discover] md %r: uct_md_config_read failed",
                        md_name.decode(errors="replace"),
                    )
                    continue
                md = ctypes.c_void_p()
                rc = u.uct_md_open(comp, md_name, md_config, ctypes.byref(md))
                # the config is consumed by open: release right after
                # (uct_hello_world.c:353)
                u.uct_config_release(md_config)
                if rc != _UCS_OK or not md.value:
                    lwd_logger.warning(
                        "[uct][discover] md %r: uct_md_open failed: %s",
                        md_name.decode(errors="replace"),
                        status_name(rc),
                    )
                    continue
                md_kept = False
                try:
                    md_attr = _MdAttr()
                    rkey_packed_size = 0
                    if u.uct_md_query(md, ctypes.byref(md_attr)) == _UCS_OK:
                        rkey_packed_size = md_attr.rkey_packed_size
                    tls = ctypes.POINTER(_TlResourceDesc)()
                    n_tls = ctypes.c_uint32(0)
                    if (
                        u.uct_md_query_tl_resources(
                            md, ctypes.byref(tls), ctypes.byref(n_tls)
                        )
                        != _UCS_OK
                    ):
                        continue
                    try:
                        for ti in range(n_tls.value):
                            r = tls[ti]
                            r_tl = r.tl_name.decode()
                            r_dev = r.dev_name.decode()
                            lwd_file_logger.info(
                                "[uct][discover] md %r: tl resource %r/%r",
                                md_name.decode(errors="replace"),
                                r_dev,
                                r_tl,
                            )
                            available.append(f"{r_dev}/{r_tl}")
                            if r_tl != tl_name:
                                continue
                            candidates.append(
                                {
                                    "component": ctypes.c_void_p(comp),
                                    "md": md,
                                    "tl_name": r_tl,
                                    "dev_name": r_dev,
                                    "rkey_packed_size": rkey_packed_size,
                                    "md_shared": True,
                                }
                            )
                            md_kept = True
                    finally:
                        u.uct_release_tl_resource_list(tls)
                finally:
                    # every md that contributed no candidate is closed
                    # here; candidate mds are closed after the winner is
                    # picked below
                    if not md_kept:
                        u.uct_md_close(md)
    except Exception:
        # any failure inside the walk (including ctypes argument errors
        # and undefined names) must be self-describing in the log: the
        # channel supervisor retries silently otherwise
        logger.exception("[uct][discover] discovery walk raised -- full traceback")
        raise
    finally:
        # the components themselves are library-global singletons; this
        # only frees the handle array, so the returned component handle
        # stays valid
        u.uct_release_component_list(components)
    if not candidates:
        logger.error(
            "[uct][discover] NO %s resource: %d component(s) tried, resources seen: %s",
            tl_name,
            n_components.value,
            "; ".join(available[:16]) or "(none)",
        )
        raise RuntimeError(
            f"no UCT resource matches {dev_name or entries or '(auto)'}"
            f"/{tl_name}; available: " + "; ".join(available[:16])
        )
    winner = None
    if dev_name:
        for cand in candidates:
            if _dev_matches(cand["dev_name"], dev_name):
                winner = cand
                break
        if winner is None:
            winner = candidates[0]
            logger.error(
                "[uct][discover] NO %s resource matches device %r "
                "(configured dev_name); falling back to %r -- this is "
                "the 'failed to find port' risk device",
                tl_name,
                dev_name,
                winner["dev_name"],
            )
    elif entries:
        # UCP allow-list filter (ucp_context.c:1091): a resource is
        # enabled when ANY entry hits its full name or its basename
        # (":port" stripped on the RESOURCE side); "^" inverts. Tie-break
        # (UCP has none -- wireup scores the whole enabled set, this data
        # plane opens ONE iface per link): the earliest-matching entry
        # wins, enumeration order breaks ties within it.
        shown = ("^" if negate else "") + ",".join(entries)
        hits = [(_entry_hits(cand["dev_name"], entries), cand) for cand in candidates]
        if negate:
            survivors = [cand for hit, cand in hits if hit is None]
        else:
            hit_values = [hit for hit, _ in hits if hit is not None]
            survivors = (
                [cand for hit, cand in hits if hit == min(hit_values)]
                if hit_values
                else []
            )
        if not survivors:
            # fail-fast: the silent candidates[0] fallback put links on
            # an IP-less NIC (the 1210 edge incident's second error)
            logger.error(
                "[uct][discover] UCX_NET_DEVICES=%r matched NO %s "
                "resource; NOT falling back to the first device "
                "(available: %s)",
                shown,
                tl_name,
                "; ".join(available[:16]) or "(none)",
            )
            raise RuntimeError(
                f"UCX_NET_DEVICES={shown!r} matched no {tl_name} "
                f"resource; available: " + "; ".join(available[:16])
            )
        winner = survivors[0]
        if not negate:
            # ucp_report_unavailable equivalent (ucp_context.c:2277):
            # entries that matched nothing are dead weight for this
            # data plane (netdev/CM entries select transports it never
            # opens) -- surface them instead of ignoring them silently
            used = {hit for hit, _ in hits if hit is not None}
            for i, entry in enumerate(entries):
                if i not in used:
                    lwd_logger.warning(
                        "[uct][discover] UCX_NET_DEVICES entry %r "
                        "matched no %s resource",
                        entry,
                        tl_name,
                    )
    else:
        winner = candidates[0]
    lwd_file_logger.info(
        "[uct][discover] selected %r/%r from %d candidate(s); this "
        "dev_name is what uct_iface_open receives",
        winner["dev_name"],
        winner["tl_name"],
        len(candidates),
    )
    for cand in candidates:
        if cand is not winner:
            u.uct_md_close(cand["md"])
    return winner
