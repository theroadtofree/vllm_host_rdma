# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""libuct (UCX transport layer) ctypes bindings for the LWD host data plane.

UHC3 replaces the UCP wireup kernel with UCT-level connection management:
UCP's random-port wireup is bypassed by opening a ``rc_verbs`` iface and
calling ``uct_ep_connect_to_ep`` with addresses exchanged over our own
data_port TCP handshake -- the same "app owns the exchange channel" model
as CANN hcomm and libfabric. libuct handles the container-specific
libibverbs ABI underneath (UCX is compiled and linked against whatever
libibverbs ships in the deployment), so this file binds only UCX's stable
public C API.

Entry points used (signatures from src/uct/api/uct.h, UCX 1.22):
  resource discovery : uct_query_components / uct_component_query /
                       uct_md_open / uct_md_query / uct_md_query_tl_resources
  iface / worker     : uct_worker_create / uct_iface_open / uct_iface_query /
                       uct_iface_get_address / uct_iface_get_device_address
  ep                 : uct_ep_create / uct_ep_get_address /
                       uct_ep_connect_to_ep / uct_ep_destroy
  memory             : uct_md_mem_reg / uct_md_mem_dereg / uct_md_mkey_pack /
                       uct_rkey_unpack / uct_rkey_release
  data               : uct_ep_am_bcopy / uct_ep_am_zcopy / uct_ep_put_zcopy
  receive            : uct_iface_set_am_handler
  progress           : uct_iface_progress

This file is the binding layer only: library loading, status values,
param/result structures (opaque handles everywhere -- UCT hides
PD/QP/CQ/MR entirely), function bindings with argtypes, and a resource
discovery helper that mirrors hello_world.c's component/md/tl walk. No
protocol, no link, no pool.
"""

from __future__ import annotations

import ctypes

# --------------------------------------------------------------------- #
# library loading (same names the UCP binding layer uses)               #
# --------------------------------------------------------------------- #
_uct: ctypes.CDLL | None
try:
    _uct = ctypes.CDLL("libuct.so.0")
except OSError:
    try:
        _uct = ctypes.CDLL("libuct.so")
    except OSError:
        _uct = None


def _require_uct() -> ctypes.CDLL:
    if _uct is None:
        raise RuntimeError(
            "libuct.so.0 not found: the UHC3 host data plane requires the "
            "UCX runtime (set LD_LIBRARY_PATH to the UCX install lib "
            "directory, same as the previous UCP-based transport)"
        )
    return _uct


_UCS_OK = 0

# --------------------------------------------------------------------- #
# constants (from uct.h / uct_def.h)                                    #
# --------------------------------------------------------------------- #
# progress enable flags (uct.h:555-556): UCP calls
# uct_iface_progress_enable(iface, UCT_PROGRESS_SEND|UCT_PROGRESS_RECV)
# after iface_open (ucp_worker.c:609) -- without this, the iface is
# inert and uct_iface_progress returns 0 forever
UCT_PROGRESS_SEND = 1 << 0
UCT_PROGRESS_RECV = 1 << 1

UCT_IFACE_OPEN_MODE_DEVICE = 1 << 0

UCT_IFACE_PARAM_FIELD_OPEN_MODE = 1 << 1
UCT_IFACE_PARAM_FIELD_DEVICE = 1 << 2
UCT_IFACE_PARAM_FIELD_ERR_HANDLER = 1 << 7
UCT_IFACE_PARAM_FIELD_ERR_HANDLER_ARG = 1 << 6

UCT_EP_PARAM_FIELD_IFACE = 1 << 0
UCT_EP_PARAM_FIELD_DEV_ADDR = 1 << 2
UCT_EP_PARAM_FIELD_IFACE_ADDR = 1 << 3

UCT_IFACE_FLAG_CONNECT_TO_EP = 1 << 1
UCT_IFACE_FLAG_CONNECT_TO_IFACE = 1 << 0
UCT_IFACE_FLAG_AM_BCOPY = 1 << 5
UCT_IFACE_FLAG_AM_ZCOPY = 1 << 7
UCT_IFACE_FLAG_PUT_ZCOPY = 1 << 3
UCT_IFACE_FLAG_ERRHANDLE_PEER_FAILURE = 1 << 10

UCS_THREAD_MODE_SERIALIZED = 1
UCT_CB_FLAG_ASYNC = 1 << 1

UCT_AM_ID_PRIV_BASE = 128  # first private AM id (below are protocol-reserved)

# ucs_status_t decode (subset, from ucs/type/status.h)
_STATUS_NAMES = {
    0: "OK",
    -1: "IN_PROGRESS",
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
    return _STATUS_NAMES.get(status, f"status-{status}")


# --------------------------------------------------------------------- #
# structures (only the ones we actually populate/read)                  #
# --------------------------------------------------------------------- #
class _ComponentAttr(ctypes.Structure):
    """uct_component_attr_t (exact layout from uct.h:245-280 +
    uct_def.h:18): field_mask(u64) + name(char[16]) +
    md_resource_count(u32, padded) + md_resources(ptr) + flags(u64).
    NOTE: UCT_COMPONENT_NAME_MAX is 16, NOT 64 -- using 64 shifted all
    subsequent fields and caused a segfault in memcpy inside
    uct_component_query."""
    _fields_ = [
        ("field_mask", ctypes.c_uint64),
        ("name", ctypes.c_char * 16),  # UCT_COMPONENT_NAME_MAX = 16
        ("md_resource_count", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),  # align the pointer to 8
        ("md_resources", ctypes.c_void_p),  # ptr to uct_md_resource_desc_t[]
        ("flags", ctypes.c_uint64),
    ]


class _MdResourceDesc(ctypes.Structure):
    """uct_md_resource_desc_t: { char md_name[16] } (UCT_MD_NAME_MAX=16)"""
    _fields_ = [
        ("md_name", ctypes.c_char * 16),
    ]


class _TlResourceDesc(ctypes.Structure):
    """uct_tl_resource_desc_t (uct_def.h:328-334, verified sizes):
    tl_name[10] + pad[6] + dev_name[32] + dev_type(int) + sys_device(int)"""
    _fields_ = [
        ("tl_name", ctypes.c_char * 10),  # UCT_TL_NAME_MAX = 10
        ("_pad", ctypes.c_uint8 * 6),  # align dev_name
        ("dev_name", ctypes.c_char * 32),  # UCT_DEVICE_NAME_MAX = 32
        ("dev_type", ctypes.c_int),
        ("sys_device", ctypes.c_int),
    ]


class _CpuSet(ctypes.Structure):
    """ucs_cpu_set_t: cpu_set_t on Linux (128 bytes = 1024 CPUs)"""
    _fields_ = [("_bits", ctypes.c_uint64 * 16)]


class _IfaceParams(ctypes.Structure):
    """uct_iface_params_t: only the fields our open path sets (mask +
    cpu_mask + open_mode + device{tl_name,dev_name} + err handler). The
    mode union is modeled as the device branch (the only one we use)."""
    _fields_ = [
        ("field_mask", ctypes.c_uint64),
        ("cpu_mask", _CpuSet),
        ("open_mode", ctypes.c_uint64),
        ("tl_name", ctypes.c_char_p),
        ("dev_name", ctypes.c_char_p),
        ("_sockaddr_addr", ctypes.c_void_p),
        ("_sockaddr_len", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("_conn_request_arg", ctypes.c_void_p),
        ("_conn_request_cb", ctypes.c_void_p),
        ("_cb_flags", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32),
        ("_stub_status", ctypes.c_int),
        ("_pad2", ctypes.c_uint32),
        ("_stats_root", ctypes.c_void_p),
        ("rx_headroom", ctypes.c_size_t),
        ("_err_handler_arg", ctypes.c_void_p),
        ("_err_handler_cb", ctypes.c_void_p),
        ("_err_handler_flags", ctypes.c_uint32),
        ("_pad3", ctypes.c_uint32),
        ("_tail", ctypes.c_uint8 * 256),
    ]


class _EpParams(ctypes.Structure):
    """uct_ep_params_t: mask + iface (the fields our create path sets)."""
    _fields_ = [
        ("field_mask", ctypes.c_uint64),
        ("iface", ctypes.c_void_p),
        ("user_data", ctypes.c_void_p),
        ("dev_addr", ctypes.c_void_p),
        ("iface_addr", ctypes.c_void_p),
        ("_sockaddr_ptr", ctypes.c_void_p),
        ("_sockaddr_len", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("_sockaddr_cb_flags", ctypes.c_uint32),
        ("_pad2", ctypes.c_uint32),
        ("_sockaddr_pack_cb", ctypes.c_void_p),
        ("_cm", ctypes.c_void_p),
        ("_tail", ctypes.c_uint8 * 128),
    ]


class _IfaceAttrCap(ctypes.Structure):
    """The 'cap' member of uct_iface_attr_t: nested size_t triplets. We
    only READ am.max_bcopy / am.max_zcopy / put.max_zcopy / flags /
    iface_addr_len / ep_addr_len / device_addr_len."""
    _fields_ = [
        ("put_max_short", ctypes.c_size_t),
        ("put_max_bcopy", ctypes.c_size_t),
        ("put_min_zcopy", ctypes.c_size_t),
        ("put_max_zcopy", ctypes.c_size_t),
        ("put_opt_zcopy_align", ctypes.c_size_t),
        ("put_align_mtu", ctypes.c_size_t),
        ("put_max_iov", ctypes.c_size_t),
        ("get_max_short", ctypes.c_size_t),
        ("get_max_bcopy", ctypes.c_size_t),
        ("get_min_zcopy", ctypes.c_size_t),
        ("get_max_zcopy", ctypes.c_size_t),
        ("get_opt_zcopy_align", ctypes.c_size_t),
        ("get_align_mtu", ctypes.c_size_t),
        ("get_max_iov", ctypes.c_size_t),
        ("am_max_short", ctypes.c_size_t),
        ("am_max_bcopy", ctypes.c_size_t),
        ("am_min_zcopy", ctypes.c_size_t),
        ("am_max_zcopy", ctypes.c_size_t),
        ("am_opt_zcopy_align", ctypes.c_size_t),
        ("am_align_mtu", ctypes.c_size_t),
        ("am_max_hdr", ctypes.c_size_t),
        ("am_max_iov", ctypes.c_size_t),
        ("tag_max", ctypes.c_size_t),
        ("tag_iov", ctypes.c_size_t),
        ("tag_outstanding", ctypes.c_size_t),
        ("_pad0", ctypes.c_size_t * 4),
        ("flags", ctypes.c_uint64),
        ("event_flags", ctypes.c_uint64),
        ("_tail", ctypes.c_uint8 * 256),
    ]


class _IfaceAttr(ctypes.Structure):
    """uct_iface_attr_t: leading cap struct, then address lengths and
    latency/bandwidth. We read cap.* plus the three addr_len fields."""
    _fields_ = [
        ("cap", _IfaceAttrCap),
        ("max_num_eps", ctypes.c_size_t),
        ("device_addr_len", ctypes.c_size_t),
        ("iface_addr_len", ctypes.c_size_t),
        ("ep_addr_len", ctypes.c_size_t),
        ("_tail", ctypes.c_uint8 * 256),
    ]


class _Iov(ctypes.Structure):
    """uct_iov_t: buffer/length/memh/stride/count"""
    _fields_ = [
        ("buffer", ctypes.c_void_p),
        ("length", ctypes.c_size_t),
        ("memh", ctypes.c_void_p),
        ("stride", ctypes.c_size_t),
        ("count", ctypes.c_uint),
    ]


class _Completion(ctypes.Structure):
    """uct_completion_t: count/status/callback. The callback fires inside
    progress when the operation completes."""
    _fields_ = [
        ("count", ctypes.c_int),
        ("_res", ctypes.c_int),
        ("status", ctypes.c_int),
        ("_pad", ctypes.c_int),
        ("cb", ctypes.c_void_p),
        ("arg", ctypes.c_void_p),
    ]


# callback prototypes (must be held at module level to prevent GC)
_AmCallback = ctypes.CFUNCTYPE(
    ctypes.c_int,  # ucs_status_t
    ctypes.c_void_p,  # arg
    ctypes.c_void_p,  # data
    ctypes.c_size_t,  # length
    ctypes.c_uint32,  # flags
)  # uct_am_callback_t
_CompletionCb = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p  # uct_completion_t*
)  # uct_completion_callback_t
_ErrHandler = ctypes.CFUNCTYPE(
    ctypes.c_int,  # ucs_status_t return
    ctypes.c_void_p,  # arg
    ctypes.c_void_p,  # ep
    ctypes.c_int,  # ucs_status_t error
)  # uct_error_handler_t


# --------------------------------------------------------------------- #
# function bindings                                                     #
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
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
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
    u.uct_md_query_tl_resources.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(_TlResourceDesc)),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    u.uct_md_query_tl_resources.restype = ctypes.c_int
    u.uct_release_tl_resource_list.argtypes = [ctypes.c_void_p]
    # worker
    u.uct_worker_create.argtypes = [
        ctypes.c_void_p,  # ucs_async_context_t* (NULL for default)
        ctypes.c_int,  # thread mode
        ctypes.POINTER(ctypes.c_void_p),
    ]
    u.uct_worker_create.restype = ctypes.c_int
    u.uct_worker_destroy.argtypes = [ctypes.c_void_p]
    # iface config: the correct function is uct_md_iface_config_read (NOT
    # uct_iface_config_read -- that symbol does not exist in libuct; the
    # official example uct_hello_world.c uses this exact form)
    u.uct_md_iface_config_read.argtypes = [
        ctypes.c_void_p,  # md
        ctypes.c_char_p,  # tl_name
        ctypes.c_char_p,  # env_prefix
        ctypes.c_char_p,  # filename
        ctypes.POINTER(ctypes.c_void_p),
    ]
    u.uct_md_iface_config_read.restype = ctypes.c_int
    u.uct_config_release.argtypes = [ctypes.c_void_p]
    # uct_config_modify: inject QoS (IB_TRAFFIC_CLASS / IB_SL) into the
    # iface config before uct_iface_open -- exactly what UCP's
    # ucp_apply_uct_config_list does (ucp_context.c:989-1002)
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
    # NOTE: uct_iface_progress and uct_iface_progress_enable are
    # UCT_INLINE_API (header-only, NOT exported from libuct.so) -- they
    # call function pointers stored in uct_iface_t's ops struct. We call
    # them via direct struct access (see _iface_progress / _iface_progress_enable
    # below) using the verified offsets from the UCX header's
    # uct_iface_ops_t layout (tl.h:295-375):
    #   iface_progress_enable  at ops + 320 (field index 40)
    #   iface_progress         at ops + 336 (field index 42)
    # and uct_iface_t's first member is uct_iface_ops_t ops (tl.h:390-392)
    # so the offsets from the iface handle are the same.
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
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    u.uct_md_mkey_pack.restype = ctypes.c_int
    # data path: uct_ep_am_bcopy / am_zcopy / put_zcopy are ALL
    # UCT_INLINE_API (not exported from libuct.so) -- they call function
    # pointers in the iface's ops struct. We call them via direct struct
    # access (see _ep_am_bcopy / _ep_am_zcopy / _ep_put_zcopy below).
    # rkey unpack (for the receiving side to use peer rkeys in put)
    u.uct_rkey_unpack.argtypes = [
        ctypes.c_void_p,  # rkey buffer
        ctypes.c_uint32,  # remote component index... actually packed buffer
        ctypes.POINTER(ctypes.c_uint32),  # rkey handle out
    ]
    u.uct_rkey_unpack.restype = ctypes.c_int
    u.uct_rkey_release.argtypes = [ctypes.c_uint32]


_bind_uct()


# --------------------------------------------------------------------- #
# inline-function replacements (direct struct access)                    #
# --------------------------------------------------------------------- #
# uct_iface_progress and uct_iface_progress_enable are UCT_INLINE_API:
# header-only macros that call function pointers stored in the
# uct_iface_t struct. Since they are not exported from libuct.so, we
# read the pointers at the verified offsets and call them directly.
#
# uct_iface_t (tl.h:390-392):
#   struct uct_iface { uct_iface_ops_t ops; }
#
# uct_iface_ops_t (tl.h:295-375), function pointers 8 bytes each:
#   ... (39 preceding fields) ...
#   [40] iface_progress_enable  -> offset 320 from iface handle
#   [41] iface_progress_disable -> offset 328
#   [42] iface_progress         -> offset 336
#
# The ABI is stable: UCX guarantees the ops layout (all transports
# implement it), and the field count was verified against the UCX 1.22
# source tree at C:\ucx\ucx.

# progress_enable: ucs_status_t (*)(uct_iface_h, unsigned flags)
_ProgressEnableFn = ctypes.CFUNCTYPE(
    ctypes.c_int,  # ucs_status_t
    ctypes.c_void_p,  # iface
    ctypes.c_uint,  # flags
)

# progress: unsigned (*)(uct_iface_h)
_ProgressFn = ctypes.CFUNCTYPE(
    ctypes.c_uint,  # number of ops progressed
    ctypes.c_void_p,  # iface
)

# verified offsets (from the struct layout count above)
_IFACE_PROGRESS_ENABLE_OFF = 320
_IFACE_PROGRESS_OFF = 336


def _iface_progress_enable(iface: int, flags: int) -> int:
    """Direct call of iface->ops.iface_progress_enable(iface, flags).
    Equivalent to the inline uct_iface_progress_enable() from uct.h."""
    ptr = ctypes.c_void_p.from_address(iface + _IFACE_PROGRESS_ENABLE_OFF).value
    fn = _ProgressEnableFn(ptr)
    return fn(ctypes.c_void_p(iface), flags)


def _iface_progress(iface: int) -> int:
    """Direct call of iface->ops.iface_progress(iface).
    Equivalent to the inline uct_iface_progress() from uct.h.
    Returns the number of operations progressed (0 = idle)."""
    ptr = ctypes.c_void_p.from_address(iface + _IFACE_PROGRESS_OFF).value
    fn = _ProgressFn(ptr)
    return fn(ctypes.c_void_p(iface))


# --------------------------------------------------------------------- #
# data-path inline replacements (ep-level, also UCT_INLINE_API)          #
# --------------------------------------------------------------------- #
# uct_ep_am_bcopy / uct_ep_am_zcopy / uct_ep_put_zcopy are also
# UCT_INLINE_API (not exported). They call function pointers in the
# iface's ops struct -- the ep carries an iface pointer as its only
# member (tl.h:398-400):
#   struct uct_ep { uct_iface_h iface; }   // offset 0
#
# So the call path is: ep[0] = iface*, then ops offsets as before.
#
# Verified offsets in uct_iface_ops_t (tl.h:295-375):
#   ep_put_zcopy:   ops+16  (field 2)
#   ep_am_bcopy:   ops+64  (field 8)
#   ep_am_zcopy:   ops+72  (field 9)

# put_zcopy: ucs_status_t (*)(uct_ep_h, const uct_iov_t*, size_t, uint64_t,
#                             uct_rkey_t, uct_completion_t*)
_PutZcopyFn = ctypes.CFUNCTYPE(
    ctypes.c_int,  # ucs_status_t
    ctypes.c_void_p,  # ep
    ctypes.c_void_p,  # iov (pointer to uct_iov_t array)
    ctypes.c_size_t,  # iovcnt
    ctypes.c_uint64,  # remote_addr
    ctypes.c_uint32,  # rkey
    ctypes.c_void_p,  # completion (uct_completion_t*)
)

# am_bcopy: ssize_t (*)(uct_ep_h, uint8_t, uct_pack_callback_t, void*, unsigned)
_AmBcopyFn = ctypes.CFUNCTYPE(
    ctypes.c_ssize_t,  # ssize_t (bytes sent, or negative error)
    ctypes.c_void_p,  # ep
    ctypes.c_uint8,  # id
    ctypes.c_void_p,  # pack_cb (callback)
    ctypes.c_void_p,  # arg
    ctypes.c_uint,  # flags
)

# am_zcopy: ucs_status_t (*)(uct_ep_h, uint8_t, uint64_t, const void*,
#                            const uct_iov_t*, size_t, unsigned, uct_completion_t*)
_AmZcopyFn = ctypes.CFUNCTYPE(
    ctypes.c_int,  # ucs_status_t
    ctypes.c_void_p,  # ep
    ctypes.c_uint8,  # id
    ctypes.c_uint64,  # header
    ctypes.c_void_p,  # header_ptr
    ctypes.c_void_p,  # iov
    ctypes.c_size_t,  # iovcnt
    ctypes.c_uint,  # flags
    ctypes.c_void_p,  # completion
)

# verified ops offsets for the data-path functions
_OPS_PUT_ZCOPY_OFF = 16
_OPS_AM_BCOPY_OFF = 64
_OPS_AM_ZCOPY_OFF = 72


def _ep_put_zcopy(ep: int, iov: int, iovcnt: int, remote_addr: int,
                  rkey: int, comp: int) -> int:
    """Direct call of ep->iface->ops.ep_put_zcopy.
    ep[0] is the iface pointer; ops offset 16."""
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
    """Direct call of ep->iface->ops.ep_am_bcopy.
    ep[0] is the iface pointer; ops offset 64."""
    iface = ctypes.c_void_p.from_address(ep).value
    ptr = ctypes.c_void_p.from_address(iface + _OPS_AM_BCOPY_OFF).value
    fn = _AmBcopyFn(ptr)
    return fn(ctypes.c_void_p(ep), am_id, ctypes.c_void_p(pack_cb),
              ctypes.c_void_p(arg), flags)


def _ep_am_zcopy(ep: int, am_id: int, header: int, header_ptr: int,
                 iov: int, iovcnt: int, flags: int, comp: int) -> int:
    """Direct call of ep->iface->ops.ep_am_zcopy.
    ep[0] is the iface pointer; ops offset 72."""
    iface = ctypes.c_void_p.from_address(ep).value
    ptr = ctypes.c_void_p.from_address(iface + _OPS_AM_ZCOPY_OFF).value
    fn = _AmZcopyFn(ptr)
    return fn(ctypes.c_void_p(ep), am_id, header, ctypes.c_void_p(header_ptr),
              ctypes.c_void_p(iov), iovcnt, flags, ctypes.c_void_p(comp))


# --------------------------------------------------------------------- #
# resource discovery (mirrors hello_world.c's component/md/tl walk)     #
# --------------------------------------------------------------------- #
_COMPONENT_ATTR_MD_COUNT = 1 << 1  # UCT_COMPONENT_ATTR_FIELD_MD_RESOURCE_COUNT
_COMPONENT_ATTR_MD_RESOURCES = 1 << 2  # UCT_COMPONENT_ATTR_FIELD_MD_RESOURCES


def uct_find_resource(dev_name: str, tl_name: str) -> dict:
    """Walk components -> MDs -> transport resources to find the
    (component, md, tl_resource) matching dev_name/tl_name (e.g.
    'rocep131s0f1' / 'rc_verbs').

    When dev_name is empty, auto-discovers the FIRST resource whose
    tl_name matches -- the deployment typically has one RoCE device,
    and the UCP path never needed the caller to name it. Returns
    {component, md, tl_name, dev_name}. Raises RuntimeError when not
    found, logging the available resource list for diagnosis.
    """
    import logging

    log = logging.getLogger(__name__)
    auto = not dev_name  # empty -> pick the first matching tl_name
    u = _require_uct()
    components = ctypes.POINTER(ctypes.c_void_p)()
    n_components = ctypes.c_uint32(0)
    rc = u.uct_query_components(
        ctypes.byref(components), ctypes.byref(n_components)
    )
    if rc != _UCS_OK or not components or n_components.value <= 0:
        raise RuntimeError("uct_query_components returned no components")
    available: list[str] = []
    try:
        for ci in range(n_components.value):
            comp = components[ci]
            attr = _ComponentAttr()
            attr.field_mask = _COMPONENT_ATTR_MD_COUNT | _COMPONENT_ATTR_MD_RESOURCES
            if u.uct_component_query(comp, ctypes.byref(attr)) != _UCS_OK:
                continue
            md_list = ctypes.cast(
                attr.md_resources, ctypes.POINTER(_MdResourceDesc)
            )
            for mi in range(attr.md_resource_count):
                md_name = md_list[mi].md_name
                # open the MD to enumerate its transport resources
                md_config = ctypes.c_void_p()
                if (
                    u.uct_md_config_read(
                        comp, md_name, None, ctypes.byref(md_config)
                    )
                    != _UCS_OK
                ):
                    continue
                md = ctypes.c_void_p()
                rc = u.uct_md_open(comp, md_name, md_config, ctypes.byref(md))
                if rc != _UCS_OK or not md.value:
                    continue
                try:
                    tls = ctypes.POINTER(_TlResourceDesc)()
                    n_tls = ctypes.c_uint32(0)
                    if u.uct_md_query_tl_resources(
                        md, ctypes.byref(tls), ctypes.byref(n_tls)
                    ) != _UCS_OK:
                        continue
                    try:
                        for ti in range(n_tls.value):
                            r = tls[ti]
                            r_tl = r.tl_name.decode()
                            r_dev = r.dev_name.decode()
                            available.append(f"{r_dev}/{r_tl}")
                            if (r_tl == tl_name) and (auto or r_dev == dev_name):
                                log.info(
                                    "[uct] found %s/%s via component %s md %s",
                                    r_dev,
                                    r_tl,
                                    attr.name.decode(),
                                    md_name.decode(),
                                )
                                return {
                                    "component": comp,
                                    "md": md,
                                    "tl_name": r_tl,
                                    "dev_name": r_dev,
                                }
                    finally:
                        u.uct_release_tl_resource_list(tls)
                finally:
                    u.uct_md_close(md)
    finally:
        u.uct_release_component_list(components)
    raise RuntimeError(
        f"no UCT resource matches {dev_name}/{tl_name}; available: "
        + "; ".join(available[:16])
    )
