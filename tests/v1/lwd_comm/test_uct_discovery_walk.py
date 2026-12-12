# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end walk test for uct_find_resource against a fake libuct.

Everything the discovery walk does through ctypes (query components,
two-phase component query, md open, md attr, tl resources) is simulated
with real ctypes memory, so Python-level regressions -- dead-code
indentation swallowing a variable assignment, undefined names, wrong
argument counts -- fail HERE instead of on the edge machine inside the
channel supervisor's silent retry loop.

Run standalone (no torch / no libuct needed):
  python tests/v1/lwd_comm/test_uct_discovery_walk.py
"""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import os
import struct
from pathlib import Path
from typing import Any

UCT_PATH = (
    Path(__file__).resolve().parents[3]
    / "vllm"
    / "v1"
    / "lwd_comm"
    / "data_comm"
    / "uct.py"
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def _load_uct():
    spec = importlib.util.spec_from_file_location("uctmod_under_test", UCT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeLib:
    """Simulates the libuct entry points the walk uses, with REAL ctypes
    memory for every out-parameter (arrays, strings, pointer slots)."""

    def __init__(self, uct_mod) -> None:
        self.m = uct_mod
        # component handles -> (component name, [md names])
        self.components: list[tuple[str, list[str]]] = [
            ("ib", ["rocep31s0f0", "rocep131s0f1"]),
            ("posix", ["posix"]),
        ]
        self._comp_bufs = [ctypes.create_string_buffer(64) for _ in self.components]
        self._handles = {
            ctypes.addressof(buf): entry
            for buf, entry in zip(self._comp_bufs, self.components)
        }
        # md handle -> md name; per-md transport resources
        self._md_bufs: dict[int, bytes] = {}
        self._md_counter = 0
        # per md name: list of (dev_name, tl_name)
        self.tl_map: dict[str, list[tuple[str, str]]] = {
            "rocep31s0f0": [("31s0f0:1", "rc_verbs")],
            "rocep131s0f1": [
                ("rocep131s0f1:2", "ud_verbs"),  # wrong tl: filtered
                ("rocep131s0f1:1", "rc_verbs"),  # the wanted resource
            ],
            "posix": [("posix", "mm")],  # wrong tl: filtered
        }
        self.closed_mds: list[int] = []
        self.released_lists = 0
        self.released_component_list = 0
        self._keep: list[Any] = []  # keep ctypes buffers alive

    # -- component discovery -------------------------------------------
    def uct_query_components(self, comps_ref, n_ref) -> int:
        arr = (ctypes.c_void_p * len(self._comp_bufs))(
            *[ctypes.addressof(b) for b in self._comp_bufs]
        )
        self._keep.append(arr)
        ctypes.cast(comps_ref, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.addressof(
            arr
        )
        ctypes.cast(n_ref, ctypes.POINTER(ctypes.c_uint32))[0] = len(arr)
        return 0

    def uct_component_query(self, comp, attr_ref) -> int:
        name, mds = self._handles[comp]
        attr = ctypes.cast(attr_ref, ctypes.POINTER(self.m._ComponentAttr)).contents
        if attr.field_mask & 0x1:  # NAME
            attr.name = name.encode()
        if attr.field_mask & 0x2:  # MD_RESOURCE_COUNT
            attr.md_resource_count = len(mds)
        if attr.field_mask & 0x4:  # MD_RESOURCES: memcpy into the CALLER's
            # array exactly like uct_component.c:114 does
            dest = (self.m._MdResourceDesc * len(mds)).from_address(attr.md_resources)
            for i, md in enumerate(mds):
                dest[i].md_name = md.encode()
        return 0

    def uct_release_component_list(self, _components) -> None:
        self.released_component_list += 1

    # -- md ---------------------------------------------------------------
    def uct_md_config_read(self, comp, env_prefix, filename, cfg_ref) -> int:
        ctypes.cast(cfg_ref, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.addressof(
            ctypes.create_string_buffer(16)
        )
        return 0

    def uct_config_release(self, _cfg) -> None:
        pass

    def uct_md_open(self, comp, md_name, md_config, md_ref) -> int:
        buf = ctypes.create_string_buffer(64)
        self._md_counter += 1
        self._md_bufs[ctypes.addressof(buf)] = md_name
        self._keep.append(buf)
        ctypes.cast(md_ref, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.addressof(buf)
        return 0

    def uct_md_close(self, md) -> None:
        self.closed_mds.append(md.value if isinstance(md, ctypes.c_void_p) else md)

    def uct_md_query(self, md, attr_ref) -> int:
        attr = ctypes.cast(attr_ref, ctypes.POINTER(self.m._MdAttr)).contents
        attr.rkey_packed_size = 8
        return 0

    def uct_md_query_tl_resources(self, md, tls_ref, n_ref) -> int:
        md_name = self._md_bufs[md.value if isinstance(md, ctypes.c_void_p) else md]
        entries = self.tl_map[md_name.decode()]
        arr = (self.m._TlResourceDesc * len(entries))()
        for i, (dev, tl) in enumerate(entries):
            arr[i].tl_name = tl.encode()
            arr[i].dev_name = dev.encode()
        self._keep.append(arr)
        ctypes.cast(tls_ref, ctypes.POINTER(ctypes.POINTER(self.m._TlResourceDesc)))[
            0
        ] = ctypes.cast(arr, ctypes.POINTER(self.m._TlResourceDesc))
        ctypes.cast(n_ref, ctypes.POINTER(ctypes.c_uint32))[0] = len(entries)
        return 0

    def uct_release_tl_resource_list(self, _tls) -> None:
        self.released_lists += 1


def _guard_symbol_contract() -> list[str]:
    """uct_link.py / uct.py may read only REAL shared-library symbols off
    the CDLL handles; module helpers (_UCS_OK, status_name) live on the
    uct MODULE (_u). Reading them off the handle compiles fine and fails
    only on the machine with 'undefined symbol' -- that was the
    register_blocks crash of rev2..rev7, so it is pinned here."""
    import ast

    bad: list[str] = []
    data_comm = UCT_PATH.parent
    for fname, handles, prefixes in (
        ("uct_link.py", {"u", "self._u"}, ("uct_",)),
        ("uct.py", {"u", "_uct", "_ucs"}, ("uct_", "ucs_")),
    ):
        tree = ast.parse(
            (data_comm / fname).read_text(encoding="utf-8"), filename=fname
        )
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            value = node.value
            obj = None
            if isinstance(value, ast.Name):
                obj = value.id
            elif (
                isinstance(value, ast.Attribute)
                and isinstance(value.value, ast.Name)
                and value.value.id == "self"
            ):
                obj = "self." + value.attr
            if obj in handles and not node.attr.startswith(prefixes):
                bad.append(f"{fname}:{node.lineno} {obj}.{node.attr}")
    return bad


def _guard_handshake_arity() -> list[str]:
    """Every _hs_pack call must pass what _hs_pack takes, and every
    _hs_parse_header unpack must match what _hs_parse_header RETURNS.
    rev12 removed a field and missed the listener's pre-parse call site
    -- the cloud listener thread died with 'not enough values to unpack
    (expected 6, got 5)' before any link could build. The wire format
    itself is NOT the arity: _hs_pack adds magic+session, the parser
    drops magic, so the definitions are the source of truth."""
    import ast

    bad: list[str] = []
    src = (UCT_PATH.parent / "ucx_channel_uct.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="ucx_channel.py")

    ret_arity: int | None = None
    pack_params: int | None = None
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name == "_hs_parse_header":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and isinstance(
                    sub.value, (ast.Tuple, ast.List)
                ):
                    ret_arity = len(sub.value.elts)
        elif node.name == "_hs_pack":
            pack_params = len(node.args.args)
    assert ret_arity is not None, "_hs_parse_header return tuple not found"
    assert pack_params is not None, "_hs_pack definition not found"

    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
            continue
        fn = node.value.func
        if not isinstance(fn, ast.Name):
            continue
        if fn.id == "_hs_parse_header":
            targets = node.targets[0]
            if isinstance(targets, (ast.Tuple, ast.List)):
                got = len(targets.elts)
                if got != ret_arity:
                    bad.append(
                        f"ucx_channel.py:{node.lineno} unpacks {got}, "
                        f"_hs_parse_header returns {ret_arity}"
                    )
        elif fn.id == "_hs_pack":
            got = len(node.value.args)
            if got != pack_params:
                bad.append(
                    f"ucx_channel.py:{node.lineno} packs {got} args, "
                    f"_hs_pack takes {pack_params}"
                )
    return bad


def main() -> int:
    uct = _load_uct()

    # ---- addresses-blob round trip (multi-path wire format) ----------
    # load uct_link standalone (it imports the vllm package only for the
    # logger import chain -- use its module file directly)
    # uct_link.py imports the vllm package (torch on this host), so the
    # module cannot be loaded standalone; execute the SHIPPED helper
    # sources (parsed from the file) in a struct-only sandbox instead
    import ast

    link_src = (UCT_PATH.parent / "uct_link.py").read_text(encoding="utf-8")
    tree = ast.parse(link_src)
    keep = []
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(
                getattr(t, "id", "")
                in ("_ADDR_FMT", "_ADDR_HDR", "_CAPS_MTU_FMT", "_CAPS_MTU_SIZE")
                for t in node.targets
            )
            or isinstance(node, ast.FunctionDef)
            and node.name
            in (
                "_pack_addrs",
                "_unpack_addrs",
                "addrs_blob_len",
                "pack_caps_mtu",
                "parse_caps_mtu",
            )
        ):
            keep.append(node)
    assert len(keep) == 9, f"helpers not found: {keep!r}"
    ns = {"struct": struct}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "uct_link.py", "exec"), ns)
    from types import SimpleNamespace

    uct_link = SimpleNamespace(**ns)

    # ---- stripe plan (multi-lane slice computation) ------------------
    import ast as _ast

    link_src = (UCT_PATH.parent / "uct_link.py").read_text(encoding="utf-8")
    tree = _ast.parse(link_src)
    plan_nodes = [
        n
        for n in tree.body
        if isinstance(n, _ast.FunctionDef) and n.name == "stripe_plan"
    ]
    assert plan_nodes, "stripe_plan not found"
    ns2 = {"_u": type("U", (), {"MIN_RMA_CHUNK": 8192})()}
    exec(
        compile(_ast.Module(body=plan_nodes, type_ignores=[]), "uct_link.py", "exec"),
        ns2,
    )
    stripe_plan = ns2["stripe_plan"]
    for size, n_eps in (
        (134217728, 4),  # 128MB, 4 eps -> 4 slices
        (134217728, 1),  # single ep -> whole frame
        (8256, 4),  # below MIN_RMA_CHUNK -> 1 slice
        (100000, 4),  # 12 chunks -> 4 slices, 4K-aligned
        (33554432, 2),  # 32MB, 2 eps -> 2 slices
    ):
        plan = stripe_plan(size, n_eps)
        assert len(plan) <= max(1, min(n_eps, size // 8192)), (size, n_eps, len(plan))
        total = sum(ln for _, ln in plan)
        assert total == size, (size, total)
        off = 0
        for o, ln in plan:
            assert o == off, (o, off)
            off += ln
        # all but the last slice 4K-aligned
        for o, ln in plan[:-1]:
            assert o % 4096 == 0 and ln % 4096 == 0, (o, ln)
        assert len(plan) <= n_eps
    # align parameter: slice lengths must be multiples of the GIVEN align
    # (the link's real path MTU -- e.g. CX4LX/CX5 ports forced to 2048 by
    # ib_iface.c:1626), and non-power-of-2 aligns must work too (the //
    # rounding style assumes no power-of-2)
    for size, n_eps, align in (
        (100000, 4, 2048),  # forced-2048 hardware: 24576-byte slices
        (100000, 4, 1500),  # non-power-of-2: 24000-byte slices
        (134217728, 4, 1),  # align disabled -> exact even split
    ):
        plan = stripe_plan(size, n_eps, align)
        assert sum(ln for _, ln in plan) == size, (size, align, plan)
        for o, ln in plan[:-1]:
            assert o % align == 0 and ln % align == 0, (o, ln, align)
        assert len(plan) <= n_eps
    print(
        f"STRIPE-PLAN: OK (e.g. 128MB/4eps -> {stripe_plan(134217728, 4)}, "
        f"100KB/4eps@2048 -> {stripe_plan(100000, 4, 2048)})"
    )

    if uct_link is not None:
        dev = bytes(range(17))
        iface = b""
        eps = [bytes([0xA0 + i]) * 4 for i in range(3)]
        blob = uct_link._pack_addrs(dev, iface, eps)
        assert uct_link.addrs_blob_len(blob) == len(blob), (
            len(blob),
            uct_link.addrs_blob_len(blob),
        )
        dev2, iface2, eps2 = uct_link._unpack_addrs(blob)
        assert dev2 == dev and iface2 == iface and eps2 == eps
        # trailing caps bytes must not disturb the split
        blob_caps = blob + b"\x00" * 40
        assert uct_link.addrs_blob_len(blob_caps) == len(blob)
        dev3, _, eps3 = uct_link._unpack_addrs(blob_caps)
        assert dev3 == dev and eps3 == eps
        print(f"ADDRS-ROUNDTRIP: OK (3 eps, {len(blob)} B blob)")
    else:
        print("ADDRS-ROUNDTRIP: SKIPPED (vllm package import unavailable)")

    # ---- caps MTU trailer (the handshake path-MTU fuse) ---------------
    body = b"slot-data" + uct_link.pack_caps_mtu(4096)
    assert uct_link.parse_caps_mtu(body, len(body) - 4) == 4096
    assert uct_link.parse_caps_mtu(body, 0) is None  # not at trailer
    assert uct_link.parse_caps_mtu(b"xy", 0) is None  # too short
    assert (
        uct_link.parse_caps_mtu(body + b"z", len(body) - 4) is None
    )  # trailing garbage
    assert uct_link.parse_caps_mtu(b"", 0) is None
    print("CAPS-MTU: OK (trailer parsed; absent/misplaced -> None)")

    os.environ["UCX_NET_DEVICES"] = "rocep131s0f1:1,enp131s0f1"
    lib = _FakeLib(uct)
    uct._require_uct = lambda: lib  # type: ignore[assignment]

    res = uct.uct_find_resource("", "rc_verbs")

    assert res["dev_name"] == "rocep131s0f1:1", res["dev_name"]
    assert res["tl_name"] == "rc_verbs"
    assert res["rkey_packed_size"] == 8
    assert res["md_shared"] is True
    assert res["component"] is not None and res["md"] is not None
    winner_md = res["md"].value

    # the loser candidates' mds must be closed, the winner's must NOT
    all_mds = [b for b in lib._md_bufs]
    assert winner_md in all_mds
    assert winner_md not in lib.closed_mds, "winner md was closed!"
    losers = [m for m in all_mds if m != winner_md]
    for m in losers:
        assert m in lib.closed_mds, f"loser md {m} leaked"

    # the walk must release exactly one component list; cached reruns
    # must not walk again
    assert lib.released_component_list == 1
    res2 = uct.uct_find_resource("", "rc_verbs")
    assert res2 is res
    assert lib.released_component_list == 1

    # ---- UCX_NET_DEVICES allow-list semantics (UCP-aligned) ---------
    def _run(env: str):
        uct._DISCOVER_CACHE.clear()
        os.environ["UCX_NET_DEVICES"] = env
        return uct.uct_find_resource("", "rc_verbs")

    # order is not meaningful: netdev entry FIRST must still land on the
    # RoCE device (the comma+space is stripped -- UCP itself would
    # silently disable the spaced entry)
    got = _run("enp131s0f1, rocep131s0f1:1")
    assert got["dev_name"] == "rocep131s0f1:1", got["dev_name"]

    # basename entry (no port) hits any port of that device
    assert _run("rocep131s0f1")["dev_name"] == "rocep131s0f1:1"

    # WITH_RANGES expansion: "rocep131s0f[1-2]:1" -> two entries
    assert _run("rocep131s0f[1-2]:1")["dev_name"] == "rocep131s0f1:1"

    # negate: everything EXCEPT the hinted device -> the other candidate
    assert _run("^rocep131s0f1")["dev_name"] == "31s0f0:1"

    # netdev-only hint matches nothing -> hard error, NO fallback (the
    # 1210 incident fell back to an IP-less NIC and failed at
    # iface_open with INVALID_ADDR)
    try:
        _run("enp131s0f1")
    except RuntimeError as e:
        assert "matched no rc_verbs resource" in str(e), e
    else:
        raise AssertionError("netdev-only hint must fail fast")

    os.environ["UCX_NET_DEVICES"] = "rocep131s0f1:1,enp131s0f1"
    print(
        "NET-DEVICES-SEMANTICS: OK (order-insensitive, basename, "
        "range, negate, netdev-only fails fast)"
    )

    # every md that produced tl resources must have released its list
    assert lib.released_lists >= 2

    # static guard: module attributes must never be read off the CDLL
    offenders = _guard_symbol_contract()
    assert not offenders, f"CDLL non-symbol reads: {offenders}"

    # static guard: handshake pack/unpack arity must match the wire format
    arity = _guard_handshake_arity()
    assert not arity, f"handshake arity drift: {arity}"

    print("WALK-TEST: OK")
    print(f"  selected dev={res['dev_name']!r} tl={res['tl_name']!r}")
    print(f"  winner md kept, {len(lib.closed_mds)} loser md(s) closed")
    print(f"  component list released {lib.released_component_list}x (cache hit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
