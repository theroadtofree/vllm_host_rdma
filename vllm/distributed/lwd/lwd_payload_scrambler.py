# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Scramble / descramble of the edge-cloud hidden-state payload.

The intermediate activations a split model ships between the edge and the
cloud are the model's *real* hidden states -- not statistics, indices or
metadata -- so they must not sit on the wire as directly readable bf16/fp16.
Both peers derive the same seed from the same six factors and apply the
inverse transform, so the seed itself never crosses the node boundary.

Factor set (v4, order frozen):

* ``custom_factor`` -- deployment-level string from the shared topology;
  an unset / empty value falls back to the built-in default constant, so
  both peers align without any configuration.  A deployment that needs a
  secret here distributes it out of band (mounted file, not git) -- with
  the default constant the factor contributes identity, not secrecy.
* ``session_edge`` / ``boot_cloud`` -- the edge / cloud process
  generations, registered per connection after the control-plane
  handshake via :func:`lwd_register_scramble_peer`.  They isolate pairs
  from each other in multi-edge / multi-cloud families and rotate the
  mask automatically on either side's restart.
* ``channel`` / ``seqno`` / ``num_elements`` -- the per-flight factors.

This module is deliberately a **leaf**: it reads no configuration, and
besides ``vllm.lwd_logger`` only ``hashlib`` / ``threading`` from the
stdlib (``torch`` is imported lazily, so the seed path works without it).
The single public class binds ``custom_factor``
once at construction and keeps a lock-protected per-connection registry
of ``(session_id, boot_id)`` generation pairs; :meth:`seed_for` looks the
connection up and raises :class:`LwdScramblePeerUnregisteredError` for an
unregistered one.  The gate is deliberate: a seed derived from missing
factors would match nothing on the peer and the payload would arrive as
silent garbage (bf16 has no CRC), so an unregistered flight -- a wiring
bug -- must fail loudly instead.

Scope note: the factors are largely public and travel on the control plane,
so this is transport-state obfuscation, **not** cryptography -- anyone who
knows the factors can recompute the seed, and the operator only uses the
low 16 bits of it.  See ``docs/design/LWD边云载荷加解扰：全动态因子方案.md``.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from vllm.lwd_logger import lwd_logger

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps import weight at zero
    from torch import Tensor

__all__ = [
    "LwdPayloadScrambler",
    "LwdScramblePeerKey",
    "LwdScramblePeerUnregisteredError",
    "lwd_get_payload_scrambler",
    "lwd_payload_scrambler_initialized",
    "lwd_register_scramble_peer",
]

# Domain separator: bump the version suffix on any factor-set / canonical-form
# / order change (and on changing the default custom_factor constant).  A bump
# makes two peers running different versions derive different seeds loudly
# instead of silently deriving the wrong one.
_LWD_KDF_DOMAIN = b"vllm-ascend/payload-scramble/v4"
_LWD_FIELD_SEPARATOR = b"\x1f"  # unit separator between factor fields
_LWD_SEED_PERSON = b"ec-scr01"
_LWD_SEED_BYTES = 8  # seed width (64 bit)
_LWD_MASK16 = 0xFFFF  # the operator only uses the low 16 bits of the seed

# Versioned default for an unset custom_factor.  Public by design: with it,
# the factor contributes deployment identity, never secrecy -- security rests
# on the session/boot generations.  Changing the value requires a KDF domain
# bump so both peers rotate together.
_LWD_DEFAULT_CUSTOM_FACTOR = "lwd-dft01"

_LWD_FALLBACK_NONNEG_INT = -1


# ---------------------------------------------------------------------------
# Factor canonicalisation.  Module-level privates: the KDF below needs them,
# so making them class members would invert the dependency (module-level
# helpers depending on the class defined further down).
# ---------------------------------------------------------------------------


def _lwd_canonical_str(v: str | None) -> str:
    """String factor: strip surrounding whitespace, keep everything else.

    The factors usually come from a config or a mounted file, and a
    trailing newline / CRLF / stray spaces would otherwise differ byte-wise
    between peers.  No case folding: contents must match byte for byte.

    ``strip()`` does **not** remove a BOM (U+FEFF is not whitespace), so read
    factor files with ``encoding="utf-8-sig"``.
    """
    return (v or "").strip()


def _lwd_canonical_nonneg_int(v: Any) -> int:
    """Non-negative int factor (seqno / num_elements): invalid/negative -> -1.

    Degrading instead of raising is deliberate: both peers must map the same
    malformed input to the same fallback or their seeds would desynchronise.
    ``OverflowError`` is caught because ``int(float("inf"))`` raises it rather
    than ``ValueError``.
    """
    try:
        n = int(v)
    except (TypeError, ValueError, OverflowError):
        return _LWD_FALLBACK_NONNEG_INT
    return n if n >= 0 else _LWD_FALLBACK_NONNEG_INT


# ---------------------------------------------------------------------------
# Derivation and operator core (module-level privates)
# ---------------------------------------------------------------------------


class LwdScramblePeerKey(Protocol):
    """Structural stand-in for the data-plane connection triple.

    The scrambler is a leaf module and must not import the project's
    ``ConnectionId``; any hashable object exposing the same three
    attributes (``LwdConnectionId`` does) satisfies this protocol and
    serves as a registry key.
    """

    edge_id: int
    cloud_id: int
    dp_idx: int


def _lwd_derive_seed(
    *,
    custom_factor: str,
    session_edge: str,
    boot_cloud: str,
    channel: str,
    seqno: int | None,
    num_elements: int,
) -> int:
    """Derive the 64-bit seed from the six canonical factors.

    Uses ``hashlib`` only: ``hash()`` is salted per process by
    ``PYTHONHASHSEED`` and would silently break peer alignment.  The factor
    order is frozen and each field is ``\\x1f``-separated so contents cannot
    be mistaken for a field boundary; reordering is a breaking change on
    purpose.
    """
    h = hashlib.blake2b(digest_size=_LWD_SEED_BYTES, person=_LWD_SEED_PERSON)
    h.update(_LWD_KDF_DOMAIN)
    for part in (
        _lwd_canonical_str(custom_factor),
        _lwd_canonical_str(session_edge),
        _lwd_canonical_str(boot_cloud),
        _lwd_canonical_str(channel),
        str(_lwd_canonical_nonneg_int(seqno)),
        str(_lwd_canonical_nonneg_int(num_elements)),
    ):
        h.update(_LWD_FIELD_SEPARATOR)
        h.update(part.encode("utf-8"))
    return int.from_bytes(h.digest(), "big")


def _lwd_require_torch() -> Any:
    """Import torch on first use so the seed method stays torch-free."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - torch is a hard dep in prod
        raise RuntimeError(
            "LwdPayloadScrambler: the operators need torch; seed_for does not "
            "and remains usable without it"
        ) from exc
    return torch


def _lwd_require_seed(seed: int) -> int:
    """Validate ``seed`` and return the 16-bit offset ``k``.

    ``bool`` is rejected explicitly: ``True`` would silently mean ``k=1``.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(
            f"scramble/descramble: seed must be an int, got {type(seed).__name__}"
        )
    return seed & _LWD_MASK16


def _lwd_signed_k(k: int) -> int:
    """Express the 16-bit offset as a value int16 can hold.

    The bit pattern is unchanged (two's complement) and ``bitwise_xor_``
    operates bit-wise on int16 regardless of sign, so this is purely a range
    fix-up for the scalar operand.
    """
    return k if k <= 0x7FFF else k - 0x10000


def _lwd_xor_in_place(t: Tensor, k: int, torch: Any) -> None:
    """XOR ``k`` into every element of ``t``, in place.

    The transform XORs the raw 16-bit float bit patterns: per-bit independent,
    so no carry, no overflow, no platform-dependent wrap semantics, and the
    inverse is the identical call.  ``fadd`` is deliberately absent -- float
    addition in bf16/fp16 is not invertible and could not satisfy "restore the
    original matrix".

    ``bitwise_xor_`` on the int16 view is required rather than the out-of-place
    ``view ^ k``: the latter allocates a full-size buffer and leaves the input
    untouched, which would break the in-place contract and the zero-extra-
    memory property.
    """
    t.view(torch.int16).bitwise_xor_(_lwd_signed_k(k))


def _lwd_require_scrambleable(t: Tensor, torch: Any) -> None:
    """Reject anything that cannot take a 16-bit bit view."""
    if not isinstance(t, torch.Tensor):
        raise ValueError(
            f"scramble/descramble: expected a torch.Tensor, got {type(t).__name__}"
        )
    if t.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"scramble/descramble: only 16-bit floats can be reinterpreted "
            f"as int16, got dtype={t.dtype}"
        )
    if not t.is_contiguous():
        raise ValueError(
            "scramble/descramble: tensor must be contiguous to take a bit view, "
            "call .contiguous() on it first"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class LwdScramblePeerUnregisteredError(RuntimeError):
    """A flight asked for a seed on a connection whose (session, boot)
    generation pair was never registered.

    Registration happens on the control-plane handshake / heartbeat paths
    (:func:`lwd_register_scramble_peer`); hitting this error means a wiring
    bug put a data-plane flight before the handshake completed.  Failing
    loudly here is the gate that keeps a seed mismatch from arriving as
    silent payload garbage.
    """


@dataclass(frozen=True, slots=True, kw_only=True)
class LwdPayloadScrambler:
    """Scramble / descramble of one hidden-state matrix with one seed.

    ``custom_factor`` is bound once at construction (the caller reads it
    from the shared config; an unset / empty value falls back to the
    default constant, so no fail-fast); the per-connection generation
    pairs live in an instance registry populated by the control plane,
    and the three per-flight factors are passed per call to
    :meth:`seed_for`.  The class is frozen and the seed path only reads
    the registry under its lock, so a single instance is safe to share
    between threads and between the virtual workers of one process.
    """

    #: Deployment-level factor -- identical on both peers (either the
    #: user-specified topology value or the built-in default constant).
    #: Prefer a mounted file over a command line or config blob so a real
    #: secret cannot leak into startup logs or version control.
    custom_factor: str

    #: (session_id, boot_id) generation pair per connection; written by
    #: the control-plane registration path, read by seed_for.  The frozen
    #: dataclass immutability covers the factor, not this runtime state.
    _peers: dict[LwdScramblePeerKey, tuple[str, str]] = field(
        init=False, compare=False, repr=False, default_factory=dict
    )
    _peers_lock: threading.Lock = field(
        init=False, compare=False, repr=False, default_factory=threading.Lock
    )

    # ---------------------------------------------------------------- construction
    def __post_init__(self) -> None:
        # Canonicalise once, at construction; an empty / whitespace-only
        # value selects the default constant so both peers align without
        # any configuration (the fallback carries no secrecy by design).
        custom_factor = _lwd_canonical_str(self.custom_factor)
        if not custom_factor:
            custom_factor = _LWD_DEFAULT_CUSTOM_FACTOR
        object.__setattr__(self, "custom_factor", custom_factor)

    # ------------------------------------------------------------ registry
    def register_peer(
        self, connection: LwdScramblePeerKey, *, session_id: str, boot_id: str
    ) -> None:
        """Register / refresh one connection's generation pair.

        Idempotent: repeated calls with the same pair (every heartbeat
        sends one) stay silent; a changed pair -- the peer process
        restarted -- rotates that connection's factors and logs at INFO.
        """
        pair = (
            _lwd_canonical_str(session_id),
            _lwd_canonical_str(boot_id),
        )
        with self._peers_lock:
            previous = self._peers.get(connection)
            if previous == pair:
                return
            self._peers[connection] = pair
        lwd_logger.info(
            "[LWD][scramble] peer generation %s: connection=%s session=%s boot=%s",
            "registered" if previous is None else "rotated",
            connection,
            pair[0],
            pair[1],
        )

    # ------------------------------------------------------------ derivation
    def seed_for(
        self,
        *,
        connection: LwdScramblePeerKey,
        channel: str,
        seqno: int | None,
        num_elements: int,
    ) -> int:
        """Derive the 64-bit seed of one flight.

        The four arguments belong to the LWD data plane and are identical on
        both peers for a given payload, so the seed is too:

        * ``connection`` -- the connection triple; its registered
          (session, boot) generation pair feeds the identity factors.
        * ``channel`` -- the physical direction (``"lwd_up"`` / ``"lwd_down"``).
        * ``seqno`` -- that channel's request-level sequence number, which
          increments by one per flight on both peers.
        * ``num_elements`` -- the payload size in bf16 elements; HCCL P2P
          requires both ends to match it exactly.

        Raises:
            LwdScramblePeerUnregisteredError: the connection has no
                registered generation pair (a flight before the handshake
                registered it).

        """
        with self._peers_lock:
            pair = self._peers.get(connection)
        if pair is None:
            raise LwdScramblePeerUnregisteredError(
                f"connection {connection} has no registered (session, boot) "
                "generation pair; the control-plane handshake must register "
                "a peer before any data-plane flight on its connection"
            )
        return _lwd_derive_seed(
            custom_factor=self.custom_factor,
            session_edge=pair[0],
            boot_cloud=pair[1],
            channel=channel,
            seqno=seqno,
            num_elements=num_elements,
        )

    # ------------------------------------------------------------ operators
    def scramble(self, t: Tensor, *, seed: int) -> Tensor:
        """Scramble one matrix in place; returns ``t``.

        Raises:
            ValueError: ``seed`` is not an int, ``t`` is not a 16-bit float
                tensor, or ``t`` is not contiguous.

        """
        return self._apply(t, seed=seed)

    def descramble(self, t: Tensor, *, seed: int) -> Tensor:
        """Exact inverse of :meth:`scramble`; ``seed`` must match.

        Same body on purpose: the transform is its own inverse, so a separate
        implementation could only ever be a place for the two to drift apart.
        """
        return self._apply(t, seed=seed)

    def _apply(self, t: Tensor, *, seed: int) -> Tensor:
        torch = _lwd_require_torch()
        k = _lwd_require_seed(seed)
        _lwd_require_scrambleable(t, torch)
        _lwd_xor_in_place(t, k, torch)
        return t

    # ------------------------------------------------------------ logging
    def __repr__(self) -> str:
        """Report only whether the factor is the default -- never the value."""
        is_default = self.custom_factor == _LWD_DEFAULT_CUSTOM_FACTOR
        return (
            f"LwdPayloadScrambler(custom_factor={'default' if is_default else 'user'})"
        )


_LWD_PROCESS_SCRAMBLER: LwdPayloadScrambler | None = None


def lwd_get_payload_scrambler(
    *, custom_factor: str | None = None
) -> LwdPayloadScrambler:
    """Return the process-wide instance, mirroring ``lwd_get_data_plane()``.

    The worker builds it once at startup with the deployment-level factor
    (an empty string selects the built-in default); the send/recv funnels
    fetch it with no arguments.  ``custom_factor=None`` is a pure query:
    only the first call must pass the factor explicitly.

    Only ``custom_factor`` lives here because it is the only factor fixed
    for the whole process.  Do not stash ``channel`` / ``seqno`` here:
    they are per flight; do not stash ``session_id`` / ``boot_id`` either:
    they are per connection and arrive via registration.
    """
    global _LWD_PROCESS_SCRAMBLER
    if _LWD_PROCESS_SCRAMBLER is None:
        if custom_factor is None:
            raise ValueError(
                "lwd_get_payload_scrambler: the first call must pass "
                "custom_factor (an empty string selects the default)"
            )
        _LWD_PROCESS_SCRAMBLER = LwdPayloadScrambler(custom_factor=custom_factor)
    elif custom_factor is not None:
        candidate = LwdPayloadScrambler(custom_factor=custom_factor)
        if candidate != _LWD_PROCESS_SCRAMBLER:
            raise ValueError(
                "lwd_get_payload_scrambler: already initialised with a "
                "different custom_factor; the process-wide instance is "
                "bound once"
            )
    return _LWD_PROCESS_SCRAMBLER


def lwd_payload_scrambler_initialized() -> bool:
    """True once the process-wide instance has been built (scramble is on)."""
    return _LWD_PROCESS_SCRAMBLER is not None


def lwd_register_scramble_peer(
    connection: LwdScramblePeerKey,
    *,
    session_id: str,
    boot_id: str,
) -> None:
    """Register a connection's generation pair on the process-wide instance.

    Called from the control-plane handshake / heartbeat paths.  A no-op
    while the scrambler is uninitialised (scramble disabled): nothing
    reads the registry then, and the callers must not have to know
    whether the feature is on.
    """
    if _LWD_PROCESS_SCRAMBLER is None:
        return
    _LWD_PROCESS_SCRAMBLER.register_peer(
        connection, session_id=session_id, boot_id=boot_id
    )
