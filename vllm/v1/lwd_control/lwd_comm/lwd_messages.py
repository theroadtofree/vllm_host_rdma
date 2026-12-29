# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Business messages of the LWD edge-cloud control plane.

Ported from the `prefill_only_chunked_prefill_mm` branch. Messages carry
scheduling metadata only; tensors travel on the data plane. The control link
treats them as opaque payloads.

Each message and range item carries an extra map. Decoders read its names
alongside the fixed fields, then decode values for known extra fields.
"""

import dataclasses
import json
from typing import Any, Literal, TypeAlias, TypeVar, cast

import msgspec
import regex as re

from vllm.lwd_logger import lwd_logger

T = TypeVar("T")
_LwdExtraMap: TypeAlias = dict[str, msgspec.Raw]

LWD_NOT_FINISHED = -1
"""`LwdC2eNotify.finish_reasons` value of a request still running."""

LWD_MIXED_STRUCTURED_OUTPUT_PROTOCOL = "mixed-grammar-handle-v1"
_LWD_MIXED_HANDLE_PATTERN = re.compile(r"\A(mgram|lgram)_([0-9a-f]{64})\Z")
LwdMixedBackend: TypeAlias = Literal["xgrammar", "guidance"]


def lwd_mixed_backend_from_handle(handle: str) -> LwdMixedBackend:
    match = _LWD_MIXED_HANDLE_PATTERN.fullmatch(handle)
    if match is None:
        raise ValueError("invalid mixed grammar handle")
    return "xgrammar" if match.group(1) == "mgram" else "guidance"


class LwdRangeItem(msgspec.Struct, gc=False):  # type: ignore[call-arg]
    """One request's prompt chunk inside a prefill batch."""

    request_id: str
    offset: int
    """Chunk start in the prompt; the cloud requires it to equal the number
    of tokens it has already computed for the request."""
    num_tokens: int
    is_refill: bool = False
    """Out-of-band embedding refill after cloud preemption."""
    prefix_nonce: int = 0
    """Generation of the request that owns this chunk."""
    extra: "_LwdExtraMap | LwdExtra | None" = None
    """An extra map on the wire, with typed values on each assembled item."""
    prompt_len: int = 0
    """Prompt length of the owning request, so the cloud engine can complete
    the hint geometry. Zero on legacy edges; the cloud engine then posts from
    its ledger once it tracks the range."""


class LwdRangeNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Edge -> cloud. Announces the chunks of one prefill batch.

    Duplicates are idempotent per (request_id, offset).
    """

    seqno: int
    """Batch number pairing the batch with its data-plane transfer."""
    items: list[LwdRangeItem] = []
    owner_epoch: int = 0
    """Engine connection epoch that owns this range and its UP receive."""
    extra: _LwdExtraMap | None = None


class LwdRequestNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Edge -> cloud. Registers a request before its prefill chunks.

    Sampling fields are the ones that change cloud-side token selection;
    detokenizer-level parameters such as stop strings stay on the edge.
    """

    request_id: str
    num_prompt_tokens: int
    max_tokens: int = 16
    block_hashes: list[bytes] = []
    """Full-block hash chain of the prompt for cloud prefix cache hits; empty
    makes the cloud hash locally."""
    prefix_nonce: int = 0
    """Nonzero while the edge waits for a matching LwdPrefixReadyNotify."""
    skip_reading_prefix_cache: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int | None = None
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    ignore_eos: bool = False
    stop_token_ids: list[int] = []
    min_tokens: int = 0
    eos_token_id: int | None = None
    """Resolved by the edge tokenizer; the cloud cannot derive it. None leaves
    `max_tokens` as the only stop condition on the cloud."""
    prefix_hit_tokens: int = 0
    """Exact prefix boundary trimmed by the edge after its gateway probe.

    Native nonce negotiation ignores this field and uses its reservation. The
    gateway path must consume the same snapshot at this boundary (or discard a
    stale reservation for a fail-open zero hit), never renegotiate the hit.
    With ``prefix_speculative`` the direct path reads it as the probe hit the
    edge enqueued at; the edge itself embeds from
    ``prefix_hit_tokens - prefix_replay_tokens``, and the cloud's native
    scheduler rewinds its reservation by the same window, so both sides start
    on the same row.
    """
    prefix_speculative: bool = False
    """The edge enqueued this request at ``prefix_hit_tokens`` minus the replay
    window without waiting for READY. The cloud then keeps its reservation at
    ``prefix_hit_tokens`` (truncating a larger one to it) and refills any rows
    below the edge's first row that are not cached, instead of letting READY
    re-negotiate the hit."""
    structured_outputs: str = ""
    """`lwd_encode_structured_outputs` wire JSON of the validated
    `StructuredOutputsParams`; empty for a plain request. The cloud rebuilds
    the params, compiles the grammar and applies the sampling bitmask. In mixed
    mode this is a raw grammar handle, and the edge waits for the cloud's
    grammar-ready status before scheduling the request."""
    reasoning_ended: bool | None = None
    """Initial reasoning-ended state computed by the edge frontend; the cloud
    seeds its grammar gate from this instead of defaulting to thinking=True."""
    reasoning_parser_kwargs: str = ""
    """JSON template arguments so the cloud and edge use the same grammar gate."""
    extra: _LwdExtraMap | None = None


def lwd_encode_structured_outputs(params: Any, *, mixed: bool = False) -> str:
    """Encode native params as an envelope or a mixed grammar as a raw handle."""
    if mixed:
        handle = (
            params
            if isinstance(params, str)
            else getattr(params, "serialized_grammar_handle", None)
        )
        if not isinstance(handle, str):
            raise ValueError("missing mixed grammar handle")
        lwd_mixed_backend_from_handle(handle)
        return handle
    data = dataclasses.asdict(params)
    backend = data.pop("_backend", None)
    data.pop("_backend_was_auto", None)
    return json.dumps({"fields": data, "backend": backend})


def lwd_decode_structured_outputs(
    payload: str, params_cls: type[T], *, mixed: bool = False
) -> T | None:
    """Rebuild native params or a raw mixed handle; None if plain."""
    if not payload:
        return None
    if mixed:
        backend = lwd_mixed_backend_from_handle(payload)
        params = cast(Any, params_cls)(serialized_grammar_handle=payload)
        cast(Any, params)._backend = backend
        return params
    try:
        envelope = json.loads(payload)
        fields = envelope["fields"]
        backend = envelope["backend"]
        if not isinstance(fields, dict):
            raise TypeError(f"fields must be a dict, got {type(fields).__name__}")
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"malformed structured_outputs payload {payload!r}") from exc
    try:
        params = params_cls(**fields)
    except TypeError as exc:
        raise ValueError(
            f"structured_outputs fields do not fit {params_cls}: {exc}"
        ) from exc
    # init=False private field: cannot ride the constructor, reattach here.
    cast(Any, params)._backend = backend
    return params


def lwd_encode_reasoning_parser_kwargs(kwargs: dict[str, Any] | None) -> str:
    """Wire JSON of a request's `reasoning_parser_kwargs`; empty when absent."""
    return "" if kwargs is None else json.dumps(kwargs)


def lwd_decode_reasoning_parser_kwargs(payload: str) -> dict[str, Any] | None:
    """Rebuild `reasoning_parser_kwargs` from the wire JSON; None when absent."""
    return None if not payload else json.loads(payload)


LWD_SAMPLING_FIELDS: tuple[tuple[str, object], ...] = (
    ("max_tokens", 16),
    ("temperature", 1.0),
    ("top_p", 1.0),
    ("top_k", 0),
    ("min_p", 0.0),
    ("seed", None),
    ("repetition_penalty", 1.0),
    ("presence_penalty", 0.0),
    ("frequency_penalty", 0.0),
    ("ignore_eos", False),
    ("stop_token_ids", []),
    ("min_tokens", 0),
)
"""(field, default) of the `SamplingParams` arguments `LwdRequestNotify`
carries; the edge packs and the cloud rebuilds them from this one table.
`eos_token_id` is not a `SamplingParams` argument and travels on its own."""
LWD_SAMPLING_DEFAULTS = dict(LWD_SAMPLING_FIELDS)


class LwdAbortNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Edge -> cloud. Aborts a request."""

    request_id: str
    prefix_nonce: int = 0
    """Generation to abort; zero is the legacy form."""
    extra: _LwdExtraMap | None = None


class LwdGenChainNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Edge -> cloud. Full prompt+generated hash chain; replaces prior chains."""

    request_id: str
    block_hashes: list[bytes] = []
    block_size: int = 0
    extra: _LwdExtraMap | None = None


class LwdFinishNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Edge -> cloud. Final full chain, usage counters and publish decision."""

    request_id: str
    prompt_tokens: int
    completion_tokens: int
    full_block_hashes: list[bytes] = []
    publish_cache: bool = True
    extra: _LwdExtraMap | None = None


class LwdCloudParamsNotify(  # type: ignore[call-arg]
    msgspec.Struct, gc=False, tag=True
):
    """Cloud -> edge. Scheduling limits both sides must agree on.

    A mismatch does not break the link: it makes the cloud hold prefills and
    serialize them behind decodes without any error, so the edge must check
    these against its own configuration before serving.
    """

    max_num_batched_tokens: int
    max_num_seqs: int
    num_speculative_tokens: int
    prefix_caching: bool = False
    hash_block_size: int = 0
    prefix_alignment_tokens: int = 0
    prefix_alignment_required: bool = False
    prefix_use_eagle: bool = False
    prefix_hash_block_size: int = 0
    extra: _LwdExtraMap | None = None
    prefix_replay_tokens: int = 0
    """Rows before a hit that the cloud re-feeds for bounded replay (MTP
    draft states). The edge predicts its embed start from it when it enqueues
    before READY, so both sides land on the same first row."""
    structured_output_protocol: str = ""
    structured_output_locked_backend: str = ""
    structured_output_lock_update: bool = False
    mixed_profile_id: str = ""
    grammar_profile_sha256: str = ""


class LwdGrammarChunkNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Edge -> cloud. One ordered chunk of a content-addressed artifact."""

    handle: str
    index: int
    total_bytes: int
    data: bytes
    extra: _LwdExtraMap | None = None
    request_id: str = ""
    prefix_nonce: int = 0


class LwdGrammarStatusNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Cloud -> edge. Grammar readiness or a request-scoped failure."""

    request_id: str
    prefix_nonce: int = 0
    error_code: str = ""
    locked_backend: str = ""
    error: str = ""
    extra: _LwdExtraMap | None = None


class LwdPrefixReadyNotify(  # type: ignore[call-arg]
    msgspec.Struct, gc=False, tag=True
):
    """Cloud -> edge. Result of one nonce-scoped prefix reservation."""

    request_id: str
    hit_tokens: int
    nonce: int
    error: str = ""
    replay_start: int = -1
    """First prompt row the edge must send for bounded replay; -1 when absent."""
    extra: _LwdExtraMap | None = None


class LwdRefillNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Cloud -> edge. Re-embed an absolute prompt range after preemption."""

    request_id: str
    start_row: int
    end_row: int
    prefix_nonce: int = 0
    """Request generation that requested this refill; zero is the legacy form."""
    extra: _LwdExtraMap | None = None


class LwdC2eNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Cloud -> edge. Metadata of one cloud step.

    Arrives before the step's hidden states so the edge can post a receive of
    the exact size. `hidden_num_elements == 0` finishes requests or settles
    errors without a DOWN frame.
    """

    hidden_num_elements: int
    top_id_ths: list[list[int]]
    num_accepted_tokens: list[int]
    req_ids: list[str]
    finish_reasons: list[int] = []
    """Per request, aligned with `req_ids`: `LWD_NOT_FINISHED` or a
    `FinishReason` value."""
    error_codes: list[str] = []
    """Per request, aligned with `req_ids`: the cloud `RequestError` code for
    requests that finished with an error; empty when none."""
    error_messages: list[str] = []
    """Per request, aligned with `error_codes`: the matching error detail."""
    down_seqno: int = -1
    """Channel sequence number of this step's DOWN hidden-state transfer; the
    edge pairs its receive with it."""
    prefix_nonces: list[int] = []
    """Generation of each request row, aligned with req_ids."""
    extra: _LwdExtraMap | None = None


class LwdSeqnoDiscardRequest(  # type: ignore[call-arg]
    msgspec.Struct, gc=False, tag=True
):
    """Ask the sender for metadata of every missing batch in [start, end)."""

    channel: str
    start_seqno: int
    end_seqno: int
    epoch: int = 0
    extra: _LwdExtraMap | None = None


class LwdSeqnoDiscardItem(msgspec.Struct, gc=False):  # type: ignore[call-arg]
    """Metadata of one seqno inside a recovery interval."""

    seqno: int
    state: str
    req_ids: list[str] = []
    prefix_nonces: list[int] = []
    hidden_num_elements: int = 0
    range_items: list[LwdRangeItem] = []


class LwdSeqnoDiscardResponse(  # type: ignore[call-arg]
    msgspec.Struct, gc=False, tag=True
):
    """A complete metadata answer for [start, end); omitted seqnos are unknown."""

    channel: str
    start_seqno: int
    end_seqno: int
    epoch: int = 0
    items: list[LwdSeqnoDiscardItem] = []
    extra: _LwdExtraMap | None = None


class LwdPing(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    probe_id: int
    extra: _LwdExtraMap | None = None


class LwdPong(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    probe_id: int
    extra: _LwdExtraMap | None = None


class LwdCloudHeartbeat(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Cloud -> edge. Liveness keepalive of one cloud DP rank.

    The edge keeps per-connection liveness accounts: no beat within the
    silent threshold (``LWD_PEER_PROGRESS_TIMEOUT_S``) is a
    silent verdict (the edge
    tears the data-plane
    links down and gates new requests until the next beat), and a
    ``boot_id`` change is a cloud restart verdict. The boot id is random
    per cloud process launch, i.e. the epoch of this DP rank."""

    boot_id: str
    extra: _LwdExtraMap | None = None


LwdEdgeToCloudMessage: TypeAlias = (
    LwdRequestNotify
    | LwdRangeNotify
    | LwdAbortNotify
    | LwdGenChainNotify
    | LwdFinishNotify
    | LwdSeqnoDiscardRequest
    | LwdSeqnoDiscardResponse
    | LwdPong
    | LwdGrammarChunkNotify
)
LwdCloudToEdgeMessage: TypeAlias = (
    LwdCloudParamsNotify
    | LwdCloudHeartbeat
    | LwdC2eNotify
    | LwdPrefixReadyNotify
    | LwdRefillNotify
    | LwdSeqnoDiscardResponse
    | LwdSeqnoDiscardRequest
    | LwdPing
    | LwdGrammarStatusNotify
)
LwdMessage: TypeAlias = LwdEdgeToCloudMessage | LwdCloudToEdgeMessage


# msgspec requires the in-memory struct and the wire map to have distinct
# shapes in LwdRangeItem.extra. The encoder always sends the map.
class LwdExtra(msgspec.Struct, gc=False, array_like=True):  # type: ignore[call-arg]
    """In-memory extra values, kept distinct from wire maps in the item type."""

    has_mrope: bool = False
    image_placeholder_spans: list[int] = []
    """Flattened `(start, length, token_id)` runs for cloud image routing."""
    mrope_positions: bytes = b""
    """Contiguous int64 [3, num_prompt_tokens] positions for the full prompt."""


_LWD_EDGE_TO_CLOUD_DECODER = msgspec.msgpack.Decoder(LwdEdgeToCloudMessage)
_LWD_CLOUD_TO_EDGE_DECODER = msgspec.msgpack.Decoder(LwdCloudToEdgeMessage)

# Maps each LwdExtra field name to a decoder for its raw MessagePack value.
_LWD_EXTRA_FIELD_DECODERS = {
    field.name: msgspec.msgpack.Decoder(field.type)
    for field in msgspec.structs.fields(LwdExtra)
}
# For each message or item type, maps allowed extra field names to their decoders.
_LWD_EXTRA_FIELDS: dict[
    type[LwdMessage | LwdRangeItem], dict[str, msgspec.msgpack.Decoder]
] = {
    LwdRequestNotify: {
        name: _LWD_EXTRA_FIELD_DECODERS[name]
        for name in ("image_placeholder_spans", "mrope_positions")
    },
    LwdRangeItem: {"has_mrope": _LWD_EXTRA_FIELD_DECODERS["has_mrope"]},
}


def _lwd_decode_extra(part: LwdMessage | LwdRangeItem) -> dict[str, Any]:
    fields = part.extra
    if not isinstance(fields, dict):
        block = "item extra" if isinstance(part, LwdRangeItem) else "extra"
        raise msgspec.ValidationError(f"Missing or invalid LWD {block} map")
    if not fields:
        return {}

    known_fields = _LWD_EXTRA_FIELDS.get(type(part))
    values: dict[str, Any] = {}
    # Scan field names even when this message has no known extras so deleted
    # fields are logged. Decode values only for fields that still exist.
    for name, raw in fields.items():
        decoder = known_fields.get(name) if known_fields is not None else None
        if decoder is None:
            lwd_logger.warning(
                "[comm] %s.extra: unknown field %r; skipped", type(part).__name__, name
            )
            continue
        values[name] = decoder.decode(raw)
    return values


def _lwd_extra_fields(
    part: LwdMessage | LwdRangeItem, extra: LwdExtra | None = None
) -> dict[str, Any]:
    value = part.extra if extra is None else extra
    known_fields = _LWD_EXTRA_FIELDS.get(type(part))
    if value is None or not known_fields:
        return {}
    if isinstance(value, LwdExtra):
        return {name: getattr(value, name) for name in known_fields}
    return {name: raw for name, raw in value.items() if name in known_fields}


def lwd_encode_message(
    message: LwdMessage,
    *,
    extra: LwdExtra | None = None,
) -> bytes:
    """Encode the fixed fields and extra maps together."""
    message_extra = _lwd_extra_fields(message, extra)
    if isinstance(message, LwdRangeNotify):
        items = [
            msgspec.structs.replace(item, extra=_lwd_extra_fields(item))
            for item in message.items
        ]
        message = msgspec.structs.replace(message, extra=message_extra, items=items)
    elif isinstance(message, LwdSeqnoDiscardResponse):
        items = []
        for item in message.items:
            range_items = [
                msgspec.structs.replace(range_item, extra=_lwd_extra_fields(range_item))
                for range_item in item.range_items
            ]
            items.append(msgspec.structs.replace(item, range_items=range_items))
        message = msgspec.structs.replace(message, extra=message_extra, items=items)
    else:
        message = msgspec.structs.replace(message, extra=message_extra)
    return msgspec.msgpack.encode(message)


def _lwd_decode_range_item_extras(message: LwdMessage) -> None:
    if isinstance(message, LwdRangeNotify):
        range_items = message.items
    elif isinstance(message, LwdSeqnoDiscardResponse):
        range_items = [
            range_item for item in message.items for range_item in item.range_items
        ]
    else:
        return
    for item in range_items:
        values = _lwd_decode_extra(item)
        item.extra = LwdExtra(**values) if values else None


def lwd_decode_edge_to_cloud(
    data: bytes | memoryview,
) -> tuple[LwdEdgeToCloudMessage, LwdExtra]:
    """Decode a cloud-bound message and the extra on each item, if present."""
    message = _LWD_EDGE_TO_CLOUD_DECODER.decode(data)
    extra = LwdExtra(**_lwd_decode_extra(message))
    # Raw values reference the received packet. Keep only the decoded values.
    message.extra = None
    _lwd_decode_range_item_extras(message)
    return message, extra


def lwd_decode_cloud_to_edge(
    data: bytes | memoryview,
) -> tuple[LwdCloudToEdgeMessage, LwdExtra]:
    """Decode an edge-bound message and its extra."""
    message = _LWD_CLOUD_TO_EDGE_DECODER.decode(data)
    values = _lwd_decode_extra(message)
    for name in _LWD_EXTRA_FIELDS.get(type(message), {}):
        if name not in values:
            raise msgspec.ValidationError(
                f"Missing LWD {type(message).__name__}.extra field {name!r}"
            )
    extra = LwdExtra(**values)
    message.extra = None
    _lwd_decode_range_item_extras(message)
    return message, extra
