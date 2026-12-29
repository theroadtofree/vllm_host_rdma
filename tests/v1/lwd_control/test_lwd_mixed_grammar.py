# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import json
import queue
from collections import deque
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.config.lwd import LwdConnectionId
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LwdCloudParamsNotify,
    LwdGrammarChunkNotify,
    LwdGrammarStatusNotify,
    LwdRequestNotify,
)
from vllm.v1.lwd_control.lwd_mixed.lwd_grammar_artifacts import (
    LwdGrammarArtifactError,
    LwdGrammarArtifactStore,
)
from vllm.v1.lwd_control.lwd_mixed.lwd_grammar_upload import (
    LwdGrammarUploadQueue,
)
from vllm.v1.request import Request


def _artifact(payload: bytes) -> tuple[str, bytes]:
    from mixed_tokenizer.codec import canonical_json

    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        value = payload.decode()
    payload_raw = canonical_json(value)
    digest = hashlib.sha256(payload_raw).hexdigest()
    envelope = canonical_json({"payload": value, "sha256": digest})
    return "mgram_" + digest, envelope


def _lgram_artifact() -> tuple[str, bytes]:
    from mixed_tokenizer.codec import canonical_json

    document = {
        "format": "llguidance-mixed-prepared-grammar-v1",
        "compiler_abi": "test-abi",
        "binding": {
            "profile_id": "profile-0",
            "artifact_sha256": "0" * 64,
            "permutation_commitment": "1" * 64,
        },
        "grammar": {"root": "yes"},
        "guidance": {},
        "payload_sha256": "2" * 64,
    }
    payload = canonical_json(document)
    return "lgram_" + hashlib.sha256(payload).hexdigest(), payload


def test_store_derives_memory_limits_from_custom_artifact_limit(tmp_path):
    limit = 40 * 1024 * 1024
    store = LwdGrammarArtifactStore(tmp_path, max_artifact_bytes=limit)

    assert store.max_reassembly_bytes >= 2 * limit
    assert store.max_cached_bytes >= limit


def test_store_rejects_self_consistent_envelope_under_wrong_handle(tmp_path):
    _, payload = _artifact(b"valid")
    store = LwdGrammarArtifactStore(tmp_path)

    with pytest.raises(LwdGrammarArtifactError, match="digest"):
        store.accept_chunk("edge-0", "mgram_" + "0" * 64, 0, len(payload), payload)


def test_store_accepts_raw_content_addressed_lgram(tmp_path):
    handle, payload = _lgram_artifact()
    store = LwdGrammarArtifactStore(tmp_path)

    assert store.accept_chunk("edge-0", handle, 0, len(payload), payload)
    assert store.contains(handle)
    assert (tmp_path / f"{handle}.json").read_bytes() == payload


def test_store_reassembles_and_publishes_content_addressed_artifact(tmp_path):
    handle, payload = _artifact(b'{"format":"test","payload":"grammar"}')
    store = LwdGrammarArtifactStore(tmp_path)

    assert not store.accept_chunk("edge-0", handle, 0, len(payload), payload[:9])
    assert store.accept_chunk("edge-0", handle, 1, len(payload), payload[9:])
    assert store.contains(handle)
    assert store.accept_chunk("edge-1", handle, 0, len(payload), payload)
    assert (tmp_path / f"{handle}.json").read_bytes() == payload


def test_store_rejects_digest_mismatch_without_publishing(tmp_path):
    handle, payload = _artifact(b"valid")
    store = LwdGrammarArtifactStore(tmp_path)

    with pytest.raises(LwdGrammarArtifactError, match="digest") as error:
        tampered = payload.replace(b"valid", b"VALID")
        store.accept_chunk("edge-0", handle, 0, len(tampered), tampered)

    assert error.value.error_code == "invalid_artifact"
    assert not store.contains(handle)


def test_store_rejects_noncontiguous_chunks_and_clears_failed_assembly(tmp_path):
    handle, payload = _artifact(b"abcdefgh")
    store = LwdGrammarArtifactStore(tmp_path)

    with pytest.raises(LwdGrammarArtifactError, match="index"):
        store.accept_chunk("edge-0", handle, 1, len(payload), payload[4:])
    assert store.accept_chunk("edge-0", handle, 0, len(payload), payload)


def test_store_enforces_artifact_limit_before_buffering(tmp_path):
    handle, payload = _artifact(b"too large")
    store = LwdGrammarArtifactStore(tmp_path, max_artifact_bytes=4)

    with pytest.raises(LwdGrammarArtifactError) as error:
        store.accept_chunk("edge-0", handle, 0, len(payload), payload)

    assert error.value.error_code == "too_large"
    assert not store.contains(handle)


def test_store_pin_replays_rejection_reason_instead_of_missing_handle(tmp_path):
    """The chunk pump keeps sending after a rejected chunk, so the failure
    only surfaces at pin time: it must name the real cause, not the file's
    absence."""
    handle, payload = _artifact(b"abcdefgh")
    store = LwdGrammarArtifactStore(tmp_path)

    with pytest.raises(LwdGrammarArtifactError, match="index"):
        store.accept_chunk("edge-0", handle, 3, len(payload), payload[2:])
    with pytest.raises(LwdGrammarArtifactError, match="index"):
        store.accept_chunk("edge-0", handle, 2, len(payload), payload[2:])

    with pytest.raises(LwdGrammarArtifactError) as error:
        store.pin("request-0", handle, "edge-0")

    assert error.value.error_code == "invalid_artifact"
    assert "index" in str(error.value)


def test_store_successful_upload_clears_recorded_rejection(tmp_path):
    handle, payload = _artifact(b"abcdefgh")
    store = LwdGrammarArtifactStore(tmp_path)

    with pytest.raises(LwdGrammarArtifactError, match="index"):
        store.accept_chunk("edge-0", handle, 1, len(payload), payload[4:])

    assert store.accept_chunk("edge-0", handle, 0, len(payload), payload)
    store.pin("request-0", handle, "edge-0")
    assert store._pins["request-0"] == ("edge-0", handle)


def test_store_evicts_only_unpinned_lru_entries(tmp_path):
    first_handle, first = _artifact(b"first")
    second_handle, second = _artifact(b"second")
    store = LwdGrammarArtifactStore(tmp_path, max_cached_bytes=120)
    store.accept_chunk("edge-0", first_handle, 0, len(first), first)
    store.pin("request-0", first_handle)
    store.accept_chunk("edge-0", second_handle, 0, len(second), second)
    store.evict()

    assert store.contains(first_handle)
    assert not store.contains(second_handle)
    store.release("request-0")
    third_handle, third = _artifact(b"third!!")
    store.accept_chunk("edge-0", third_handle, 0, len(third), third)
    assert not store.contains(first_handle)
    assert store.contains(third_handle)


def test_upload_pump_observes_backpressure_and_sends_request_last():
    handle, payload = _artifact(b"abcdefgh")
    chunks = []
    requests = []
    sender_results = iter((True, False, True, True))

    def send_chunk(*args: object) -> bool:
        chunks.append(args)
        return next(sender_results)

    def send_request(*args: object) -> bool:
        requests.append(args)
        return True

    uploads = LwdGrammarUploadQueue(
        send_chunk=send_chunk,
        send_request=send_request,
        chunk_size=len(payload) // 2 + 1,
    )
    uploads.submit("cloud-0", "request-0", handle, payload)

    assert uploads.pump(max_chunks=3) == 1
    assert requests == []
    assert [chunk[3] for chunk in chunks] == [0, 1]
    assert uploads.pump(max_chunks=3) == 1
    assert [chunk[3] for chunk in chunks] == [0, 1, 1]
    assert requests == [("cloud-0", "request-0", handle)]

    uploads.submit("cloud-0", "request-1", handle, payload)
    assert uploads.pump() == 0
    assert requests[-1] == ("cloud-0", "request-1", handle)


def test_upload_retries_only_request_notify_under_backpressure():
    handle, payload = _artifact(b"abcdefgh")
    chunks = []
    requests = []
    request_results = iter((False, True, True))

    def send_chunk(*args: object) -> bool:
        chunks.append(args)
        return True

    def send_request(*args: object) -> bool:
        requests.append(args)
        return next(request_results)

    uploads = LwdGrammarUploadQueue(
        send_chunk=send_chunk,
        send_request=send_request,
        chunk_size=len(payload) // 2 + 1,
    )
    uploads.submit("cloud-0", "request-0", handle, payload)

    assert uploads.pump(max_chunks=3) == 2
    assert uploads.pending
    assert len(chunks) == 2
    assert requests == [("cloud-0", "request-0", handle)]

    assert uploads.pump() == 0
    assert not uploads.pending
    assert len(chunks) == 2
    assert requests == [("cloud-0", "request-0", handle)] * 2

    uploads.submit("cloud-0", "request-1", handle, payload)
    assert not uploads.pending
    assert uploads.pump() == 0
    assert len(chunks) == 2
    assert len(requests) == 3


def _remote_request(request_id: str, *, nonce: int = 0) -> Request:
    request = Request(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(
            structured_outputs=StructuredOutputsParams(regex="[a-z]+")
        ),
        pooling_params=None,
    )
    request.lwd_prefix_nonce = nonce
    structured = request.structured_output_request
    assert structured is not None
    structured.wait_for_remote_grammar(30.0)
    return request


def test_edge_controller_sends_artifact_then_applies_matching_ready(tmp_path):
    from vllm.v1.lwd_control.lwd_mixed.lwd_edge_mixed import (
        LwdEdgeMixedGrammar,
    )

    connection = LwdConnectionId(0, 0, 0)
    clouds = {connection: _cloud_params()}
    sent = []

    def send(*args: object) -> bool:
        sent.append(args)
        return True

    controller = LwdEdgeMixedGrammar(
        planner=_planner(tmp_path),
        cloud_params=clouds,
        send=send,
        chunk_size=1024,
    )
    request = _remote_request("request-0", nonce=7)
    planned = controller.prepare(request, connection)
    notify = LwdRequestNotify(request.request_id, 3, prefix_nonce=7)

    controller.submit(request, connection, planned.payload, notify)
    controller.pump()

    assert isinstance(sent[0][1], LwdGrammarChunkNotify)
    assert sent[0][1].request_id == request.request_id
    assert sent[0][1].prefix_nonce == 7
    assert sent[-1][1] is notify
    assert sent[-1][1].structured_outputs == planned.handle
    assert not controller.pending
    assert not request.structured_output_request.is_grammar_ready
    controller.handle_status(
        connection,
        LwdGrammarStatusNotify(request.request_id, prefix_nonce=7),
        {request.request_id: request},
    )
    assert request.structured_output_request.is_grammar_ready


def test_edge_prepare_binds_the_replay_matcher_to_the_same_handle(tmp_path):
    from vllm.v1.lwd_control.lwd_mixed.lwd_edge_mixed import LwdEdgeMixedGrammar

    class ReplayRuntime:
        def __init__(self):
            self.grammar = object()
            self.handle = None
            self.closed = False

        def compile(self, request, planned):
            self.handle = planned.handle
            return self.grammar

        def close(self):
            self.closed = True

    replay = ReplayRuntime()
    planner = _planner(tmp_path)
    controller = LwdEdgeMixedGrammar(
        planner=planner,
        replay=replay,
        cloud_params={LwdConnectionId(0, 0, 0): _cloud_params()},
        send=lambda *args: True,
    )
    request = _remote_request("request-0")

    planned = controller.prepare(request, LwdConnectionId(0, 0, 0))

    structured = request.structured_output_request
    assert structured is not None
    assert structured.replay_grammar is replay.grammar
    assert replay.handle == planned.handle
    controller.close()
    assert replay.closed
    assert planner.factory.closed


def test_edge_prepare_fails_before_upload_without_a_replay_matcher(tmp_path):
    from vllm.v1.lwd_control.lwd_mixed.lwd_edge_mixed import LwdEdgeMixedGrammar
    from vllm.v1.lwd_control.lwd_mixed.lwd_trusted_planner import LwdMixedGrammarError

    class BrokenReplay:
        def compile(self, request, planned):
            raise RuntimeError("matcher import failed")

        def close(self):
            pass

    controller = LwdEdgeMixedGrammar(
        planner=_planner(tmp_path),
        replay=BrokenReplay(),
        cloud_params={LwdConnectionId(0, 0, 0): _cloud_params()},
        send=lambda *args: True,
    )

    with pytest.raises(LwdMixedGrammarError) as error:
        controller.prepare(_remote_request("request-0"), LwdConnectionId(0, 0, 0))

    assert error.value.error_code == "replay_compile_error"
    assert "matcher import failed" in str(error.value)
    assert not controller.pending


def test_edge_controller_lock_error_updates_only_the_cloud_dp(tmp_path):
    from vllm.v1.lwd_control.lwd_mixed.lwd_edge_mixed import (
        LwdEdgeMixedGrammar,
    )

    selected = LwdConnectionId(0, 0, 0)
    sibling = LwdConnectionId(0, 0, 1)
    clouds = {selected: _cloud_params(), sibling: _cloud_params()}
    controller = LwdEdgeMixedGrammar(
        planner=_planner(tmp_path),
        cloud_params=clouds,
        send=lambda *args: True,
    )
    request = _remote_request("request-0", nonce=3)
    stale = _remote_request("stale", nonce=1)

    controller.handle_status(
        selected,
        LwdGrammarStatusNotify(
            request.request_id,
            prefix_nonce=3,
            error_code="backend_locked",
            locked_backend="guidance",
            error="cloud selected another backend",
        ),
        {request.request_id: request, stale.request_id: stale},
    )
    controller.handle_status(
        selected,
        LwdGrammarStatusNotify(stale.request_id, prefix_nonce=2, error="stale"),
        {request.request_id: request, stale.request_id: stale},
    )

    assert clouds[selected].structured_output_locked_backend == "guidance"
    assert clouds[sibling].structured_output_locked_backend == ""
    error = request.structured_output_request.grammar
    assert isinstance(error, Exception)
    assert "locked_backend=guidance" in str(error)
    assert stale.structured_output_request.grammar is None


def test_edge_controller_learns_lock_without_matching_request(tmp_path):
    """A backend_locked echo still updates routing when its request is gone.

    The lock is cloud-DP-scoped and never flips, so a late or dropped-request
    status is still authoritative for the next request's compilation line."""
    from vllm.v1.lwd_control.lwd_mixed.lwd_edge_mixed import (
        LwdEdgeMixedGrammar,
    )

    connection = LwdConnectionId(0, 0, 0)
    clouds = {connection: _cloud_params()}
    controller = LwdEdgeMixedGrammar(
        planner=_planner(tmp_path),
        cloud_params=clouds,
        send=lambda *args: True,
    )

    assert not controller.handle_status(
        connection,
        LwdGrammarStatusNotify(
            "gone",
            prefix_nonce=9,
            error_code="backend_locked",
            locked_backend="xgrammar",
            error="request requires guidance, but cloud DP locked xgrammar",
        ),
        {},
    )

    assert clouds[connection].structured_output_locked_backend == "xgrammar"


class _TrustedFactory:
    def __init__(self, output_dir: Path, backend: str = "auto") -> None:
        from mixed_tokenizer.trusted_constraints import GrammarSpec

        self.output_dir = output_dir
        self.backend = backend
        self.calls: list[tuple[GrammarSpec, str | None, str | None]] = []
        self.closed = False

    def close(self):
        self.closed = True

    def compile(self, spec, *, route):
        backend = route.backend or self.backend
        if backend == "auto":
            backend = "xgrammar"
        if backend == "guidance":
            handle, payload = _lgram_artifact()
        else:
            handle, payload = _artifact(f"{backend}:{spec.kind}".encode())
        path = self.output_dir / f"{handle}.json"
        path.write_bytes(payload)
        self.calls.append((spec, route.backend, route.target))
        return {"handle": handle, "path": str(path), "backend": backend}


def test_edge_controller_close_releases_trusted_compiler(tmp_path):
    from vllm.v1.lwd_control.lwd_mixed.lwd_edge_mixed import LwdEdgeMixedGrammar

    planner = _planner(tmp_path)
    controller = LwdEdgeMixedGrammar(
        planner=planner, cloud_params={}, send=lambda *args: True
    )

    controller.close()

    assert planner.factory.closed


def _cloud_params(*, locked: str = "", profile: str = "profile-0"):
    return LwdCloudParamsNotify(
        max_num_batched_tokens=8192,
        max_num_seqs=16,
        num_speculative_tokens=0,
        structured_output_protocol="mixed-grammar-handle-v1",
        structured_output_locked_backend=locked,
        mixed_profile_id=profile,
        grammar_profile_sha256="profile-digest-0",
    )


def _planner(
    tmp_path: Path,
    backend: str = "auto",
    *,
    disable_any_whitespace: bool = False,
    max_artifact_bytes: int = 16 * 1024 * 1024,
):
    from vllm.v1.lwd_control.lwd_mixed.lwd_trusted_planner import (
        LwdTrustedGrammarPlanner,
    )

    return LwdTrustedGrammarPlanner(
        factory=_TrustedFactory(tmp_path, backend),
        backend=backend,
        profile_id="profile-0",
        profile_sha256="profile-digest-0",
        disable_any_whitespace=disable_any_whitespace,
        max_artifact_bytes=max_artifact_bytes,
    )


def test_guidance_compiles_legacy_and_modern_structural_tags():
    import llguidance
    from mixed_tokenizer.llguidance_build import serialize_llguidance_grammar

    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "enum": ["get_weather"]},
            "arguments": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
        "required": ["name", "arguments"],
        "additionalProperties": False,
    }
    legacy = {
        "triggers": ["<tool_call>"],
        "structures": [
            {"begin": "<tool_call>", "schema": schema, "end": "</tool_call>"}
        ],
    }
    modern = {
        "type": "structural_tag",
        "format": {
            "type": "tag",
            "begin": "<tool_call>",
            "content": {"type": "json_schema", "json_schema": schema},
            "end": "</tool_call>",
        },
    }

    for source in (legacy, modern):
        serialized = serialize_llguidance_grammar(
            "structural_tag", json.dumps(source), {}
        )
        assert not llguidance.LLMatcher.validate_grammar(serialized)
        if source is modern:
            from vllm.v1.structured_output.backend_guidance import (
                serialize_guidance_grammar,
            )
            from vllm.v1.structured_output.backend_types import (
                StructuredOutputOptions,
            )

            native = serialize_guidance_grammar(
                StructuredOutputOptions.STRUCTURAL_TAG,
                json.dumps(source),
                True,
                False,
            )
            assert serialized == native


def test_planner_combines_server_and_request_whitespace_options(tmp_path):
    server_compact = _planner(tmp_path, disable_any_whitespace=True)
    request_compact = _planner(tmp_path)

    server_compact.plan(
        StructuredOutputsParams(json={"type": "object"}),
        "cloud-0-dp-0",
        _cloud_params(),
    )
    request_compact.plan(
        StructuredOutputsParams(json={"type": "object"}, disable_any_whitespace=True),
        "cloud-0-dp-0",
        _cloud_params(),
    )

    for planner in (server_compact, request_compact):
        spec = planner.factory.calls[0][0]
        assert spec.frontend_options["any_whitespace"] is False
        assert spec.frontend_options["separators"] == [",", ":"]


def test_planner_rejects_oversized_artifact_before_changing_request(tmp_path):
    from vllm.v1.lwd_control.lwd_mixed.lwd_trusted_planner import (
        LwdMixedGrammarError,
    )

    planner = _planner(tmp_path, max_artifact_bytes=4)
    params = StructuredOutputsParams(regex="[a-z]+")

    with pytest.raises(LwdMixedGrammarError) as error:
        planner.plan(params, "cloud-0-dp-0", _cloud_params())

    assert error.value.error_code == "too_large"
    assert params.regex == "[a-z]+"
    assert params.serialized_grammar_handle is None


def test_planner_uses_native_auto_route_and_replaces_constraint(tmp_path):
    planner = _planner(tmp_path)
    params = StructuredOutputsParams(regex="[a-z]+")

    planned = planner.plan(params, "cloud-0-dp-0", _cloud_params())

    assert planned.backend == "xgrammar"
    assert json.loads(planned.payload)["payload"] == "xgrammar:regex"
    assert params.serialized_grammar_handle == planned.handle
    assert params.regex is None
    assert params._backend == "xgrammar"
    spec, route_backend, target = planner.factory.calls[0]
    assert (spec.kind, spec.source) == ("regex", "[a-z]+")
    assert route_backend is None
    assert target == "cloud-0-dp-0"


def test_planner_follows_cloud_dp_lock_per_request(tmp_path):
    planner = _planner(tmp_path)
    params = StructuredOutputsParams(choice=["yes", "no"])

    planned = planner.plan(params, "cloud-0-dp-1", _cloud_params(locked="guidance"))

    assert planned.backend == "guidance"
    assert params._backend == "guidance"
    _, route_backend, target = planner.factory.calls[0]
    assert route_backend == "guidance"
    assert target == "cloud-0-dp-1"


@pytest.mark.parametrize(
    ("backend", "cloud", "locked_backend"),
    [
        ("guidance", _cloud_params(locked="xgrammar"), "xgrammar"),
        ("auto", _cloud_params(profile="other-profile"), ""),
        ("auto", _cloud_params(locked="outlines"), "outlines"),
    ],
)
def test_planner_rejects_incompatible_cloud_before_compiling(
    tmp_path, backend, cloud, locked_backend
):
    from vllm.v1.lwd_control.lwd_mixed.lwd_trusted_planner import (
        LwdMixedGrammarError,
    )

    planner = _planner(tmp_path, backend)
    with pytest.raises(LwdMixedGrammarError) as error:
        planner.plan(StructuredOutputsParams(regex="a+"), "cloud-0-dp-0", cloud)

    assert error.value.locked_backend == locked_backend
    assert planner.factory.calls == []


def test_planner_wraps_compiler_failure_with_cloud_lock(tmp_path):
    from vllm.v1.lwd_control.lwd_mixed.lwd_trusted_planner import (
        LwdMixedGrammarError,
    )

    class _FailingFactory(_TrustedFactory):
        def compile(self, spec, *, route):
            raise RuntimeError("compiler unavailable")

    planner = _planner(tmp_path)
    planner.factory = _FailingFactory(tmp_path)

    with pytest.raises(LwdMixedGrammarError) as error:
        planner.plan(
            StructuredOutputsParams(regex="a+"),
            "cloud-0-dp-0",
            _cloud_params(locked="guidance"),
        )

    assert error.value.error_code == "compile_error"
    assert error.value.locked_backend == "guidance"
    assert "compiler unavailable" in str(error.value)


def test_edge_controller_connection_reset_forgets_uploaded_handles(tmp_path):
    from vllm.v1.lwd_control.lwd_mixed.lwd_edge_mixed import (
        LwdEdgeMixedGrammar,
    )

    connection = LwdConnectionId(0, 0, 0)
    sent = []

    def send(*args: object) -> bool:
        sent.append(args)
        return True

    controller = LwdEdgeMixedGrammar(
        planner=_planner(tmp_path),
        cloud_params={connection: _cloud_params()},
        send=send,
    )
    first = _remote_request("first")
    planned = controller.prepare(first, connection)
    controller.submit(first, connection, planned.payload, LwdRequestNotify("first", 3))
    controller.pump()
    sent.clear()

    controller.clear_connection(connection)
    second = _remote_request("second")
    controller.prepare(second, connection)
    controller.submit(
        second,
        connection,
        planned.payload,
        LwdRequestNotify("second", 3),
    )
    controller.pump()

    assert isinstance(sent[0][1], LwdGrammarChunkNotify)
    assert isinstance(sent[-1][1], LwdRequestNotify)
    assert sent[-1][1].structured_outputs == planned.handle


class _CloudManager:
    def __init__(self, locked_backend: str = "") -> None:
        self.locked_backend = locked_backend or None


def _cloud_controller(
    tmp_path: Path,
    *,
    backend: str = "auto",
    locked_backend: str = "",
    max_artifact_bytes: int = 16 * 1024 * 1024,
):
    from vllm.v1.lwd_control.lwd_mixed.lwd_cloud_mixed import (
        LwdCloudMixedGrammar,
    )

    return LwdCloudMixedGrammar(
        store=LwdGrammarArtifactStore(tmp_path, max_artifact_bytes=max_artifact_bytes),
        configured_backend=backend,
        manager=_CloudManager(locked_backend),
        profile_id="profile-0",
        profile_sha256="profile-digest-0",
    )


def test_cloud_pin_rejects_missing_handle_without_retransmission(tmp_path):
    from vllm.v1.lwd_control.lwd_mixed.lwd_trusted_planner import (
        LwdMixedGrammarError,
    )

    controller = _cloud_controller(tmp_path)
    handle, _ = _artifact(b"not-uploaded")

    with pytest.raises(LwdMixedGrammarError) as error:
        controller.pin("e0-request", handle, "edge-0")

    assert error.value.error_code == "missing_handle"
    assert not controller.pending


def test_cloud_pin_enforces_explicit_backend_before_cache_lookup(tmp_path):
    from vllm.v1.lwd_control.lwd_mixed.lwd_trusted_planner import (
        LwdMixedGrammarError,
    )

    controller = _cloud_controller(tmp_path, backend="guidance")
    handle, _ = _artifact(b"xgrammar")

    with pytest.raises(LwdMixedGrammarError) as error:
        controller.pin("e0-request", handle, "edge-0")

    assert error.value.error_code == "backend_mismatch"
    assert error.value.locked_backend == "guidance"


def test_cloud_poll_reports_ready_once_and_releases_request_pin(tmp_path):
    from concurrent.futures import Future

    from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer

    controller = _cloud_controller(tmp_path)
    handle, payload = _artifact(b"compiled")
    controller.store.accept_chunk("edge-0", handle, 0, len(payload), payload)
    controller.pin("e0-request", handle, "edge-0")
    request = Request(
        request_id="e0-request",
        prompt_token_ids=[],
        sampling_params=SamplingParams(
            structured_outputs=StructuredOutputsParams(serialized_grammar_handle=handle)
        ),
        pooling_params=None,
    )
    request.lwd_prefix_nonce = 9
    future = Future[object]()
    request.structured_output_request.grammar = future
    peer = LwdPeer(0, 0)
    controller.track(peer, request)

    assert controller.poll() == []
    future.set_result(object())
    completed = controller.poll()

    assert len(completed) == 1
    completed_peer, status = completed[0]
    assert completed_peer == peer
    assert status.request_id == "request"
    assert status.prefix_nonce == 9
    assert status.error == ""
    assert controller.poll() == []
    controller.release("e0-request")
    assert not controller.pending


def test_cloud_poll_returns_request_scoped_compile_error(tmp_path):
    from concurrent.futures import Future

    from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer

    controller = _cloud_controller(tmp_path, locked_backend="xgrammar")
    handle, payload = _artifact(b"compiled")
    controller.store.accept_chunk("edge-0", handle, 0, len(payload), payload)
    controller.pin("e0-request", handle, "edge-0")
    request = Request(
        request_id="e0-request",
        prompt_token_ids=[],
        sampling_params=SamplingParams(
            structured_outputs=StructuredOutputsParams(serialized_grammar_handle=handle)
        ),
        pooling_params=None,
    )
    future = Future[object]()
    future.set_exception(ValueError("bad grammar"))
    request.structured_output_request.grammar = future
    controller.track(LwdPeer(0, 0), request)

    _, status = controller.poll()[0]

    assert status.error_code == "compile_error"
    assert status.locked_backend == "xgrammar"
    assert "bad grammar" in status.error
    assert not controller.pending


def test_cloud_poll_maps_async_backend_conflict_to_lock_status(tmp_path):
    from concurrent.futures import Future

    from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer

    controller = _cloud_controller(tmp_path, locked_backend="xgrammar")
    handle, _ = _artifact(b"compiled")
    request = Request(
        request_id="e0-request",
        prompt_token_ids=[],
        sampling_params=SamplingParams(
            structured_outputs=StructuredOutputsParams(serialized_grammar_handle=handle)
        ),
        pooling_params=None,
    )
    future = Future[object]()
    future.set_exception(
        ValueError("request resolved to guidance; locked_backend=xgrammar")
    )
    request.structured_output_request.grammar = future
    controller.track(LwdPeer(0, 0), request)

    _, status = controller.poll()[0]

    assert status.error_code == "backend_locked"
    assert status.locked_backend == "xgrammar"


def test_cloud_connection_reset_releases_all_request_ownership(tmp_path):
    from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer

    controller = _cloud_controller(tmp_path)
    handle, payload = _artifact(b"compiled")
    controller.store.accept_chunk("edge-0", handle, 0, len(payload), payload)
    controller.pin("e0-request", handle, "edge-0")
    controller.track(LwdPeer(0, 0), _remote_request("e0-request"))

    controller.clear_connection("edge-0")

    assert not controller.pending
    assert controller._connections == {}
    assert controller.store._pins == {}


def _cloud_engine(controller):
    import queue
    from types import SimpleNamespace

    from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_engine import (
        LwdCloudEngineCoreMixin,
    )
    from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_ledger import (
        LwdCloudLedger,
    )

    engine = LwdCloudEngineCoreMixin.__new__(LwdCloudEngineCoreMixin)
    engine.lwd_config = SimpleNamespace(
        instance_id=0, topology=SimpleNamespace(dynamic_membership=False)
    )
    engine._lwd_mixed = controller
    engine._lwd_membership_runtime = None
    engine.input_queue = queue.Queue()
    engine.scheduler = SimpleNamespace(requests={})
    engine._lwd_ledger = LwdCloudLedger(engine.scheduler)
    engine._lwd_connection_epochs = {}
    engine._lwd_prompt_offsets = {}
    engine._lwd_up_progress = {}
    engine._lwd_request_deadlines = {}
    return engine


def _cloud_lock_engine(tmp_path: Path, backend: str = "auto"):
    controller = _cloud_controller(tmp_path, backend=backend)
    engine = _cloud_engine(controller)
    engine.structured_output_manager = controller.manager
    engine._lwd_cloud_params = _cloud_params()
    engine._lwd_edges = set()
    engine._lwd_seen_connections = set()
    engine._lwd_mixed_notified_backends = {}
    engine._lwd_peer_generations = {}
    engine._lwd_up_recovery = SimpleNamespace(reset=lambda _connection: None)
    engine._lwd_down_metadata = {}
    engine._lwd_down_metadata_times = {}
    engine._lwd_discarded_seqnos = {}
    engine._lwd_deferred_down_errors = {}
    engine._lwd_retire_connection_requests = Mock()
    engine._lwd_reset_host_peer = lambda _connection: None
    engine._lwd_sync_connection_owner_epoch = lambda _connection: True
    sent = []
    engine._lwd_send_until_queued = lambda peer, message: sent.append((peer, message))
    return engine, controller, sent


def test_cloud_registration_advertises_explicit_backend_before_first_request(tmp_path):
    from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer

    engine, _, sent = _cloud_lock_engine(tmp_path, backend="guidance")
    peer = LwdPeer("edge-0", 0)

    engine._lwd_handle_peer_registered(peer, session_id="session", boot_id="boot")

    assert len(sent) == 1
    assert sent[0] == (peer, _cloud_params(locked="guidance"))


def test_cloud_broadcasts_auto_backend_lock_once_per_registered_peer(tmp_path):
    from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer

    engine, controller, sent = _cloud_lock_engine(tmp_path)
    first = LwdPeer("edge-0", 0)
    second = LwdPeer("edge-1", 0)
    engine._lwd_handle_peer_registered(first, session_id="session-0", boot_id="boot")
    engine._lwd_handle_peer_registered(second, session_id="session-1", boot_id="boot")
    assert [message.structured_output_locked_backend for _, message in sent] == [
        "",
        "",
    ]

    controller.manager.locked_backend = "xgrammar"
    engine._lwd_poll_mixed_grammar()

    assert len(sent) == 4
    assert {
        (peer, message.structured_output_locked_backend) for peer, message in sent[2:]
    } == {
        (first, "xgrammar"),
        (second, "xgrammar"),
    }
    engine._lwd_poll_mixed_grammar()
    assert len(sent) == 4

    late = LwdPeer("edge-2", 0)
    engine._lwd_handle_peer_registered(late, session_id="session-2", boot_id="boot")
    assert sent[-1] == (late, _cloud_params(locked="xgrammar"))
    engine._lwd_poll_mixed_grammar()
    assert len(sent) == 5


def test_edge_lock_update_preserves_inflight_artifact_upload(tmp_path):
    import threading

    import msgspec

    from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
        LwdEdgeEngineCore,
    )
    from vllm.v1.lwd_control.control_edge_scheduler.lwd_heartbeat import (
        LwdHeartbeatMonitor,
    )
    from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer
    from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
        LwdExtra,
        lwd_decode_cloud_to_edge,
        lwd_encode_message,
    )
    from vllm.v1.lwd_control.lwd_mixed.lwd_edge_mixed import LwdEdgeMixedGrammar

    connection = LwdConnectionId(0, 0, 0)
    clouds = {connection: _cloud_params()}
    controller = LwdEdgeMixedGrammar(
        planner=_planner(tmp_path), cloud_params=clouds, send=lambda *args: True
    )
    handle, payload = _artifact(b"inflight")
    request = Request(
        request_id="inflight",
        prompt_token_ids=[],
        sampling_params=SamplingParams(
            structured_outputs=StructuredOutputsParams(serialized_grammar_handle=handle)
        ),
        pooling_params=None,
    )
    controller.submit(request, connection, payload, LwdRequestNotify("inflight", 0))
    assert controller.pending

    engine = object.__new__(LwdEdgeEngineCore)
    connections = [SimpleNamespace(cloud_id=0, dp_idx=0, connection_id=connection)]
    engine.lwd_config = SimpleNamespace(
        connections=connections,
        initial_connections=connections,
        topology=SimpleNamespace(
            dynamic_membership=False, is_static_edge_share_plan=False
        ),
    )
    engine._lwd_draining_connections = set()
    engine._lwd_runtime_connections = {}
    engine._lwd_mixed = controller
    engine._lwd_cloud_params = clouds
    engine._lwd_cloud_params_received = threading.Event()
    engine._lwd_heartbeat = LwdHeartbeatMonitor(10.0, 1.0)
    engine.scheduler = SimpleNamespace(lwd_update_cloud_params=lambda *args: None)
    engine._lwd_adopt_cloud = lambda *args: None
    peer = LwdPeer(0, 0)

    wire = msgspec.msgpack.decode(lwd_encode_message(_cloud_params(locked="xgrammar")))
    wire["structured_output_lock_update"] = True
    message, extra = lwd_decode_cloud_to_edge(msgspec.msgpack.encode(wire))
    assert engine._lwd_dispatch_message(peer, message, extra)

    assert controller.pending
    assert clouds[connection].structured_output_locked_backend == "xgrammar"
    registration = msgspec.structs.replace(message, structured_output_lock_update=False)
    engine._lwd_dispatch_message(peer, registration, LwdExtra())
    assert not controller.pending


def test_cloud_chunk_dispatch_only_queues_for_engine_thread(tmp_path):
    from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer

    controller = _cloud_controller(tmp_path)
    engine = _cloud_engine(controller)
    handle, payload = _artifact(b"queued")
    notify = LwdGrammarChunkNotify(handle, 0, len(payload), payload)
    from vllm.v1.lwd_control.lwd_comm.lwd_messages import LwdExtra

    assert engine._lwd_dispatch_message(LwdPeer(0, 0), notify, LwdExtra())
    assert not controller.store.contains(handle)
    _, queued = engine.input_queue.get_nowait()
    assert queued[1] == notify


def test_cloud_invalid_chunk_returns_request_scoped_status(tmp_path):
    from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer
    from vllm.v1.lwd_control.lwd_comm.lwd_messages import LwdExtra

    controller = _cloud_controller(tmp_path, max_artifact_bytes=4)
    engine = _cloud_engine(controller)
    peer = LwdPeer(0, 0)
    handle, payload = _artifact(b"too large")
    notify = LwdGrammarChunkNotify(
        handle,
        0,
        len(payload),
        payload,
        request_id="request",
        prefix_nonce=17,
    )
    sent = []
    failures: list[str] = []
    engine._lwd_send_until_queued = lambda peer, status: sent.append((peer, status))
    engine._lwd_fail = failures.append

    engine._lwd_handle_edge_message(peer, notify, LwdExtra())

    assert failures == []
    assert sent[0][0] == peer
    status = sent[0][1]
    assert status.request_id == "request"
    assert status.prefix_nonce == 17
    assert status.error_code == "too_large"


def test_cloud_interleaved_cold_uploads_are_isolated_by_request(tmp_path):
    from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer
    from vllm.v1.lwd_control.lwd_comm.lwd_messages import LwdExtra

    controller = _cloud_controller(tmp_path)
    engine = _cloud_engine(controller)
    peer = LwdPeer(0, 0)
    handle, payload = _artifact(b"concurrent-cold-upload")
    split = len(payload) // 2
    sent = []
    engine._lwd_send_until_queued = lambda peer, status: sent.append(status)
    chunks = [
        LwdGrammarChunkNotify(
            handle,
            index,
            len(payload),
            payload[:split] if index == 0 else payload[split:],
            request_id=f"request-{request_name}",
            prefix_nonce=nonce,
        )
        for request_name, nonce, index in (
            ("a", 11, 0),
            ("b", 12, 0),
            ("a", 11, 1),
            ("b", 12, 1),
        )
    ]

    for chunk in chunks:
        engine._lwd_handle_edge_message(peer, chunk, LwdExtra())

    assert sent == []
    assert controller.store.contains(handle)
    assert controller.store._assemblies == {}


def test_edge_remote_grammar_error_aborts_request_and_returns_error(tmp_path):
    from vllm.v1.engine import EngineCoreRequestType, FinishReason

    engine, _, _, selected, _ = _mixed_routing_engine(tmp_path)
    request = _routing_request()
    engine.scheduler.requests = {request.request_id: request}
    engine.scheduler.lwd_edge_abort = lambda request_ids: []
    finished: list[tuple[str, object]] = []

    def finish_requests(request_ids, status):
        finished.extend((request_id, status) for request_id in request_ids)
        for request_id in request_ids:
            engine.scheduler.requests.pop(request_id, None)

    engine.scheduler.finish_requests = finish_requests
    outputs = []
    engine._send_finish_outputs_to_client = lambda *args: outputs.append(args)

    engine._handle_client_request(
        EngineCoreRequestType.WAKEUP,
        (
            selected,
            LwdGrammarStatusNotify(
                request.request_id,
                prefix_nonce=5,
                error_code="too_large",
                error="grammar artifact is too large",
            ),
        ),
    )

    assert finished == [(request.request_id, request.status.FINISHED_ABORTED)]
    assert engine.scheduler.requests == {}
    request_ids, _, finish_reason, error = outputs[0]
    assert request_ids == [request.request_id]
    assert finish_reason is FinishReason.ERROR
    assert "too large" in error.message


def test_cloud_missing_handle_fails_only_request_and_reports_status(tmp_path):
    from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer
    from vllm.v1.lwd_control.lwd_comm.lwd_messages import LwdExtra

    controller = _cloud_controller(tmp_path)
    engine = _cloud_engine(controller)
    peer = LwdPeer(0, 0)
    handle, _ = _artifact(b"absent")
    notify = LwdRequestNotify(
        request_id="request",
        num_prompt_tokens=1,
        prefix_nonce=17,
        structured_outputs=handle,
    )
    sent = []
    failures: list[str] = []
    engine._lwd_send_until_queued = lambda peer, status: sent.append((peer, status))
    engine._lwd_fail = failures.append

    engine._lwd_handle_edge_message(peer, notify, LwdExtra())

    assert failures == []
    assert engine.input_queue.empty()
    assert engine._lwd_ledger.prompt_lens == {}
    assert sent[0][0] == peer
    status = sent[0][1]
    assert status.request_id == "request"
    assert status.prefix_nonce == 17
    assert status.error_code == "missing_handle"
    assert not controller.pending


class _RoutingModelFamily:
    def admit(self, request: Request) -> None:
        pass

    def release(self, request_id: str) -> None:
        pass

    def request_metadata(self, request: Request):
        return SimpleNamespace(image_placeholder_spans=())

    def prompt_mrope_positions(self, request_id: str) -> bytes:
        return b""


def _mixed_routing_engine(tmp_path: Path, *, backend: str = "auto", gateway=False):
    from vllm.v1.lwd_control.control_edge_scheduler.lwd_cloud_dp_account import (
        LwdCloudDpAccount,
    )
    from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
        LwdEdgeEngineCore,
    )
    from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_scheduler import (
        LwdEdgeScheduler,
    )
    from vllm.v1.lwd_control.control_edge_scheduler.lwd_gateway_activation import (
        LwdGatewayActivationManager,
    )
    from vllm.v1.lwd_control.lwd_mixed.lwd_edge_mixed import LwdEdgeMixedGrammar

    locked = LwdConnectionId(0, 0, 0)
    selected = LwdConnectionId(0, 0, 1)
    scheduler = object.__new__(LwdEdgeScheduler)
    scheduler._lwd_connections = (locked, selected)
    scheduler._lwd_accounts = {
        connection: LwdCloudDpAccount(connection)
        for connection in scheduler._lwd_connections
    }
    scheduler._lwd_last_engine = -1
    scheduler._lwd_last_routed = {}
    scheduler._lwd_last_tied_probe = {}
    scheduler._lwd_prefix_hits = {}
    scheduler._lwd_announced_refills = set()
    scheduler._lwd_edge_share = False
    scheduler._lwd_instance_id = 0
    scheduler._lwd_route = {}
    scheduler._lwd_silent_routes = frozenset()
    scheduler.unembed_notify_queue = deque()
    scheduler._lwd_edge_id_of = MethodType(LwdEdgeScheduler._lwd_edge_id_of, scheduler)
    scheduler._lwd_validate_request = MethodType(
        LwdEdgeScheduler._lwd_validate_request, scheduler
    )
    scheduler.lwd_model_family = _RoutingModelFamily()
    scheduler.lwd_edge_cancel_admission = MethodType(
        LwdEdgeScheduler.lwd_edge_cancel_admission, scheduler
    )
    engine = object.__new__(LwdEdgeEngineCore)
    from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer

    engine.scheduler = scheduler
    engine._lwd_clouds = {locked: LwdPeer(0, 0), selected: LwdPeer(0, 1)}
    engine._lwd_runtime_connections = set()
    engine._lwd_serviceable_connections = set()
    engine._lwd_heartbeat = SimpleNamespace(silent_routes=lambda: frozenset())
    engine._lwd_probe_chains = {}
    engine._lwd_connection_epochs = {}
    engine._lwd_mm_token_bytes = None
    engine._lwd_rejection_reasons = {}
    engine.aborts_queue = queue.Queue()
    engine.lwd_config = SimpleNamespace(coordination=None)
    engine._lwd_gate_reason = lambda request: None
    engine._lwd_probe_manager = (
        Mock(spec=LwdGatewayActivationManager) if gateway else Mock()
    )
    sent = []

    def send(peer: LwdPeer, msg, extra=None) -> bool:
        sent.append((peer, msg))
        return True

    engine._lwd_send = send
    clouds = {
        locked: _cloud_params(locked="xgrammar"),
        selected: _cloud_params(locked="guidance"),
    }
    planner = _planner(tmp_path, backend)
    engine._lwd_mixed = LwdEdgeMixedGrammar(
        planner=planner, cloud_params=clouds, send=engine._lwd_try_send
    )
    return engine, planner, locked, selected, sent


def _routing_request() -> Request:
    request = _remote_request("routing-request", nonce=5)
    request.skip_reading_prefix_cache = False
    return request


def test_gateway_rejects_incompatible_mixed_dp_before_compiling(tmp_path):
    engine, planner, locked, _, sent = _mixed_routing_engine(
        tmp_path, backend="guidance", gateway=True
    )
    request = _routing_request()

    engine._lwd_admit_and_notify(request, locked)

    assert planner.factory.calls == []
    assert sent == []
    assert request.request_id not in engine.scheduler._lwd_route
    _, reason, _ = engine._lwd_rejection_reasons[request.request_id]
    assert "locked_backend=xgrammar" in reason
    assert request.abort_immediately
    assert engine.aborts_queue.get_nowait() == [request.request_id]


def test_early_edge_shutdown_preserves_mixed_assembly_failure(monkeypatch):
    from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
        LwdEdgeEngineCore,
    )
    from vllm.v1.lwd_control.control_scheduler.lwd_base_engine import (
        LwdBaseEngineCore,
    )

    monkeypatch.setattr(LwdBaseEngineCore, "shutdown", lambda self: None)
    engine = object.__new__(LwdEdgeEngineCore)

    with pytest.raises(FileNotFoundError, match="missing mixed asset"):
        try:
            raise FileNotFoundError("missing mixed asset")
        finally:
            engine.shutdown()


def test_direct_route_reports_why_all_mixed_dps_are_incompatible(tmp_path):
    engine, _, _, selected, _ = _mixed_routing_engine(tmp_path, backend="guidance")
    engine._lwd_mixed.cloud_params[selected] = _cloud_params(locked="xgrammar")
    request = _routing_request()

    engine._lwd_admit_and_notify(request)

    _, reason, _ = engine._lwd_rejection_reasons[request.request_id]
    assert "no compatible cloud connection" in reason
    assert "locked_backend=xgrammar" in reason


def test_direct_route_filters_incompatible_dp_and_sends_locked_backend(tmp_path):
    engine, planner, locked, selected, sent = _mixed_routing_engine(
        tmp_path, backend="guidance"
    )
    request = _routing_request()

    engine._lwd_admit_and_notify(request)

    assert engine.scheduler._lwd_route[request.request_id] == selected
    assert planner.factory.calls[0][1] == "guidance"
    assert sent == []
    engine._lwd_mixed.pump()
    assert sent[0][0] == engine._lwd_clouds[selected]
    assert isinstance(sent[0][1], LwdGrammarChunkNotify)
    assert sent[-1][0] == engine._lwd_clouds[selected]
    assert isinstance(sent[-1][1], LwdRequestNotify)
    assert sent[-1][1].structured_outputs.startswith("lgram_")
    assert all(item[0] != engine._lwd_clouds[locked] for item in sent)


def _prefix_waiter_engine(tmp_path: Path):
    from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
        LwdEdgeEngineCore,
    )
    from vllm.v1.lwd_control.lwd_mixed.lwd_edge_mixed import LwdEdgeMixedGrammar

    connection = LwdConnectionId(0, 0, 0)
    clouds = {connection: _cloud_params()}
    engine = object.__new__(LwdEdgeEngineCore)
    engine._lwd_mixed = LwdEdgeMixedGrammar(
        planner=_planner(tmp_path), cloud_params=clouds, send=lambda *args: True
    )
    engine.scheduler = SimpleNamespace(requests={})
    engine._lwd_prefix_control = SimpleNamespace(pending={})
    engine._lwd_rejection_reasons = {}
    engine.aborts_queue = queue.Queue()
    return engine, connection, clouds


def test_grammar_failure_fails_prefix_waiter_with_request_error(tmp_path):
    """A cloud-rejected request never reaches the cloud's ADD: no prefix
    READY ever fires, so handle_status drops the failure and the 60s READY
    timeout used to turn it into a bare abort. The waiter must fail fast
    through the abort channel's rejection path instead."""
    from vllm.v1.engine import EngineCoreRequestType

    engine, connection, clouds = _prefix_waiter_engine(tmp_path)
    request = _remote_request("request-0", nonce=7)
    engine._lwd_prefix_control.pending["request-0"] = (request, Mock())

    engine._handle_client_request(
        EngineCoreRequestType.WAKEUP,
        (
            connection,
            LwdGrammarStatusNotify(
                "request-0",
                prefix_nonce=7,
                error_code="backend_locked",
                locked_backend="xgrammar",
                error="request requires guidance, but cloud DP locked xgrammar",
            ),
        ),
    )

    assert engine.aborts_queue.get_nowait() == ["request-0"]
    client_index, reason, code = engine._lwd_rejection_reasons["request-0"]
    assert client_index == request.client_index
    assert "locked xgrammar" in reason
    assert code == "cloud_unavailable"
    # The same status also taught the controller the lock for routing.
    assert clouds[connection].structured_output_locked_backend == "xgrammar"


def test_grammar_failure_ignores_prefix_waiter_of_stale_generation(tmp_path):
    from vllm.v1.engine import EngineCoreRequestType

    engine, connection, _ = _prefix_waiter_engine(tmp_path)
    request = _remote_request("request-0", nonce=7)
    engine._lwd_prefix_control.pending["request-0"] = (request, Mock())

    engine._handle_client_request(
        EngineCoreRequestType.WAKEUP,
        (
            connection,
            LwdGrammarStatusNotify(
                "request-0",
                prefix_nonce=6,
                error_code="backend_locked",
                locked_backend="xgrammar",
                error="stale generation",
            ),
        ),
    )

    assert engine.aborts_queue.empty()
    assert "request-0" not in engine._lwd_rejection_reasons


def test_grammar_failure_for_unknown_request_only_logs(tmp_path):
    from vllm.v1.engine import EngineCoreRequestType

    engine, connection, _ = _prefix_waiter_engine(tmp_path)

    engine._handle_client_request(
        EngineCoreRequestType.WAKEUP,
        (
            connection,
            LwdGrammarStatusNotify(
                "gone",
                prefix_nonce=1,
                error_code="missing_handle",
                error="serialized grammar handle is not cached",
            ),
        ),
    )

    assert engine.aborts_queue.empty()
    assert engine._lwd_rejection_reasons == {}
