# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.kv_cache_interface import CircularBufferSpec, FullAttentionSpec
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_scheduler import (
    LwdCloudScheduler,
)
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_prefix_cache import (
    LwdPrefixReservations,
    LwdProbeQueryAdapter,
    _lwd_check_cacheable_specs,
    init_lwd_prefix_cache,
    prefix_start,
)
from vllm.v1.lwd_control.control_cloud_scheduler.prefix.lwd_prefix_admission import (
    lwd_prefix_replay_start,
)
from vllm.v1.lwd_control.control_scheduler.lwd_base_scheduler import (
    LwdBaseScheduler,
)
from vllm.v1.lwd_control.lwd_comm.lwd_mm_identity import (
    MM_ABI_VERSION,
    mm_abi_header_value,
    negotiate_lwd_protocol,
    validate_mm_abi_header,
)
from vllm.v1.lwd_control.lwd_comm.lwd_prefix import (
    DIGEST_SIZE,
    HEADER_ALIGNMENT_TOKENS,
    HEADER_BLOCK_SIZE,
    HEADER_CLOUD_ID,
    HEADER_ENGINE_INDEX,
    HEADER_HIT_BLOCKS,
    HEADER_HIT_TOKENS,
    HEADER_INSTANCE_ID,
    HEADER_PROTOCOL,
    HEADER_REQUEST_ID,
    PROTOCOL_VERSION,
    PROTOCOL_VERSION_MM,
    LwdPrefixHasher,
    LwdPrefixManifest,
    LwdProbeResult,
    encode_digest,
)


def _request(
    *, skip: bool = False, computed: int = 0, floor: int | None = None
) -> SimpleNamespace:
    request = SimpleNamespace(
        request_id="r",
        num_prompt_tokens=64,
        num_tokens=64,
        num_computed_tokens=computed,
        block_hashes=["a", "b"],
        skip_reading_prefix_cache=skip,
    )
    if floor is not None:
        request.lwd_resume_cap_tokens = floor
    return request


def _manager(
    groups: tuple[object, ...] = (), hit: int = 0, uncached: int = 0
) -> SimpleNamespace:
    manager = SimpleNamespace(
        coordinator=Mock(),
        block_pool=Mock(),
        lwd_prefix_caching=False,
    )
    manager.coordinator.find_longest_cache_hit.return_value = (
        groups,
        hit,
        uncached,
    )
    manager.coordinator.single_type_managers = (SimpleNamespace(block_size=16),)
    return manager


def test_reserve_pins_real_blocks_and_freezes_snapshot() -> None:
    block = SimpleNamespace(is_null=False)
    null_block = SimpleNamespace(is_null=True)
    manager = _manager(([block, null_block],), hit=16)
    reservations = LwdPrefixReservations(manager)
    request = _request()

    assert reservations.reserve(request) == 16
    manager.block_pool.touch.assert_called_once_with([block])
    assert request.lwd_resume_cap_tokens == 16
    assert reservations.snapshot(request) == (((block, null_block),), 16, 0)

    reservations.release("r")
    reservations.release("r")
    manager.block_pool.free_blocks.assert_called_once_with([block])


def test_reserve_miss_snapshot_does_not_change_with_cache_growth() -> None:
    block = SimpleNamespace(is_null=False)
    manager = _manager(uncached=32)
    reservations = LwdPrefixReservations(manager)
    request = _request()
    assert reservations.reserve(request) == 0

    manager.coordinator.find_longest_cache_hit.return_value = (([block],), 16, 0)
    assert reservations.snapshot(request) == ((), 0, 32)
    assert manager.coordinator.find_longest_cache_hit.call_count == 1


def test_skip_reading_reserves_zero_without_lookup() -> None:
    manager = _manager(([SimpleNamespace(is_null=False)],), hit=16)
    reservations = LwdPrefixReservations(manager)
    request = _request(skip=True)

    assert reservations.reserve(request) == 0
    assert reservations.snapshot(request) == ((), 0, 0)
    manager.coordinator.find_longest_cache_hit.assert_not_called()
    manager.block_pool.touch.assert_not_called()


def test_missing_negotiated_snapshot_fails_closed() -> None:
    reservations = LwdPrefixReservations(_manager())
    with pytest.raises(RuntimeError, match="reserved prefix"):
        reservations.snapshot(_request(floor=16))


def test_reserve_hit_preserves_floor_and_truncate_preserves_layout() -> None:
    blocks = [SimpleNamespace(is_null=False) for _ in range(3)]
    reservations = LwdPrefixReservations(_manager())
    request = _request(floor=48)

    truncated = reservations.truncate((blocks,), 32)
    assert truncated == (blocks[:2],)
    assert len(blocks) == 3
    assert reservations.reserve_hit(request, truncated, 32, 48) == 32
    assert request.lwd_resume_cap_tokens == 48
    assert reservations.snapshot(request) == ((tuple(blocks[:2]),), 32, 48)
    assert prefix_start(request, reservations) == 32


def test_prefix_start_uses_native_watermark_after_allocation() -> None:
    request = _request(computed=24, floor=16)
    assert prefix_start(request) == 24
    assert prefix_start(_request(floor=16)) == 16
    assert prefix_start(_request()) == 0


def _lwd_kv_manager(reservations: LwdPrefixReservations) -> KVCacheManager:
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.enable_caching = True
    manager.lwd_prefix_caching = True
    manager.lwd_prefix_reservations = reservations
    manager.enable_kv_cache_events = False
    manager.log_stats = False
    manager.prefix_cache_stats = None
    manager.empty_kv_cache_blocks = KVCacheBlocks(((),))
    return manager


def test_lwd_kv_and_connector_apis_return_frozen_triple() -> None:
    block = SimpleNamespace(is_null=False)
    reservations = LwdPrefixReservations(_manager(([block],), hit=16, uncached=16))
    request = _request()
    reservations.reserve(request)
    manager = _lwd_kv_manager(reservations)

    blocks, hit, boundary = manager.get_computed_blocks(request)
    assert blocks.blocks == ((block,),)
    assert (hit, boundary) == (16, 32)

    connector_result = manager.get_computed_blocks_for_connector(request)
    assert connector_result == (blocks, 16, 32, False)


def test_lwd_connector_missing_snapshot_fails_closed() -> None:
    reservations = LwdPrefixReservations(_manager())
    manager = _lwd_kv_manager(reservations)
    request = _request(floor=16)

    with pytest.raises(RuntimeError, match="reserved prefix"):
        manager.get_computed_blocks_for_connector(request)


def test_init_builds_reservations_and_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _manager()
    manager.enable_caching = True
    manager.coordinator.scheduler_block_size = 16
    manager.coordinator.lcm_block_size = 32
    spec = object.__new__(FullAttentionSpec)
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
    )
    monkeypatch.setattr(
        "vllm.v1.core.kv_cache_utils.resolve_kv_cache_block_sizes",
        lambda config, vllm_config: (16, 16),
    )

    state = init_lwd_prefix_cache(vllm_config, kv_cache_config, manager, use_eagle=True)

    assert state.enabled
    assert state.hash_block_size == 16
    assert state.alignment_tokens == 32
    assert state.use_eagle
    assert manager.lwd_prefix_reservations is state.reservations


def _manifest(block_size: int = 16, prompt_tokens: int = 64) -> LwdPrefixManifest:
    return LwdPrefixManifest(
        request_id="r",
        prompt_tokens=prompt_tokens,
        block_size=block_size,
        full_block_hashes=(b"h" * DIGEST_SIZE,) * (prompt_tokens // block_size),
    )


def test_probe_query_without_prefix_caching_skips_block_size_contract() -> None:
    """Placement-only clouds answer zero hits at the manifest granularity.

    The edge cannot know this cloud's hash block size when prefix caching is
    disabled on both sides; gating on it turned every probe into a 503.
    """
    manager = _manager()
    adapter = LwdProbeQueryAdapter(
        manager,
        hash_block_size=128,
        alignment_tokens=0,
        instance_id="cloud-0",
        cloud_id=0,
        prefix_caching=False,
    )

    result = adapter.peek(_manifest(block_size=16))

    assert (result.block_size, result.hit_blocks, result.hit_tokens) == (16, 0, 0)
    assert result.cloud_id == 0
    manager.coordinator.find_longest_cache_hit.assert_not_called()


def test_probe_query_with_prefix_caching_enforces_block_size() -> None:
    adapter = LwdProbeQueryAdapter(
        _manager(),
        hash_block_size=128,
        alignment_tokens=0,
        instance_id="cloud-0",
        cloud_id=0,
    )

    with pytest.raises(ValueError, match="must match the cloud hash block size"):
        adapter.peek(_manifest(block_size=16))


def test_probe_query_with_prefix_caching_reports_cloud_hit() -> None:
    manager = _manager(hit=32)
    adapter = LwdProbeQueryAdapter(
        manager,
        hash_block_size=16,
        alignment_tokens=0,
        instance_id="cloud-0",
        cloud_id=1,
    )

    result = adapter.peek(_manifest(block_size=16))

    assert (result.block_size, result.hit_tokens, result.cloud_id) == (16, 32, 1)


def test_init_alignment_follows_coordinator_hit_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The coordinator's hit alignment wins over the scheduler LCM: fine
    hits land on compressed-state boundaries (e.g. 128), and the edge rounds
    the probe hit down to this value."""
    manager = _manager()
    manager.enable_caching = True
    manager.coordinator.scheduler_block_size = 16384
    manager.coordinator.lcm_block_size = 16384
    manager.coordinator.cache_hit_alignment_tokens = 128
    spec = object.__new__(FullAttentionSpec)
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
    )
    monkeypatch.setattr(
        "vllm.v1.core.kv_cache_utils.resolve_kv_cache_block_sizes",
        lambda config, vllm_config: (8, 8),
    )

    state = init_lwd_prefix_cache(vllm_config, kv_cache_config, manager)

    assert state.hash_block_size == 8
    assert state.alignment_tokens == 128


def test_cache_hit_alignment_property_prefers_coordinator_refinement() -> None:
    fake = SimpleNamespace(scheduler_block_size=16384)
    assert KVCacheCoordinator.cache_hit_alignment_tokens.fget(fake) == 16384
    fake._cache_hit_alignment_tokens = 128
    assert KVCacheCoordinator.cache_hit_alignment_tokens.fget(fake) == 128


@pytest.mark.parametrize(
    ("replay_tokens", "expected_refill"),
    [(0, ("r", 2944, 6656, 0)), (64, ("r", 2880, 6592, 0))],
)
def test_readmission_clamp_uses_fine_grained_alignment(
    replay_tokens: int, expected_refill: tuple[str, int, int, int]
) -> None:
    """Preemption re-admission must clamp recv_rows at the coordinator's hit
    alignment (e.g. 128), not the scheduler LCM block: with the coarse clamp
    a fine hit like 6656 is discarded whenever recv_rows < 16384, silently
    turning a resume into a full recompute or a full-prefill refill. The
    refill span also follows the replay window on both ends."""
    groups = ([SimpleNamespace(is_null=False) for _ in range(500)],)
    reservations = LwdPrefixReservations(_manager())
    coordinator = SimpleNamespace(
        scheduler_block_size=16384,
        cache_hit_alignment_tokens=128,
    )
    coordinator.find_longest_cache_hit = Mock(return_value=(groups, 6656, 0))

    refill_calls = []
    state = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(coordinator=coordinator),
        lwd_prefix_reservations=reservations,
        lwd_prefix_hits={},
        lwd_recv_rows={"r": 6715},
        _lwd_refill_gate=set(),
        _lwd_refill_pending={},
        prefix_replay_tokens=replay_tokens,
        lwd_refill_sender=lambda *args: refill_calls.append(args),
        lwd_request_refill=lambda request, start, floor, hit: (
            LwdCloudScheduler.lwd_request_refill(state, request, start, floor, hit)
        ),
    )
    request = SimpleNamespace(
        request_id="r",
        block_hashes=["a", "b"],
        num_prompt_tokens=6715,
        skip_reading_prefix_cache=False,
        lwd_resume_cap_tokens=6656,
    )

    # All rows arrived: the fine hit survives in full, no refill is armed.
    assert LwdCloudScheduler._lwd_prep_prefix_readmission(state, request) is True
    assert reservations.hit_of("r") == 6656
    assert refill_calls == []
    assert "r" not in state._lwd_refill_gate

    # Only part of the rows arrived: clamp at the fine boundary (not 0 / 16K)
    # and refill just the missing range.
    reservations.release("r")
    state.lwd_recv_rows["r"] = 3000
    assert LwdCloudScheduler._lwd_prep_prefix_readmission(state, request) is False
    assert reservations.hit_of("r") == 2944
    assert refill_calls == [expected_refill]
    assert "r" in state._lwd_refill_gate
    assert state._lwd_refill_pending["r"].hit_tokens == 2944


def test_readmission_preserves_junction_when_arrival_clamps_hit() -> None:
    groups = ([SimpleNamespace(is_null=False) for _ in range(500)],)
    reservations = LwdPrefixReservations(_manager())
    coordinator = SimpleNamespace(cache_hit_alignment_tokens=128)
    coordinator.find_longest_cache_hit = Mock(return_value=(groups, 6400, 256))
    state = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(coordinator=coordinator),
        lwd_prefix_reservations=reservations,
        lwd_prefix_hits={},
        lwd_recv_rows={"r": 3000},
        _lwd_refill_gate=set(),
        _lwd_refill_pending={},
        lwd_refill_sender=Mock(),
        lwd_request_refill=lambda request, start, floor, hit: (
            LwdCloudScheduler.lwd_request_refill(state, request, start, floor, hit)
        ),
    )
    request = _request(floor=6400)
    request.num_prompt_tokens = 6656

    assert LwdCloudScheduler._lwd_prep_prefix_readmission(state, request) is False
    _, hit, boundary = reservations.snapshot(request)
    assert (hit, boundary) == (2944, 6656)


def test_cloud_scheduler_keeps_sparse_retention_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kv_cache_config = SimpleNamespace(prefix_cache_retention_interval=0)

    def init_base(self, vllm_config, kv_cache_config) -> None:
        self.vllm_config = vllm_config
        assert kv_cache_config.prefix_cache_retention_interval == 0

    monkeypatch.setattr(LwdBaseScheduler, "__init__", init_base)
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True)
    )

    LwdCloudScheduler(vllm_config, kv_cache_config)

    assert kv_cache_config.prefix_cache_retention_interval == 0


def test_probe_result_wire_shapes_share_the_same_fields() -> None:
    result = LwdProbeResult(
        request_id="r",
        instance_id="cloud-0",
        block_size=16,
        hit_blocks=2,
        hit_tokens=32,
        alignment_tokens=128,
        cloud_id=1,
        engine_index=2,
    )

    assert result.to_headers() == {
        HEADER_PROTOCOL: PROTOCOL_VERSION,
        HEADER_REQUEST_ID: "r",
        HEADER_INSTANCE_ID: "cloud-0",
        HEADER_BLOCK_SIZE: "16",
        HEADER_HIT_BLOCKS: "2",
        HEADER_HIT_TOKENS: "32",
        HEADER_ALIGNMENT_TOKENS: "128",
        HEADER_CLOUD_ID: "1",
        HEADER_ENGINE_INDEX: "2",
    }
    message = result.to_control_message()
    assert message == {
        "type": "edge_cloud_probe",
        "protocol": PROTOCOL_VERSION,
        "request_id": "r",
        "instance_id": "cloud-0",
        "block_size": 16,
        "hit_blocks": 2,
        "hit_tokens": 32,
        "alignment_tokens": 128,
        "cloud_id": 1,
        "engine_index": 2,
    }
    assert LwdProbeResult.from_headers(result.to_headers()) == result
    assert LwdProbeResult.from_control_message(message) == result


def test_protocol_mm_abi_validation_matrix() -> None:
    local_abi = mm_abi_header_value(bytes(range(DIGEST_SIZE)))
    peer_abi = mm_abi_header_value(bytes(reversed(range(DIGEST_SIZE))))

    assert negotiate_lwd_protocol(PROTOCOL_VERSION, None) is None
    with pytest.raises(ValueError, match="requires protocol"):
        negotiate_lwd_protocol(PROTOCOL_VERSION, local_abi)
    with pytest.raises(ValueError, match="missing required header"):
        negotiate_lwd_protocol(
            PROTOCOL_VERSION_MM,
            None,
            expected_mm_abi=local_abi,
            enforce_mm_abi_match=False,
        )
    with pytest.raises(ValueError, match="did not acknowledge"):
        negotiate_lwd_protocol(
            PROTOCOL_VERSION,
            None,
            expected_protocol=PROTOCOL_VERSION_MM,
            expected_mm_abi=local_abi,
        )
    with pytest.raises(ValueError, match="does not match"):
        negotiate_lwd_protocol(
            PROTOCOL_VERSION_MM,
            peer_abi,
            expected_mm_abi=local_abi,
        )
    assert (
        negotiate_lwd_protocol(
            PROTOCOL_VERSION_MM,
            peer_abi,
            expected_mm_abi=local_abi,
            enforce_mm_abi_match=False,
        )
        == local_abi
    )


def test_prefix_validation_ignores_non_cacheable_groups() -> None:
    cacheable = object.__new__(FullAttentionSpec)
    ring = object.__new__(CircularBufferSpec)
    config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=ring),
            SimpleNamespace(kv_cache_spec=cacheable),
        ]
    )

    assert _lwd_check_cacheable_specs(config) == [cacheable]


def test_prefix_validation_rejects_when_no_group_is_cacheable() -> None:
    config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=object.__new__(CircularBufferSpec))
        ]
    )

    with pytest.raises(ValueError, match="at least one prefix-cacheable"):
        _lwd_check_cacheable_specs(config)


def test_ready_replay_start_matches_native_window() -> None:
    scheduler = SimpleNamespace(connector=None, prefix_replay_tokens=128)

    assert lwd_prefix_replay_start(scheduler, SimpleNamespace(), 512) == 384
    assert lwd_prefix_replay_start(scheduler, SimpleNamespace(), 64) == 0

    scheduler.prefix_replay_tokens = 0
    assert lwd_prefix_replay_start(scheduler, SimpleNamespace(), 512) == 512


def test_ready_replay_start_is_not_reduced_when_window_is_loaded() -> None:
    scheduler = SimpleNamespace(
        connector=object(),
        prefix_replay_tokens=128,
        _load_restores_replay_window=lambda _request: True,
    )

    assert lwd_prefix_replay_start(scheduler, SimpleNamespace(), 512) == 512


class _MediaItem:
    def __init__(self, modality: str, digest: bytes, offset: int, length: int) -> None:
        self.modality = modality
        self.digest = digest
        self.offset = offset
        self.length = length


def test_media_manifest_hashes_video_items() -> None:
    """Video media must reach the hash chain and stay distinct from image."""
    hasher = LwdPrefixHasher(b"k" * 16, 4, processor_fingerprint=bytes(DIGEST_SIZE))
    tokens = list(range(16))
    digest = bytes(range(DIGEST_SIZE))

    image = hasher.build_manifest("r", tokens, [_MediaItem("image", digest, 0, 8)])
    video = hasher.build_manifest("r", tokens, [_MediaItem("video", digest, 0, 8)])

    assert image.full_block_hashes != video.full_block_hashes

    with pytest.raises(ValueError, match="unsupported media modality"):
        hasher.build_manifest("r", tokens, [_MediaItem("audio", digest, 0, 8)])


def test_mm_abi_header_accepts_its_own_generation_only() -> None:
    """A peer declaring another ABI generation must be rejected."""
    encoded = encode_digest(bytes(DIGEST_SIZE))

    assert MM_ABI_VERSION == "mm1"
    assert validate_mm_abi_header(f"{MM_ABI_VERSION}:{encoded}") == f"mm1:{encoded}"
    with pytest.raises(ValueError, match="mm1"):
        validate_mm_abi_header(f"mm2:{encoded}")


def _model_config() -> SimpleNamespace:
    return SimpleNamespace(model="model-under-test", revision=None)


def test_video_processor_config_falls_back_past_an_unreadable_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One corrupt candidate must not hide the other one."""
    from vllm.transformers_utils import repo_utils
    from vllm.v1.lwd_control.lwd_comm import lwd_mm_identity

    seen: list[str] = []

    def _read(file_name: str, model: str, **kwargs: object) -> dict | None:
        seen.append(file_name)
        if file_name == "video_preprocessor_config.json":
            raise ValueError("corrupt json")
        return {"size": {"height": 224}}

    monkeypatch.setattr(repo_utils, "get_hf_file_to_dict", _read)

    config = lwd_mm_identity._video_processor_config(_model_config())

    assert config == {"size": {"height": 224}}
    assert seen == list(lwd_mm_identity._VIDEO_PROCESSOR_CONFIG_FILES)


def test_video_processor_config_is_unavailable_when_every_file_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both candidates unreadable: the sentinel keeps the two sides apart."""
    from vllm.transformers_utils import repo_utils
    from vllm.v1.lwd_control.lwd_comm import lwd_mm_identity

    def _read(file_name: str, model: str, **kwargs: object) -> dict | None:
        raise ValueError("corrupt json")

    monkeypatch.setattr(repo_utils, "get_hf_file_to_dict", _read)

    assert (
        lwd_mm_identity._video_processor_config(_model_config())
        == lwd_mm_identity._CONFIG_UNAVAILABLE
    )


def test_video_processor_config_is_none_when_every_file_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing files are not a read failure: both sides agree on None."""
    from vllm.transformers_utils import repo_utils
    from vllm.v1.lwd_control.lwd_comm import lwd_mm_identity

    monkeypatch.setattr(
        repo_utils,
        "get_hf_file_to_dict",
        lambda file_name, model, **kwargs: None,
    )

    assert lwd_mm_identity._video_processor_config(_model_config()) is None


def test_video_processor_config_is_unavailable_for_a_corrupt_local_file(
    tmp_path,
) -> None:
    """A real unreadable file, not a mocked reader.

    The mocked tests above pin the branch; this one pins the real trigger --
    only a file that exists but cannot be read reaches the sentinel.
    """
    from vllm.v1.lwd_control.lwd_comm import lwd_mm_identity

    (tmp_path / "video_preprocessor_config.json").write_text("{not json")

    config = lwd_mm_identity._video_processor_config(
        SimpleNamespace(model=str(tmp_path), revision=None)
    )

    assert config == lwd_mm_identity._CONFIG_UNAVAILABLE


def test_video_processor_config_is_none_for_a_directory_without_configs(
    tmp_path,
) -> None:
    """A model directory without either candidate yields None, not the sentinel."""
    from vllm.v1.lwd_control.lwd_comm import lwd_mm_identity

    config = lwd_mm_identity._video_processor_config(
        SimpleNamespace(model=str(tmp_path), revision=None)
    )

    assert config is None


def test_entries_expose_the_creation_time_for_orphan_reconciliation() -> None:
    block = SimpleNamespace(is_null=False)
    reservations = LwdPrefixReservations(_manager(([block],), hit=16))
    before = time.monotonic()

    assert reservations.reserve(_request()) == 16

    entry = reservations.entries()["r"]
    assert before <= entry.created_at <= time.monotonic()
    assert entry.hit_tokens == 16

    reservations.release("r")

    assert reservations.entries() == {}
