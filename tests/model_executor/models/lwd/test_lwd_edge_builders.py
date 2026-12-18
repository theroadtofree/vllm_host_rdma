# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import (
    DeepseekV4Config,
    Glm5NextConfig,
    Glm5NextTextConfig,
    GlmMoeDsaConfig,
    Qwen3_5Config,
)

from vllm.config import DeviceConfig, ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.model_executor.models.lwd.deepseek_v4 import (
    build_deepseek_v4_edge_model,
    build_deepseek_v41_edge_model,
)
from vllm.model_executor.models.lwd.lwd_edge_model_loader import LwdEdgeModelLoader
from vllm.model_executor.models.lwd.qwen3_5 import build_qwen35_edge_model
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture
def single_rank(tmp_path: Path) -> Iterator[None]:
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{tmp_path / 'store'}",
            local_rank=-1,
            backend="gloo",
        )
        ensure_model_parallel_initialized(1, 1)
        yield
        destroy_model_parallel()
        destroy_distributed_environment()


def _vllm_config(tmp_path: Path, hf_config: object) -> VllmConfig:
    hf_config.save_pretrained(tmp_path)  # type: ignore[attr-defined]
    return VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), max_model_len=16),
        device_config=DeviceConfig(device="cpu"),
    )


@pytest.mark.parametrize(
    "config_type,architecture,builder",
    [
        (
            DeepseekV4Config,
            "DeepseekV4ForCausalLM",
            build_deepseek_v4_edge_model,
        ),
        (
            DeepseekV41Config,
            "DeepseekV41ForCausalLM",
            build_deepseek_v41_edge_model,
        ),
    ],
)
def test_deepseek_builders_construct_only_embed_and_head(
    tmp_path: Path,
    single_rank: None,
    config_type: type,
    architecture: str,
    builder: Callable[[VllmConfig], torch.nn.Module],
) -> None:
    hf_config = config_type(
        architectures=[architecture],
        hidden_size=4,
        vocab_size=8,
        expert_dtype="fp4",
    )
    vllm_config = _vllm_config(tmp_path, hf_config)

    with set_current_vllm_config(vllm_config):
        model = builder(vllm_config)

    module_names = {name for name, _ in model.named_modules()}
    language_prefix = "language_model." if config_type is DeepseekV41Config else ""
    assert f"{language_prefix}model.embed_tokens" in module_names
    assert f"{language_prefix}lm_head" in module_names
    assert not any(
        marker in name
        for name in module_names
        if name.startswith(language_prefix)
        for marker in ("layers", "norm", "hc_head", "mtp", "moe")
    )


def _deepseek_multimodal_config(
    config_type: type,
    architecture: str,
    vision_config: dict[str, int | float],
) -> DeepseekV4Config | DeepseekV41Config:
    if config_type is DeepseekV41Config:
        return config_type(
            architectures=[architecture],
            text_config={"hidden_size": 4, "vocab_size": 8},
            vision_config=vision_config,
            expert_dtype="fp4",
        )
    return config_type(
        architectures=[architecture],
        hidden_size=4,
        vocab_size=8,
        expert_dtype="fp4",
        **vision_config,
    )


_DEEPSEEK_MULTIMODAL_PARAMS = [
    (
        DeepseekV4Config,
        "DeepseekV4ForCausalLM",
        {
            "vision_n_layers": 1,
            "vision_dim": 4,
            "vision_n_heads": 1,
            "vision_inter_dim": 8,
            "vision_patch_size": 1,
            "vision_downsample_ratio": 1,
            "vision_rope_theta": 10000.0,
        },
    ),
    (
        DeepseekV41Config,
        "DeepseekV41ForCausalLM",
        {
            "num_hidden_layers": 1,
            "hidden_size": 4,
            "num_attention_heads": 1,
            "intermediate_size": 8,
            "patch_size": 1,
            "downsample_ratio": 1,
        },
    ),
]


@pytest.mark.parametrize(
    "config_type,architecture,vision_config",
    _DEEPSEEK_MULTIMODAL_PARAMS,
)
def test_deepseek_multimodal_builder_encodes_and_merges_images(
    tmp_path: Path,
    single_rank: None,
    monkeypatch: pytest.MonkeyPatch,
    config_type: type,
    architecture: str,
    vision_config: dict[str, int | float],
) -> None:
    monkeypatch.setattr("vllm.utils.torch_utils.is_pin_memory_available", lambda: False)
    hf_config = _deepseek_multimodal_config(config_type, architecture, vision_config)
    vllm_config = _vllm_config(tmp_path, hf_config)
    vllm_config.compilation_config.custom_ops = ["none", "-silu_and_mul"]
    loader = LwdEdgeModelLoader(vllm_config.load_config, vllm_config)

    with set_current_vllm_config(vllm_config):
        model = loader.create_model(vllm_config, vllm_config.model_config)

    patch_size = vllm_config.model_config.hf_config.vision_patch_size
    patches = (
        torch.arange(3 * patch_size * patch_size, dtype=torch.float32).reshape(
            1, 3, patch_size, patch_size
        )
        / 10
    )
    image_kwargs: dict[str, torch.Tensor] = {
        "patches": patches,
        "vit_grid": torch.tensor([[1, 1]]),
        "llm_grid": torch.tensor([[1, 1]]),
    }
    if config_type is DeepseekV41Config:
        from vllm.models.deepseek_v41.common.mm_preprocess import (
            IMAGE,
            IMAGE_END,
            IMAGE_START,
        )

        image_kwargs["types"] = torch.tensor([IMAGE_START, IMAGE, IMAGE_END])
    else:
        image_kwargs["perm"] = torch.tensor([0])

    embeddings = model.embed_multimodal(**image_kwargs)
    image_embedding = model.aligner(
        model.vision(patches.to(vllm_config.model_config.dtype), 1, 1), 1, 1
    )
    if config_type is DeepseekV41Config:
        assert len(embeddings) == 1
        assert embeddings[0].shape == (3, 4)
        torch.testing.assert_close(embeddings[0][1:2], image_embedding)
    else:
        torch.testing.assert_close(embeddings, (image_embedding,))

    module_names = {name for name, _ in model.named_modules()}
    assert "vision" in module_names
    assert "aligner" in module_names
    assert "language_model.model.embed_tokens" in module_names
    assert "language_model.lm_head" in module_names
    assert not any(
        marker in name
        for name in module_names
        if name.startswith("language_model.")
        for marker in ("layers", "norm", "hc_head", "mtp", "moe")
    )

    merged = model.embed_input_ids(
        torch.ones(embeddings[0].shape[0], dtype=torch.long),
        embeddings,
        is_multimodal=torch.ones(embeddings[0].shape[0], dtype=torch.bool),
    )
    torch.testing.assert_close(merged, embeddings[0].to(merged.dtype))
    model.process_weights_after_loading()


@pytest.mark.parametrize(
    "config_type,architecture,vision_config",
    _DEEPSEEK_MULTIMODAL_PARAMS,
)
def test_deepseek_multimodal_loader_loads_real_checkpoint(
    tmp_path: Path,
    single_rank: None,
    monkeypatch: pytest.MonkeyPatch,
    config_type: type,
    architecture: str,
    vision_config: dict[str, int | float],
) -> None:
    monkeypatch.setattr("vllm.utils.torch_utils.is_pin_memory_available", lambda: False)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    hf_config = _deepseek_multimodal_config(config_type, architecture, vision_config)
    vllm_config = _vllm_config(tmp_path, hf_config)
    vllm_config.load_config.load_format = "safetensors"
    loader = LwdEdgeModelLoader(vllm_config.load_config, vllm_config)
    with set_current_vllm_config(vllm_config):
        source_model = loader.create_model(vllm_config, vllm_config.model_config)

    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in source_model.parameters():
            if parameter.is_floating_point():
                parameter.uniform_(-0.1, 0.1, generator=generator)
    expected_state = {
        name: tensor.detach().clone().contiguous()
        for name, tensor in source_model.state_dict().items()
    }
    checkpoint = {}
    expected_loaded = {}
    language_weights = {
        "language_model.model.embed_tokens.weight",
        "language_model.lm_head.weight",
    }
    for name, tensor in expected_state.items():
        original_name = name
        if name == "language_model.model.embed_tokens.weight":
            name = "embed.weight"
        elif name == "language_model.lm_head.weight":
            name = "head.weight"
        if original_name in language_weights:
            tensor = tensor[: hf_config.vocab_size].clone()
        checkpoint[name] = tensor
        expected_loaded[original_name] = tensor
    save_file(checkpoint, str(tmp_path / "model.safetensors"))

    with set_current_vllm_config(vllm_config):
        loaded_model = loader.load_model(
            vllm_config=vllm_config, model_config=vllm_config.model_config
        )

    loaded_state = loaded_model.state_dict()
    assert loaded_state.keys() == expected_state.keys()
    for name, expected in expected_loaded.items():
        actual = loaded_state[name]
        if name in language_weights:
            actual = actual[: hf_config.vocab_size]
        torch.testing.assert_close(actual, expected.to(actual.dtype))


def test_qwen35_builder_reuses_native_multimodal_surface_without_decoder(
    tmp_path: Path,
    single_rank: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hf_config = Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config={
            "hidden_size": 4,
            "vocab_size": 8,
            "num_hidden_layers": 0,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "layer_types": [],
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 1,
            "out_hidden_size": 4,
            "patch_size": 2,
            "spatial_merge_size": 1,
            "temporal_patch_size": 1,
        },
    )
    vllm_config = _vllm_config(tmp_path, hf_config)
    monkeypatch.setattr(
        "vllm.model_executor.models.lwd.qwen3_5.cached_tokenizer_from_config",
        lambda model_config: None,
    )

    with set_current_vllm_config(vllm_config):
        model = build_qwen35_edge_model(vllm_config)

    module_names = {name for name, _ in model.named_modules()}
    assert "visual" in module_names
    assert "language_model.model.embed_tokens" in module_names
    assert "language_model.lm_head" in module_names
    assert not any(
        marker in name
        for name in module_names
        if name.startswith("language_model.")
        for marker in ("layers", "norm", "hc_head", "mtp", "mamba")
    )
    token_ids = torch.tensor([1, 3])
    # The tables are not loaded yet and may hold NaN: compare NaN-aware.
    torch.testing.assert_close(
        model.embed_input_ids(token_ids),
        model.language_model.model.embed_tokens(token_ids),
        equal_nan=True,
    )


def _glm5next_config() -> Glm5NextConfig:
    return Glm5NextConfig(
        architectures=["Glm5NextForConditionalGeneration"],
        text_config={
            "hidden_size": 4,
            "vocab_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "layer_types": ["full_attention"],
            "max_position_embeddings": 16,
            "swiglu_limit": 10000.0,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 4,
            "intermediate_size": 8,
            "num_heads": 1,
            "out_hidden_size": 4,
            "projection_intermediate_size": 8,
            "patch_size": 1,
            "spatial_merge_size": 1,
            "temporal_patch_size": 1,
            "in_channels": 3,
            "rms_norm_eps": 1e-5,
            "swiglu_limit": 10000.0,
        },
    )


def test_glm5next_builder_reuses_native_multimodal_surface_without_decoder(
    tmp_path: Path,
    single_rank: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("vllm.utils.torch_utils.is_pin_memory_available", lambda: False)
    vllm_config = _vllm_config(tmp_path, _glm5next_config())
    loader = LwdEdgeModelLoader(vllm_config.load_config, vllm_config)

    with set_current_vllm_config(vllm_config):
        model = loader.create_model(vllm_config, vllm_config.model_config)

    module_names = {name for name, _ in model.named_modules()}
    assert "visual" in module_names
    assert "language_model.model.embed_tokens" in module_names
    assert "language_model.lm_head" in module_names
    assert not any(
        marker in name
        for name in module_names
        if name.startswith("language_model.")
        for marker in ("layers", "norm", "mtp", "mamba", "moe")
    )
    token_ids = torch.tensor([1, 3])
    # The tables are not loaded yet and may hold NaN: compare NaN-aware.
    torch.testing.assert_close(
        model.embed_input_ids(token_ids),
        model.language_model.model.embed_tokens(token_ids),
        equal_nan=True,
    )

    image_embeds = torch.randn(2, 4, dtype=model.visual.dtype)
    embeddings = model.embed_multimodal(
        image_embeds=image_embeds,
        image_grid_thw=torch.tensor([[1, 1, 2]]),
    )
    assert embeddings is not None
    assert len(embeddings) == 1
    torch.testing.assert_close(embeddings[0], image_embeds)


def test_glm5next_loader_loads_real_checkpoint(
    tmp_path: Path,
    single_rank: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("vllm.utils.torch_utils.is_pin_memory_available", lambda: False)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    hf_config = _glm5next_config()
    vllm_config = _vllm_config(tmp_path, hf_config)
    vllm_config.load_config.load_format = "safetensors"
    loader = LwdEdgeModelLoader(vllm_config.load_config, vllm_config)
    with set_current_vllm_config(vllm_config):
        source_model = loader.create_model(vllm_config, vllm_config.model_config)

    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in source_model.parameters():
            if parameter.is_floating_point():
                parameter.uniform_(-0.1, 0.1, generator=generator)
    expected_state = {
        name: tensor.detach().clone().contiguous()
        for name, tensor in source_model.state_dict().items()
    }
    checkpoint = {}
    expected_loaded = {}
    language_weights = {
        "language_model.model.embed_tokens.weight",
        "language_model.lm_head.weight",
    }
    for name, tensor in expected_state.items():
        original_name = name
        if name.startswith("language_model.model."):
            name = name.replace("language_model.model.", "model.language_model.", 1)
        elif name.startswith("language_model.lm_head."):
            name = name.removeprefix("language_model.")
        elif name.startswith("visual."):
            name = f"model.{name}"
        if original_name in language_weights:
            tensor = tensor[: hf_config.text_config.vocab_size].clone()
        checkpoint[name] = tensor
        expected_loaded[original_name] = tensor
    save_file(checkpoint, str(tmp_path / "model.safetensors"))

    with set_current_vllm_config(vllm_config):
        loaded_model = loader.load_model(
            vllm_config=vllm_config, model_config=vllm_config.model_config
        )

    loaded_state = loaded_model.state_dict()
    assert loaded_state.keys() == expected_state.keys()
    for name, expected in expected_loaded.items():
        actual = loaded_state[name]
        if name in language_weights:
            actual = actual[: hf_config.text_config.vocab_size]
        torch.testing.assert_close(actual, expected.to(actual.dtype))


# (architecture, tiny config, name of the embedding weight in the checkpoint)
_GLM_CASES = [
    (
        "GlmMoeDsaForCausalLM",
        partial(
            GlmMoeDsaConfig,
            architectures=["GlmMoeDsaForCausalLM"],
            hidden_size=4,
            vocab_size=8,
        ),
        "model.embed_tokens.weight",
    ),
    (
        "Glm5NextForCausalLM",
        partial(
            Glm5NextTextConfig,
            architectures=["Glm5NextForCausalLM"],
            hidden_size=4,
            vocab_size=8,
        ),
        "model.embed_tokens.weight",
    ),
]


@pytest.mark.parametrize(("architecture", "config_factory", "embed_name"), _GLM_CASES)
def test_glm_loader_builds_only_embed_and_head(
    tmp_path: Path,
    single_rank: None,
    architecture: str,
    config_factory: Callable[[], object],
    embed_name: str,
) -> None:
    vllm_config = _vllm_config(tmp_path, config_factory())
    assert vllm_config.model_config.architecture == architecture
    loader = LwdEdgeModelLoader(vllm_config.load_config, vllm_config)

    with set_current_vllm_config(vllm_config):
        model = loader.create_model(vllm_config, vllm_config.model_config)

    module_names = {name for name, _ in model.named_modules()}
    assert {"model.embed_tokens", "lm_head"} <= module_names
    assert not any(
        marker in name
        for name in module_names
        for marker in ("layers", "norm", "moe", "mtp", "visual")
    )
    # The tables are not loaded yet: the lookup must be the embedding's.
    token_ids = torch.tensor([1, 3])
    torch.testing.assert_close(
        model.embed_input_ids(token_ids),
        model.model.embed_tokens(token_ids),
        rtol=0,
        atol=0,
        equal_nan=True,
    )


@pytest.mark.parametrize(("architecture", "config_factory", "embed_name"), _GLM_CASES)
def test_glm_loader_loads_embed_and_head_only(
    tmp_path: Path,
    single_rank: None,
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
    config_factory: Callable[[], object],
    embed_name: str,
) -> None:
    monkeypatch.setattr("vllm.utils.torch_utils.is_pin_memory_available", lambda: False)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    vllm_config = _vllm_config(tmp_path, config_factory())
    vllm_config.load_config.load_format = "safetensors"
    # The loader drops the tensors of the modules the edge does not own the
    # way it does for a real edge.
    vllm_config.lwd_config = SimpleNamespace(role="edge")
    text_config = vllm_config.model_config.hf_text_config
    dtype = vllm_config.model_config.dtype
    generator = torch.Generator().manual_seed(0)
    shape = (text_config.vocab_size, text_config.hidden_size)
    embed = torch.randn(*shape, dtype=dtype, generator=generator)
    head = torch.randn(*shape, dtype=dtype, generator=generator)
    checkpoint = {
        embed_name: embed,
        "lm_head.weight": head,
        # A decoder weight belongs to the cloud.
        "model.layers.0.self_attn.q_proj.weight": torch.randn(
            4, 4, dtype=dtype, generator=generator
        ),
    }
    if architecture == "GlmMoeDsaForCausalLM":
        # The rotation of a draft's input belongs to the cloud's draft model.
        checkpoint["rot.weight"] = torch.randn(4, 4, dtype=dtype, generator=generator)
    save_file(checkpoint, str(tmp_path / "model.safetensors"))
    loader = LwdEdgeModelLoader(vllm_config.load_config, vllm_config)

    with set_current_vllm_config(vllm_config):
        model = loader.load_model(
            vllm_config=vllm_config, model_config=vllm_config.model_config
        )

    # The tables are padded to the default padding size; their first rows
    # are the checkpoint's.
    torch.testing.assert_close(
        model.model.embed_tokens.weight[: text_config.vocab_size], embed
    )
    torch.testing.assert_close(model.lm_head.weight[: text_config.vocab_size], head)
