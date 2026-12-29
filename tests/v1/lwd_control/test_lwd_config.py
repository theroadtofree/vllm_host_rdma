# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""配置面适配测试:lwd_spec_factor 表驱动 + 旧配置面清零守卫。

对齐 main 的配置面(PR #4,resolve_lwd_config/init-guard)后的语义对当:
- 引擎选择判据从旧 `lwd.enabled / lwd.mode / lwd.is_edge`(未随本 PR
  移植的 vllm/config/lwd.py)改为 `lwd_config is not None` + `role`
  (显式给 lwd_config 即 LWD 开,schema 限 role ∈ {edge, cloud});
- `lwd_spec_factor` 自旧 vllm/config/lwd.py 移入 lwd_base_scheduler
  (新配置面是拓扑快照,无此派生值),语义不变:无 spec 恒 1,有 spec
  为 num_speculative_tokens + 1(None/0 同样折算为 1)。

lwd_base_scheduler 完整链需 torch/Python>=3.10;轻量环境表驱动用例
用例内跳过,源码扫描守卫照跑。
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
VLLM_DIR = REPO_ROOT / "vllm"


def test_core_selects_lwd_engine_by_lwd_config_role():
    """core.py turns LWD on when `vllm_config.lwd_config` is given and picks
    the engine by its role, without importing the config package; the
    retired `lwd.enabled/mode/is_edge` gate stays gone."""
    core = (VLLM_DIR / "v1" / "engine" / "core.py").read_text()
    assert "from vllm.config.lwd import" not in core
    for retired in ("lwd.enabled", "lwd.mode", "lwd.is_edge"):
        assert retired not in core, retired
    assert "vllm_config.lwd_config" in core
    assert "if lwd is not None:" in core
    assert 'lwd.role == "edge"' in core


def test_lwd_spec_factor_single_home():
    """lwd_spec_factor 唯一住处 = lwd_base_scheduler(语义校验见同模块
    表驱动用例;此处文本守卫保证不回流旧配置面)。"""
    base = (
        VLLM_DIR / "v1" / "lwd_control" / "control_scheduler" / "lwd_base_scheduler.py"
    ).read_text()
    assert base.count("def lwd_spec_factor(") == 1


def test_mixed_structured_output_feature_is_strict_and_disabled_by_default():
    from vllm.config.lwd.topology import LwdFeatures

    assert LwdFeatures().mixed_structured_output is False
    assert LwdFeatures(mixed_structured_output=True).mixed_structured_output is True
    with pytest.raises(ValueError):
        LwdFeatures(mixed_structured_output=1)
    with pytest.raises(ValueError):
        LwdFeatures(mixed_asset_dir="/opt/mixed-assets")
    assert LwdFeatures().mixed_max_artifact_bytes == 32 * 1024 * 1024
    assert LwdFeatures().mixed_grammar_wait_timeout_s == 60.0
    assert (
        LwdFeatures(mixed_max_artifact_bytes=64 * 1024 * 1024).mixed_max_artifact_bytes
        == 64 * 1024 * 1024
    )
    for invalid in (0, -1, 1.0, 64 * 1024 * 1024 + 1):
        with pytest.raises(ValueError):
            LwdFeatures(mixed_max_artifact_bytes=invalid)


def test_mixed_assets_disabled_do_not_require_a_directory(tmp_path):
    from vllm.config.lwd.mixed import resolve_lwd_mixed_assets

    assert (
        resolve_lwd_mixed_assets(
            tmp_path / "model",
            tmp_path / "native-tokenizer",
            role="edge",
            enabled=False,
        )
        is None
    )


def test_edge_mixed_assets_live_under_model_and_keep_native_tokenizer(tmp_path):
    from vllm.config.lwd.mixed import resolve_lwd_mixed_assets

    model = tmp_path / "model"
    native = tmp_path / "native-tokenizer"
    root = model / "mixed-tokenizer"
    relative_paths = (
        "runtime/mixed_tokenizer.json",
        "trusted/byte_permutation.json",
        "tokenizer/deployment.json",
        "tokenizer/mixed_tokenizer.json",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/grammar_profile.json",
    )
    for relative_path in relative_paths:
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")

    assets = resolve_lwd_mixed_assets(model, native, role="edge", enabled=True)

    assert assets is not None
    assert assets.root == root
    assert assets.source_dir == native
    assert assets.tokenizer == native
    assert assets.runtime_artifact == root / "runtime/mixed_tokenizer.json"
    assert assets.trusted_map == root / "trusted/byte_permutation.json"
    assert assets.deployment == root / "tokenizer"
    assert assets.grammar_profile == root / "tokenizer/grammar_profile.json"


def test_cloud_mixed_assets_need_only_deployment_and_replace_tokenizer(tmp_path):
    from vllm.config.lwd.mixed import resolve_lwd_mixed_assets

    model = tmp_path / "model"
    root = model / "mixed-tokenizer"
    for relative_path in (
        "tokenizer/deployment.json",
        "tokenizer/mixed_tokenizer.json",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/grammar_profile.json",
    ):
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")

    assets = resolve_lwd_mixed_assets(
        model, tmp_path / "native-tokenizer", role="cloud", enabled=True
    )

    assert assets is not None
    assert assets.tokenizer == root / "tokenizer"
    assert assets.deployment == root / "tokenizer"


def test_cloud_mixed_tokenizer_is_resolved_before_model_config():
    source = (VLLM_DIR / "engine" / "arg_utils.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    engine_args = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "EngineArgs"
    )
    create_engine_config = next(
        node
        for node in engine_args.body
        if isinstance(node, ast.FunctionDef) and node.name == "create_engine_config"
    )
    call_lines = {
        ast.unparse(node.func): node.lineno
        for node in ast.walk(create_engine_config)
        if isinstance(node, ast.Call)
    }

    assert "resolve_lwd_mixed_assets" in call_lines
    assert (
        call_lines["resolve_lwd_mixed_assets"] < call_lines["self.create_model_config"]
    )


@pytest.mark.parametrize("role", ["edge", "cloud"])
def test_mixed_assets_report_every_missing_startup_file(tmp_path, role):
    from vllm.config.lwd.mixed import resolve_lwd_mixed_assets

    model = tmp_path / "model"
    with pytest.raises(ValueError) as error:
        resolve_lwd_mixed_assets(
            model, tmp_path / "native-tokenizer", role=role, enabled=True
        )

    message = str(error.value)
    assert str(model / "mixed-tokenizer") in message
    expected = [
        "tokenizer/deployment.json",
        "tokenizer/mixed_tokenizer.json",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/grammar_profile.json",
    ]
    if role == "edge":
        expected.extend(
            ["runtime/mixed_tokenizer.json", "trusted/byte_permutation.json"]
        )
    for relative_path in expected:
        assert relative_path in message


def test_lwd_spec_factor_table():
    """表驱动:无 spec 配置/缺属性/None/0 恒 1;有 spec 为 k+1。
    语义对当:与旧 vllm/config/lwd.lwd_spec_factor 完全一致(部署上
    0 草稿与无配置等价,均不占额外预算)。"""
    try:
        from vllm.v1.lwd_control.control_scheduler.lwd_base_scheduler import (
            lwd_spec_factor,
        )
    except Exception:  # pragma: no cover - 轻量环境(见 conftest)
        pytest.skip("lwd_base_scheduler 完整链不可用(需 torch/Python>=3.10)")
    table = [
        # (vllm_config, expected)
        (SimpleNamespace(speculative_config=None), 1),
        (SimpleNamespace(), 1),
        (
            SimpleNamespace(
                speculative_config=SimpleNamespace(num_speculative_tokens=None)
            ),
            1,
        ),
        (
            SimpleNamespace(
                speculative_config=SimpleNamespace(num_speculative_tokens=0)
            ),
            1,
        ),
        (
            SimpleNamespace(
                speculative_config=SimpleNamespace(num_speculative_tokens=3)
            ),
            4,
        ),
    ]
    for cfg, expected in table:
        assert lwd_spec_factor(cfg) == expected, cfg
