# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The model check hashes config.json: the one file a full artifact and
every slice cut from it share byte for byte."""

import pytest

from vllm.v1.lwd_control.lwd_comm.lwd_model_config import lwd_model_config_hash


def test_config_hash_covers_only_config_json(tmp_path) -> None:  # type: ignore[no-untyped-def]
    (tmp_path / "config.json").write_text('{"a": 1}', encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    digest = lwd_model_config_hash(tmp_path)

    # Weight files and anything else in the directory are not hashed.
    (tmp_path / "model.safetensors").write_bytes(b"other weights")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert lwd_model_config_hash(tmp_path) == digest
    assert digest.startswith("sha256:")
    assert len(digest) == len("sha256:") + 64


def test_config_hash_follows_config_json_bytes(tmp_path) -> None:  # type: ignore[no-untyped-def]
    (tmp_path / "config.json").write_text('{"a": 1}', encoding="utf-8")
    before = lwd_model_config_hash(tmp_path)

    # Whitespace alone changes the bytes, hence the hash.
    (tmp_path / "config.json").write_text('{ "a": 1 }', encoding="utf-8")
    assert lwd_model_config_hash(tmp_path) != before


def test_config_hash_needs_a_config_json_somewhere(tmp_path) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(FileNotFoundError, match="config.json"):
        lwd_model_config_hash(tmp_path)
