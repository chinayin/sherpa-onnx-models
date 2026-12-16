"""Offline unit tests for config validation and manifest/meta.json generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from build_manifest import write_manifest_bundle
from config_loader import load_config, validate_config

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "config_name,expected_repo",
    [
        ("qwen3-asr-0.6b-int8.yaml", "Qwen/Qwen3-ASR-0.6B"),
        ("qwen3-asr-1.7b-int8.yaml", "Qwen/Qwen3-ASR-1.7B"),
    ],
)
def test_repo_configs_are_valid(config_name: str, expected_repo: str) -> None:
    cfg = load_config(REPO_ROOT / "configs" / config_name)
    assert cfg["upstream"]["repo"] == expected_repo
    assert len(cfg["upstream"]["revision"]) == 40
    assert cfg["export"]["chunk_size"] == 100
    assert cfg["export"]["max_total_len"] == 1024
    assert cfg["publish"]["hf_repo"].startswith("chinayin/")


def test_validate_config_rejects_short_sha() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "qwen3-asr-1.7b-int8.yaml")
    cfg["upstream"]["revision"] = "7278e1e"
    with pytest.raises(ValueError, match="40-char"):
        validate_config(cfg)


def test_validate_config_rejects_bad_chunk_size() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "qwen3-asr-1.7b-int8.yaml")
    cfg["export"]["chunk_size"] = 50
    with pytest.raises(ValueError, match="chunk_size"):
        validate_config(cfg)


def test_write_manifest_bundle_creates_meta_checksums_and_readme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "qwen3-asr-1.7b-int8.yaml")
    out_dir = tmp_path / cfg["model_id"]
    (out_dir / "tokenizer").mkdir(parents=True)
    (out_dir / "conv_frontend.onnx").write_bytes(b"conv-bytes")
    (out_dir / "encoder.int8.onnx").write_bytes(b"enc-bytes")
    (out_dir / "decoder.int8.onnx").write_bytes(b"dec-bytes")
    (out_dir / "decoder.int8.onnx.data").write_bytes(b"dec-ext-bytes")
    (out_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")

    monkeypatch.setenv("GITHUB_REPOSITORY", "chinayin/sherpa-onnx-models")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("GITHUB_RUN_ID", "123456")

    meta = write_manifest_bundle(cfg, out_dir, version="v26.12.5")

    assert meta["model_id"] == "sherpa-onnx-qwen3-asr-1.7B-int8"
    assert meta["version"] == "v26.12.5"
    assert meta["export"]["external_data"] is True
    assert (
        meta["build"]["run_url"]
        == "https://github.com/chinayin/sherpa-onnx-models/actions/runs/123456"
    )

    meta_disk = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert len(meta_disk["files"]) == 5

    checksum_lines = (
        (out_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    )
    assert len(checksum_lines) == 5
    assert any(line.endswith("  decoder.int8.onnx.data") for line in checksum_lines)

    card = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "license: apache-2.0" in card
    assert "base_model: Qwen/Qwen3-ASR-1.7B" in card
    assert "7278e1e70fe206f11671096ffdd38061171dd6e5" in card
    assert "meta.json" in card
    assert "checksums.sha256" in card


def test_decoder_mode_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from build_manifest import build_meta

    config = REPO_ROOT / "configs/qwen3-asr-1.7b-int8.yaml"
    monkeypatch.delenv("DECODER_MODE", raising=False)
    assert load_config(config)["export"]["decoder_mode"] == "dynamic"
    monkeypatch.setenv("DECODER_MODE", "down_proj_2")
    cfg = load_config(config)
    meta = build_meta(cfg, [], "v26.12.17-rc1")
    assert meta["export"]["decoder_mode"] == "down_proj_2"
    cfg["export"]["quantize_int8"] = False
    with pytest.raises(ValueError, match="requires"):
        validate_config(cfg)
    with pytest.raises(ValueError, match="requires"):
        load_config(REPO_ROOT / "configs/qwen3-asr-0.6b-int8.yaml")
    monkeypatch.setenv("DECODER_MODE", "unknown")
    with pytest.raises(ValueError, match="decoder_mode"):
        load_config(config)
