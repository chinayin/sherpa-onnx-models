"""Load and validate model export YAML configuration files."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

DECODER_PROJECTIONS = {
    "dynamic": (),
    "down_proj_2": ("down_proj_2",),
    "down_proj_all": ("down_proj", *(f"down_proj_{i}" for i in range(1, 28))),
}

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise TypeError(f"invalid config root in {path}: expected mapping")

    if isinstance(data.get("export"), dict) and (mode := os.getenv("DECODER_MODE")):
        data["export"]["decoder_mode"] = mode
    validate_config(data, source=str(path))
    return data


def validate_config(cfg: dict[str, Any], source: str = "<config>") -> None:
    model_id = cfg.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError(f"{source}: model_id must be a non-empty string")

    family = cfg.get("family")
    if family != "qwen3-asr":
        raise ValueError(
            f"{source}: unsupported family={family!r} (expected 'qwen3-asr')"
        )

    upstream = cfg.get("upstream")
    if not isinstance(upstream, dict):
        raise TypeError(f"{source}: missing upstream mapping")
    if upstream.get("source") != "huggingface":
        raise ValueError(f"{source}: upstream.source must be 'huggingface'")
    upstream_repo = upstream.get("repo", "")
    if not isinstance(upstream_repo, str) or not REPO_RE.match(upstream_repo):
        raise ValueError(f"{source}: invalid upstream.repo={upstream_repo!r}")
    revision = upstream.get("revision", "")
    if not isinstance(revision, str) or not SHA40_RE.match(revision):
        raise ValueError(
            f"{source}: upstream.revision must be a full 40-char hex commit SHA, got {revision!r}"
        )
    if not isinstance(upstream.get("license"), str) or not upstream["license"].strip():
        raise ValueError(f"{source}: upstream.license must be a non-empty string")

    export = cfg.get("export")
    if not isinstance(export, dict):
        raise TypeError(f"{source}: missing export mapping")
    if int(export.get("chunk_size", 0)) != 100:
        raise ValueError(
            f"{source}: export.chunk_size must be 100 for sherpa-onnx qwen3-asr"
        )
    if int(export.get("max_total_len", 0)) <= 0:
        raise ValueError(f"{source}: export.max_total_len must be > 0")
    if int(export.get("opset", 0)) < 13:
        raise ValueError(f"{source}: export.opset must be >= 13")
    if int(export.get("external_data_threshold_mb", 0)) <= 0:
        raise ValueError(f"{source}: export.external_data_threshold_mb must be > 0")

    mode = export.get("decoder_mode", "dynamic")
    if mode not in DECODER_PROJECTIONS:
        raise ValueError(f"{source}: invalid export.decoder_mode={mode!r}")
    if mode != "dynamic" and (
        upstream_repo != "Qwen/Qwen3-ASR-1.7B" or not export.get("quantize_int8", True)
    ):
        raise ValueError(f"{source}: {mode} requires Qwen3-ASR-1.7B INT8")

    publish = cfg.get("publish")
    if not isinstance(publish, dict):
        raise TypeError(f"{source}: missing publish mapping")
    hf_repo = publish.get("hf_repo", "")
    if not isinstance(hf_repo, str) or not REPO_RE.match(hf_repo):
        raise ValueError(f"{source}: invalid publish.hf_repo={hf_repo!r}")


def parse_qwen3_asr_config(
    raw_cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], int, bool]:
    """Extract (audio_cfg, text_cfg, audio_token_id, tie_word_embeddings).

    Official Qwen/Qwen3-ASR checkpoints nest these keys under thinker_config,
    while derivative checkpoints (e.g. Rumble-2-Flash) place them at the root.
    """
    root = raw_cfg.get("thinker_config")
    if not isinstance(root, dict):
        root = raw_cfg

    audio_cfg = root["audio_config"]
    text_cfg = root["text_config"]
    audio_token_id = int(root["audio_token_id"])
    tie_emb = bool(
        root.get(
            "tie_word_embeddings",
            text_cfg.get("tie_word_embeddings", True),
        )
    )
    return audio_cfg, text_cfg, audio_token_id, tie_emb


def resolve_upstream_dir(cfg: dict[str, Any], upstream_root: str | Path) -> Path:
    return Path(upstream_root) / str(cfg["model_id"])


def resolve_out_dir(cfg: dict[str, Any], out_root: str | Path) -> Path:
    return Path(out_root) / str(cfg["model_id"])
