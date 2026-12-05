#!/usr/bin/env python3
"""Fetch pinned upstream safetensors weights and tokenizer assets from Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path

from config_loader import load_config, resolve_upstream_dir

ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "chat_template.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "model*.safetensors",
    "model.safetensors.index.json",
    "LICENSE*",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, default=Path("local/upstream"))
    return parser.parse_args()


def main() -> None:
    from huggingface_hub import snapshot_download

    args = parse_args()
    cfg = load_config(args.config)
    upstream = cfg["upstream"]
    dst_dir = resolve_upstream_dir(cfg, args.upstream_root)
    dst_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[fetch] downloading {upstream['repo']}@{upstream['revision']} -> {dst_dir}",
        flush=True,
    )
    snapshot_download(
        repo_id=upstream["repo"],
        revision=upstream["revision"],
        local_dir=str(dst_dir),
        allow_patterns=ALLOW_PATTERNS,
    )

    if not (dst_dir / "config.json").is_file():
        raise FileNotFoundError(f"missing config.json in {dst_dir}")
    if not (dst_dir / "vocab.json").is_file():
        raise FileNotFoundError(f"missing vocab.json in {dst_dir}")
    shards = sorted(dst_dir.glob("model*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no model*.safetensors found in {dst_dir}")

    total_mb = sum(p.stat().st_size for p in shards) / (1024 * 1024)
    print(
        f"[fetch] ready: {len(shards)} safetensors shard(s), {total_mb:.1f} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
