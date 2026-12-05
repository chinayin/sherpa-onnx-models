#!/usr/bin/env python3
"""Verify exported ONNX graphs match the sherpa-onnx OfflineQwen3ASRModel contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config_loader import load_config, resolve_out_dir
from onnx_utils import validate_qwen3_asr_contract


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("local/out"))
    parser.add_argument("--stage", choices=("fp32", "final"), default="final")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    out_dir = resolve_out_dir(cfg, args.out_root)
    max_total_len = int(cfg["export"]["max_total_len"])
    prefer_int8 = args.stage == "final" and bool(
        cfg["export"].get("quantize_int8", True)
    )

    summary = validate_qwen3_asr_contract(
        out_dir=out_dir,
        max_total_len=max_total_len,
        prefer_int8=prefer_int8,
    )
    print(
        f"[contract:{args.stage}] ok: {json.dumps(summary, ensure_ascii=False)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
