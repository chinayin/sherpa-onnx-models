#!/usr/bin/env python3
"""Quantize exported encoder and decoder ONNX graphs to INT8 without importing PyTorch."""

from __future__ import annotations

import argparse
import gc
import shutil
from pathlib import Path

from config_loader import load_config, resolve_out_dir
from experiment_decoder import apply_decoder_mode
from onnx_utils import model_disk_bytes, patch_onnx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("local/out"))
    return parser.parse_args()


def _remove_model_files(onnx_path: Path) -> None:
    if onnx_path.exists():
        onnx_path.unlink()
    ext_data = onnx_path.parent / f"{onnx_path.name}.data"
    if ext_data.exists():
        ext_data.unlink()


def _quantize_one(
    src: Path,
    dst: Path,
    stem: str,
    opset: int,
    ext_threshold_mb: int,
    keep_fp32: bool,
    decoder_mode: str,
) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src_bytes = model_disk_bytes(src)
    threshold_bytes = int(ext_threshold_mb) * 1024 * 1024
    need_ext_during_quant = (
        src_bytes >= threshold_bytes or (src.parent / f"{src.name}.data").is_file()
    )

    # 对齐 sherpa-onnx 官方 0.6B 量化配置，避免 x86_64 AVX2 上 decoder MatMulInteger(u8, s8) int16 溢出：
    #   - encoder: QInt8 对称量化（仅 MatMul / Gemm）
    #   - decoder: QUInt8 非对称量化（MatMul / Gemm / Gather）
    if stem == "decoder":
        weight_type = QuantType.QUInt8
        symmetric = False
        op_types = ["MatMul", "Gemm", "Gather"]
    else:
        weight_type = QuantType.QInt8
        symmetric = True
        op_types = ["MatMul", "Gemm"]

    tmp_dir = dst.parent / f"_tmp_quant_{dst.stem}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_dst = tmp_dir / dst.name

    print(
        f"[quantize] {src.name} ({src_bytes / (1024 * 1024):.1f} MiB) -> {dst.name} "
        f"(weight_type={weight_type.name}, symmetric={symmetric}, "
        f"use_external_data_format={need_ext_during_quant})",
        flush=True,
    )
    quantize_dynamic(
        model_input=str(src),
        model_output=str(raw_dst),
        op_types_to_quantize=op_types,
        weight_type=weight_type,
        per_channel=True,
        reduce_range=False,
        use_external_data_format=need_ext_during_quant,
        extra_options={
            "WeightSymmetric": symmetric,
            "PerChannel": True,
        },
    )
    gc.collect()

    used_ext = patch_onnx(
        raw_dst, dst, opset=opset, external_data_threshold_mb=ext_threshold_mb
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)

    if stem == "decoder":
        apply_decoder_mode(dst, decoder_mode)

    dst_bytes = model_disk_bytes(dst)
    print(
        f"[quantize] ready: {dst.name} ({dst_bytes / (1024 * 1024):.1f} MiB, external_data={used_ext})",
        flush=True,
    )
    if not keep_fp32:
        _remove_model_files(src)
        print(f"[quantize] removed intermediate FP32 {src.name}", flush=True)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    export_cfg = cfg["export"]
    if not bool(export_cfg.get("quantize_int8", True)):
        print("[quantize] skipped (export.quantize_int8=false)", flush=True)
        return

    out_dir = resolve_out_dir(cfg, args.out_root)
    opset = int(export_cfg["opset"])
    ext_threshold_mb = int(export_cfg["external_data_threshold_mb"])
    keep_fp32 = bool(export_cfg.get("keep_fp32", False))

    for stem in ("encoder", "decoder"):
        src = out_dir / f"{stem}.onnx"
        dst = out_dir / f"{stem}.int8.onnx"
        if not src.is_file():
            raise FileNotFoundError(f"missing FP32 model for quantization: {src}")
        _quantize_one(
            src=src,
            dst=dst,
            stem=stem,
            opset=opset,
            ext_threshold_mb=ext_threshold_mb,
            keep_fp32=keep_fp32,
            decoder_mode=export_cfg.get("decoder_mode", "dynamic"),
        )


if __name__ == "__main__":
    main()
