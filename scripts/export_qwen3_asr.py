#!/usr/bin/env python3
"""Export one Qwen3-ASR component at a time in an isolated process to keep peak RAM low."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

import torch
from config_loader import load_config, resolve_out_dir, resolve_upstream_dir
from onnx_utils import patch_onnx
from qwen3_asr_arch import (
    AudioEncoderWrapper,
    ConvFrontend,
    DecoderCoreWrapper,
    SafetensorsIndex,
    copy_tokenizer_files,
    load_conv_frontend_weights,
    load_decoder_weights,
    load_encoder_weights,
    parse_qwen3_asr_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, default=Path("local/upstream"))
    parser.add_argument("--out-root", type=Path, default=Path("local/out"))
    parser.add_argument(
        "--component",
        choices=("tokenizer", "conv_frontend", "encoder", "decoder"),
        required=True,
    )
    return parser.parse_args()


def _export_conv_frontend(
    model_dir: Path,
    out_dir: Path,
    audio_cfg: dict,
    chunk_size: int,
    opset: int,
    ext_threshold_mb: int,
) -> None:
    model = ConvFrontend(audio_cfg, chunk_size=chunk_size).eval()
    index = SafetensorsIndex(model_dir)
    load_conv_frontend_weights(index, model)

    tmp_dir = out_dir / "_tmp_conv_frontend"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_path = tmp_dir / "conv_frontend.onnx"
    dst_path = out_dir / "conv_frontend.onnx"

    dummy_mel = torch.randn(1, 200, int(audio_cfg["num_mel_bins"]), dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_mel,),
            str(raw_path),
            input_names=["input_features"],
            output_names=["conv_output"],
            opset_version=opset,
            dynamic_axes={
                "input_features": {0: "batch", 1: "n_frames"},
                "conv_output": {0: "batch", 1: "n_audio_tokens"},
            },
            do_constant_folding=True,
            dynamo=False,
        )
    del model, dummy_mel
    gc.collect()

    used_ext = patch_onnx(
        raw_path, dst_path, opset=opset, external_data_threshold_mb=ext_threshold_mb
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[export] {dst_path} (external_data={used_ext})", flush=True)


def _export_encoder(
    model_dir: Path,
    out_dir: Path,
    audio_cfg: dict,
    chunk_size: int,
    opset: int,
    ext_threshold_mb: int,
) -> None:
    # 借用 ConvFrontend 计算 tokens_per_chunk 与 window_aftercnn，不加载其权重
    conv_meta = ConvFrontend(audio_cfg, chunk_size=chunk_size)
    tokens_per_chunk = conv_meta.tokens_per_chunk
    window_aftercnn = conv_meta.window_aftercnn
    del conv_meta

    model = AudioEncoderWrapper(
        audio_cfg,
        tokens_per_chunk=tokens_per_chunk,
        window_aftercnn=window_aftercnn,
    ).eval()
    index = SafetensorsIndex(model_dir)
    load_encoder_weights(index, model)

    tmp_dir = out_dir / "_tmp_encoder"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_path = tmp_dir / "encoder.onnx"
    dst_path = out_dir / "encoder.onnx"

    num_tokens = tokens_per_chunk * 2
    dummy_hidden = torch.randn(
        1, num_tokens, int(audio_cfg["d_model"]), dtype=torch.float32
    )
    token_mask = torch.ones((1, num_tokens), dtype=torch.bool)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_hidden, token_mask),
            str(raw_path),
            input_names=["input_features", "feature_attention_mask"],
            output_names=["audio_features"],
            opset_version=opset,
            dynamic_axes={
                "input_features": {0: "batch", 1: "n_audio_tokens"},
                "feature_attention_mask": {0: "batch", 1: "n_audio_tokens"},
                "audio_features": {0: "batch", 1: "n_audio_tokens"},
            },
            do_constant_folding=True,
            dynamo=False,
        )
    del model, dummy_hidden, token_mask
    gc.collect()

    used_ext = patch_onnx(
        raw_path, dst_path, opset=opset, external_data_threshold_mb=ext_threshold_mb
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[export] {dst_path} (external_data={used_ext})", flush=True)


def _export_decoder(
    model_dir: Path,
    out_dir: Path,
    audio_cfg: dict,
    text_cfg: dict,
    audio_token_id: int,
    tie_emb: bool,
    max_total_len: int,
    opset: int,
    ext_threshold_mb: int,
) -> None:
    model = DecoderCoreWrapper(
        text_cfg,
        audio_token_id=audio_token_id,
        max_total_len=max_total_len,
    ).eval()
    index = SafetensorsIndex(model_dir)
    load_decoder_weights(index, model, tie_word_embeddings=tie_emb)

    tmp_dir = out_dir / "_tmp_decoder"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_path = tmp_dir / "decoder.onnx"
    dst_path = out_dir / "decoder.onnx"

    num_layers = len(model.layers)
    input_ids = torch.tensor([[audio_token_id] * 4], dtype=torch.int64)
    audio_features = torch.randn(
        1, 4, int(audio_cfg["output_dim"]), dtype=torch.float32
    )
    attention_mask = torch.ones((1, 4), dtype=torch.int64)
    cache_position = torch.arange(4, dtype=torch.int64)
    caches = [
        torch.zeros(
            (1, max_total_len, model.num_kv_heads, model.head_dim),
            dtype=torch.float32,
        )
        for _ in range(2 * num_layers)
    ]

    dec_in_names = [
        "input_ids",
        "audio_features",
        "attention_mask",
        "cache_position",
    ] + [
        f"cache_key_{i}" if j == 0 else f"cache_value_{i}"
        for i in range(num_layers)
        for j in range(2)
    ]
    dec_out_names = ["logits"] + [
        f"key_delta_{i}" if j == 0 else f"value_delta_{i}"
        for i in range(num_layers)
        for j in range(2)
    ]
    dec_dyn = {
        "input_ids": {0: "batch", 1: "seq"},
        "audio_features": {0: "batch", 1: "n_audio_tokens"},
        "attention_mask": {0: "batch", 1: "seq"},
        "cache_position": {0: "seq"},
        "logits": {0: "batch", 1: "seq"},
    }
    for i in range(num_layers):
        dec_dyn[f"cache_key_{i}"] = {0: "batch"}
        dec_dyn[f"cache_value_{i}"] = {0: "batch"}
        dec_dyn[f"key_delta_{i}"] = {0: "batch", 1: "seq"}
        dec_dyn[f"value_delta_{i}"] = {0: "batch", 1: "seq"}

    with torch.no_grad():
        torch.onnx.export(
            model,
            (input_ids, audio_features, attention_mask, cache_position, *caches),
            str(raw_path),
            input_names=dec_in_names,
            output_names=dec_out_names,
            opset_version=opset,
            dynamic_axes=dec_dyn,
            do_constant_folding=True,
            dynamo=False,
        )
    # 先释放 PyTorch 权重（1.7B 约 7 GiB），再由 patch_onnx 整理外部权重，避免峰值翻倍
    del model, input_ids, audio_features, attention_mask, cache_position, caches
    gc.collect()

    used_ext = patch_onnx(
        raw_path, dst_path, opset=opset, external_data_threshold_mb=ext_threshold_mb
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[export] {dst_path} (external_data={used_ext})", flush=True)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    model_dir = resolve_upstream_dir(cfg, args.upstream_root)
    out_dir = resolve_out_dir(cfg, args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.component == "tokenizer":
        copy_tokenizer_files(model_dir, out_dir)
        print(f"[export] {out_dir / 'tokenizer'}", flush=True)
        return

    with (model_dir / "config.json").open("r", encoding="utf-8") as fh:
        raw_cfg = json.load(fh)
    audio_cfg, text_cfg, audio_token_id, tie_emb = parse_qwen3_asr_config(raw_cfg)
    export_cfg = cfg["export"]
    chunk_size = int(export_cfg["chunk_size"])
    max_total_len = int(export_cfg["max_total_len"])
    opset = int(export_cfg["opset"])
    ext_threshold_mb = int(export_cfg["external_data_threshold_mb"])

    if args.component == "conv_frontend":
        _export_conv_frontend(
            model_dir, out_dir, audio_cfg, chunk_size, opset, ext_threshold_mb
        )
    elif args.component == "encoder":
        _export_encoder(
            model_dir, out_dir, audio_cfg, chunk_size, opset, ext_threshold_mb
        )
    elif args.component == "decoder":
        _export_decoder(
            model_dir,
            out_dir,
            audio_cfg,
            text_cfg,
            audio_token_id,
            tie_emb,
            max_total_len,
            opset,
            ext_threshold_mb,
        )


if __name__ == "__main__":
    main()
