# Qwen3-ASR ONNX Export Contract & Audit Notes

## Overview

This document records the exact ONNX graph contract required by `k2-fsa/sherpa-onnx`'s `OfflineQwen3ASRModel` (`sherpa-onnx/csrc/offline-qwen3-asr-model.cc`) and the modifications made relative to the upstream `scripts/qwen3-asr/export_onnx.py` (audited at commit `6fd97b799c1acca1dbbb4a27cec421ab44b0d7f2`).

## 1. Three-Stage Graph Contract

`sherpa-onnx` loads three ONNX sessions plus a `tokenizer/` directory:

1. **`conv_frontend.onnx`**
   - Inputs (1): `input_features` (`float32`, `[batch, n_frames, num_mel_bins]`, `num_mel_bins = 128`, `chunk_size = 100`)
   - Outputs (1): `conv_output` (`float32`, `[batch, n_audio_tokens, d_model]`)
2. **`encoder(.int8).onnx`**
   - Inputs (2):
     - `input_features` (`float32`, `[batch, n_audio_tokens, d_model]`)
     - `feature_attention_mask` (`bool`, `[batch, n_audio_tokens]`)
   - Outputs (1): `audio_features` (`float32`, `[batch, n_audio_tokens, output_dim]`)
3. **`decoder(.int8).onnx`**
   - Inputs (`4 + 2 * num_layers`):
     - `input_ids` (`int64`, `[batch, seq]`)
     - `audio_features` (`float32`, `[batch, n_audio_tokens, hidden_size]`)
     - `attention_mask` (`int64`, `[batch, seq]`)
     - `cache_position` (`int64`, `[seq]`)
     - `cache_key_0`, `cache_value_0`, ..., `cache_key_{L-1}`, `cache_value_{L-1}` (`float32`, `[batch, max_total_len, num_kv_heads, head_dim]`)
   - Outputs (`1 + 2 * num_layers`):
     - `logits` (`float32`, `[batch, seq, vocab_size]`)
     - `key_delta_0`, `value_delta_0`, ..., `key_delta_{L-1}`, `value_delta_{L-1}` (`float32`, `[batch, seq, num_kv_heads, head_dim]`)
   - Note: `OfflineQwen3ASRModel::InitDecoderSession` infers `num_layers = (num_outputs - 1) / 2` and reads `max_total_len` directly from dimension 1 of `cache_key_0`.

## 2. Key Enhancements Over Upstream `export_onnx.py`

1. **Nested `thinker_config` support**: Official `Qwen/Qwen3-ASR-0.6B` and `Qwen/Qwen3-ASR-1.7B` store `audio_config`, `text_config`, and `audio_token_id` under `config["thinker_config"]` rather than at the top level. Our loader checks `cfg.get("thinker_config", cfg)`.
2. **Component-isolated export + lazy `safetensors.safe_open`**: Instead of loading all 4.7 GiB of `Qwen3-ASR-1.7B` tensors into RAM simultaneously and exporting all three models plus quantizing in one process, each component runs in its own subprocess and reads only the weight keys it needs. Quantization runs in a separate pure-ORT process without importing PyTorch.
3. **>2 GiB Protobuf / External Data handling**:
   - FP32 `decoder.onnx` for 1.7B is ~7 GiB and exceeds the 2 GiB ONNX protobuf limit.
   - `torch.onnx.export` writes raw files into an isolated temporary subdirectory (`_tmp_<component>/`), then `patch_onnx` consolidates tensors into a single external data file (`<model>.onnx.data`) with a **relative** `location` field.
   - During INT8 quantization, ORT is invoked with `use_external_data_format=True` whenever the source exceeds the threshold. After quantization, if total serialized size fits safely under `external_data_threshold_mb` (default `1900 MiB`), the INT8 graph is repacked into a single self-contained `.onnx` file; otherwise it is saved cleanly as `<model>.int8.onnx` + `<model>.int8.onnx.data` with a relative path.
4. **Quantization dtype alignment (`QInt8` encoder / `QUInt8` decoder)**:
   - Matches official `csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8`: `encoder` uses symmetric `QInt8` (`MatMul`/`Gemm`), while `decoder` uses asymmetric `QUInt8` (`MatMul`/`Gemm`/`Gather`).
   - Using symmetric `QInt8` with `reduce_range=False` on the decoder causes `int16` accumulator saturation/overflow on x86_64 AVX2 (non-VNNI) CPUs during `MatMulInteger(uint8, int8)`, producing repetitive garbage logits; `QUInt8` eliminates this completely.
5. **Relocation verification**: `verify_runtime.py` copies/links the final exported artifacts into a fresh temporary directory before initializing `sherpa_onnx.OfflineRecognizer.from_qwen3_asr(...)` to guarantee no absolute build paths leaked into ONNX external data references.

## 3. Upstream Model Dimensions

| Parameter | `Qwen3-ASR-0.6B` | `Qwen3-ASR-1.7B` |
| :--- | :---: | :---: |
| Audio `d_model` / `encoder_layers` | 896 / 18 | 1024 / 24 |
| Audio `output_dim` | 1024 | 2048 |
| Decoder `hidden_size` / `num_hidden_layers` | 1024 / 28 | 2048 / 28 |
| Decoder `num_attention_heads` / `num_kv_heads` | 16 / 8 | 16 / 8 |
| `vocab_size` | 151936 | 151936 |
| `audio_token_id` | 151676 | 151676 |
