# sherpa-onnx-models

[中文文档](README_CN.md)

Reproducible, auditable ONNX export and quantization factory for `sherpa-onnx` models, published to the [`chinayin`](https://huggingface.co/chinayin) Hugging Face organization.

## Overview

This repository stores **only recipes, pinned upstream references, verification gates, and CI workflows** — never large binary weights. Every published Hugging Face artifact links back to:

1. An immutable upstream Hugging Face commit SHA (e.g., `Qwen/Qwen3-ASR-1.7B@7278e1e70fe206f11671096ffdd38061171dd6e5`).
2. Audited export & quantization scripts in this repository (adapted from `k2-fsa/sherpa-onnx`).
3. Public GitHub Actions build logs recorded in `meta.json` and `checksums.sha256`.

## Supported Models

| Config | Upstream | Target HF Repo | Quantization |
| :--- | :--- | :--- | :--- |
| `configs/qwen3-asr-0.6b-int8.yaml` | `Qwen/Qwen3-ASR-0.6B` | `chinayin/sherpa-onnx-qwen3-asr-0.6B-int8` | INT8 dynamic (`MatMul`/`Gemm`/`Gather`) |
| `configs/qwen3-asr-1.7b-int8.yaml` | `Qwen/Qwen3-ASR-1.7B` | `chinayin/sherpa-onnx-qwen3-asr-1.7B-int8` | INT8 dynamic (`MatMul`/`Gemm`/`Gather`) |

## Quick Start

```bash
# Show all targets
make help

# Run offline tests and linters (CI runs this on every push/PR)
make check
```

## Exporting & Publishing

Exports run via **GitHub Actions** (`Actions -> Publish Model -> Run workflow`, `workflow_dispatch` only):

1. Start with `config=qwen3-asr-0.6b-int8.yaml` and `publish=false` (dry-run) to validate the pipeline end-to-end.
2. Run `config=qwen3-asr-1.7b-int8.yaml` with `publish=false` first, then `publish=true` and a CalVer tag (e.g., `v26.12.5`) after inspecting the gate results.
3. For 1.7B, the workflow supports both `ubuntu-latest` (public 16 GiB RAM runner with disk cleanup + 16 GiB swap + split-process export) and `self-hosted` (e.g., an ephemeral 8C32G ECS runner).

Configure a fine-grained Hugging Face token (write access restricted to target repos under `chinayin`) as the `HF_TOKEN` secret in the `hf-publish` GitHub Environment.

For 1.7B INT8, select `decoder_mode` in the workflow or set `export.decoder_mode` in YAML. The default `dynamic` keeps the existing graph. `down_proj_2` changes the third layer only and `down_proj_all` changes all 28 down projections. Both use per-channel weight dequantization followed by MatMul. The runtime may fuse these operations. Keep the same `DECODER_MODE` environment override for local quantization and manifest generation. Check `export.decoder_mode` in the resulting `meta.json`.

For a candidate, use a tag such as `v26.12.17-rc1`. The workflow uses the HF branch `candidate-<tag>`, tags that branch and marks the GitHub release as a prerelease. Download each candidate into a separate directory using its exact tag. Stable releases continue to update HF `main`.

## Downloading Locally (`hf` CLI)

```bash
hf download chinayin/sherpa-onnx-qwen3-asr-1.7B-int8 \
  --revision v26.12.5 \
  --local-dir ./local/sherpa-onnx-qwen3-asr-1.7B-int8

(cd ./local/sherpa-onnx-qwen3-asr-1.7B-int8 && shasum -a 256 -c checksums.sha256)
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture, export/quantization pipeline flowcharts, memory/2 GiB design decisions, and parity benchmarks.
- [docs/EXPORT_CONTRACT.md](docs/EXPORT_CONTRACT.md) — `sherpa-onnx` Qwen3-ASR ONNX graph contract, 2 GiB external-data handling, and audit notes.

## License

Apache-2.0. See [LICENSE](LICENSE). Exported model weights remain subject to their respective upstream licenses (Apache-2.0 for `Qwen/Qwen3-ASR-*`).
