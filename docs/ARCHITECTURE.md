# Architecture & Export Pipeline Design

## Overview

`chinayin/sherpa-onnx-models` is an auditable, reproducible ONNX model build factory for [`k2-fsa/sherpa-onnx`](https://github.com/k2-fsa/sherpa-onnx). It separates **build recipes and provenance** (this public GitHub repository) from **immutable binary model artifacts** (public Hugging Face repositories under the [`chinayin`](https://huggingface.co/chinayin) organization), so downstream services can verify every byte back to an official upstream checkpoint commit.

---

## 1. System Architecture

```mermaid
flowchart LR
    subgraph Upstream["Upstream Official Weights"]
        HFQ["Hugging Face: Qwen/Qwen3-ASR-{0.6B,1.7B}<br/>Pinned 40-char Commit SHA (safetensors)"]
    end

    subgraph Factory["Build Factory: github.com/chinayin/sherpa-onnx-models"]
        CFG["configs/*.yaml<br/>Pinned SHA + Export Params"]
        CI["ci.yml<br/>Push / PR: Offline make check"]
        PUB["publish.yml (workflow_dispatch)<br/>Ubuntu Public Runner (4C/16G + Swap)<br/>or Ephemeral ECS self-hosted"]
        ENV["GitHub Environment: hf-publish<br/>Scoped HF_TOKEN (only when publish=true)"]
        REL["GitHub Release (CalVer vYY.M.D)<br/>&lt;model_id&gt;-meta.json<br/>&lt;model_id&gt;-checksums.sha256"]
    end

    subgraph Registry["Artifact Distribution"]
        HFC["Hugging Face Org: chinayin<br/>sherpa-onnx-qwen3-asr-0.6B-int8<br/>sherpa-onnx-qwen3-asr-1.7B-int8<br/>(Immutable Tag + Xet/LFS)"]
        OSS["Internal OSS / Artifact Mirror<br/>(Optional Production Sync)"]
    end

    subgraph Consumers["Downstream Consumers"]
        DEV["Developer Machine<br/>hf download + sha256sum -c"]
        PROD["Production ASR Server<br/>sherpa-onnx CPU / CUDA"]
    end

    HFQ --> PUB
    CFG --> CI
    CFG --> PUB
    CI -. "workflow_call gate" .-> PUB
    ENV -. "inject HF_TOKEN" .-> PUB
    PUB --> HFC
    PUB --> REL
    HFC --> DEV
    HFC -. "verified sync" .-> OSS
    OSS --> PROD
    REL -. "independent SHA256 audit" .-> DEV
    REL -. "independent SHA256 audit" .-> OSS
```

### Core Boundaries

| Layer | Responsibility | Never Holds |
| :--- | :--- | :--- |
| **GitHub Repository** | Audited export code, `pyproject.toml`, pinned upstream SHAs, self-hosted test audio fixtures, CI/publish workflows | Multi-GB `.onnx` / `.safetensors` weights (blocked by `.gitignore`) |
| **`hf-publish` Environment** | Isolates fine-grained `HF_TOKEN`; injected only when `publish=true` | Exposed to PRs, `ci.yml`, or dry-run builds |
| **Hugging Face Org (`chinayin`)** | One model per repo, immutable CalVer tags (`vYY.M.D`), `meta.json`, `checksums.sha256`, Model Card `README.md` | Unverified or unpinned exports |
| **GitHub Release** | Independent public provenance witness (`<model_id>-meta.json`, `<model_id>-checksums.sha256`) | Binary weights (avoids GitHub's 2 GiB file cap) |

---

## 2. Export, Quantization & Verification Pipeline

```mermaid
flowchart TD
    S0["1. ci.yml Gate<br/>ruff + pytest + shellcheck"]
    S1["2. prepare_runner.sh<br/>Free ~40 GiB disk + Mount 16 GiB Swap"]
    S2["3. make fetch<br/>snapshot_download(repo@40-char-SHA)<br/>safetensors + tokenizer only"]

    subgraph S3["4. make export (Isolated Subprocesses + Lazy safe_open)"]
        E0["tokenizer -> copy vocab/merges/config"]
        E1["conv_frontend.onnx (~45 MiB)"]
        E2["encoder.onnx (loads audio_tower only)"]
        E3["decoder.onnx + .data (loads LLM only, frees torch before patch)"]
        E4["verify_contract.py (stage=fp32)<br/>Check IO names, num_layers, max_total_len, relative .data"]
        E0 --> E1 --> E2 --> E3 --> E4
    end

    S4["5. Reclaim Disk<br/>rm -rf local/upstream"]

    subgraph S5["6. make quantize (Pure ORT Process, No PyTorch)"]
        Q1["encoder.onnx -> encoder.int8.onnx<br/>QInt8 symmetric (MatMul/Gemm) -> delete FP32"]
        Q2["decoder.onnx -> decoder.int8.onnx (+ .data if >= 1900 MiB)<br/>QUInt8 asymmetric (MatMul/Gemm/Gather) -> delete FP32"]
        Q3["verify_contract.py (stage=final)"]
        Q1 --> Q2 --> Q3
    end

    subgraph S6["7. make verify (Relocated Clean Directory Gate)"]
        V1["Symlink artifacts into fresh /tmp dir<br/>Catches leaked absolute .onnx.data paths"]
        V2["Silence Gate (2.0s zeros -> empty text, no hallucination)"]
        V3["Hotwords + 10s Audio Stress Gate (KV-cache allocation)"]
        V4["Self-hosted WAV Gate (tests/fixtures/verify_zh.wav)"]
        V1 --> V2 --> V3 --> V4
    end

    S7["8. make manifest<br/>Generate checksums.sha256 + meta.json + README.md"]
    S8{"publish == true?"}
    S9A["Dry-run summary<br/>Upload provenance artifact only"]
    S9B["make publish (hf-publish env)<br/>hf repos create -> hf upload -> hf repos tag create"]
    S10["GitHub Release Job (contents: write)<br/>Attach &lt;model_id&gt;-meta.json &amp; -checksums.sha256"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8
    S8 -- "false" --> S9A
    S8 -- "true" --> S9B --> S10
```

---

## 3. Key Engineering Decisions

### 3.1 Fitting 1.7B Export Inside Free 16 GiB GitHub Public Runners
A naive single-process export of `Qwen/Qwen3-ASR-1.7B` peaks above 24 GiB RAM and 25 GiB disk (4.5 GiB BF16 shards + 7.8 GiB FP32 decoder + ORT quantizer). Four techniques make it run reliably in ~13 minutes on a standard `ubuntu-latest` (4 vCPU / 16 GiB RAM) public runner:
1. **Disk reclamation + swap cushion**: `scripts/prepare_runner.sh` removes preinstalled SDKs (`.NET`, Android, GHC, CodeQL) to free ~40 GiB and mounts a 16 GiB swapfile on `/mnt/swapfile`.
2. **Component-isolated subprocesses**: `Makefile` invokes `scripts/export_qwen3_asr.py` separately for `tokenizer`, `conv_frontend`, `encoder`, and `decoder`, releasing all OS memory between components.
3. **Selective lazy loading (`SafetensorsIndex`)**: Uses `safetensors.safe_open` so each component reads only its own tensor keys (e.g., `decoder` never loads `audio_tower` weights).
4. **Pure-ORT quantization & eager cleanup**: Upstream weights are deleted before quantization, `scripts/quantize_onnx.py` never imports `torch`, and each FP32 graph is deleted immediately after its INT8 counterpart passes `patch_onnx`.
5. **ECS escape hatch**: `publish.yml` supports `runner=self-hosted` for larger future models using an ephemeral cloud VM while keeping the exact same public audit trail.

### 3.2 Handling the 2 GiB ONNX Protobuf Limit
- For `1.7B`, FP32 `decoder.onnx` (~7.75 GiB) and quantized `decoder.int8.onnx` (~1.94 GiB) approach or exceed ONNX Protobuf's hard 2 GiB single-file limit.
- Raw `torch.onnx.export` writes scattered tensor files inside a temporary `_tmp_<component>/` directory; `scripts/onnx_utils.py:patch_onnx` consolidates them into a single `<model>.onnx.data` file using a **plain relative filename** whenever total size reaches `external_data_threshold_mb` (default `1900 MiB`), and collapses smaller models (e.g., `0.6B` INT8 at `721 MiB`) back into a clean single `.onnx` file.
- `scripts/verify_runtime.py` symlinks exported files into a fresh temporary directory before constructing `sherpa_onnx.OfflineRecognizer` to prove no build-machine absolute paths leaked into the protobuf.

### 3.3 Encoder `QInt8` vs. Decoder `QUInt8` Quantization
- On x86_64 AVX2 CPUs without VNNI (including standard GitHub Actions runners), `MatMulInteger(uint8, int8)` with `reduce_range=False` can overflow signed `int16` accumulators (`VPMADDUBSW`), causing severe decoder logit corruption.
- Matching official `csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8`, `encoder` uses symmetric `QInt8` (`MatMul`, `Gemm`) while `decoder` uses asymmetric `QUInt8` (`MatMul`, `Gemm`, `Gather`).
- Programmatic parity verification of our `0.6B-int8` export against the official `csukuangfj2` release confirmed:
  - `tokenizer` (`vocab.json`, `merges.txt`, `tokenizer_config.json`): **100% SHA256 identical**
  - `conv_frontend.onnx`: **`max_abs_diff = 0.0`** (bit-exact)
  - `encoder.int8.onnx`: **`max_abs_diff = 1.12e-8`**, `cosine_sim = 1.000000`
  - `decoder.int8.onnx`: **`max_abs_diff = 0.0`** across all 1,215,488 logits (`top1 = 100%`, `top5 = 100%`)
  - 15-file official multilingual/noise benchmark: equivalent RTF (`0.105` vs `0.103`) and slightly lower CER (`54.66%` vs `55.04%`).

### 3.4 Unified Python 3.14 Toolchain & Zero External Gate Links
- `.python-version` (`3.14`) and `pyproject.toml` (PEP 735 `[dependency-groups]`: `base`, `dev`, `onnx`, `export`, `verify`) serve as the single source of truth for both local `make check` and CI workflows.
- Verification audio clips are self-hosted in `tests/fixtures/` so CI runtime gates never break due to external URL removal or throttling.

---

## 4. Adding a New Model

1. Pin the upstream Hugging Face repository and full 40-character commit SHA in a new `configs/<model-name>.yaml`.
2. Add the config filename to the `workflow_dispatch` choice list in `.github/workflows/publish.yml`.
3. Run `make check` locally, commit, and push.
4. Run `Publish Model` with `publish=false` (dry-run) to inspect sizes, contract summary, and runtime verification output.
5. Run `Publish Model` with `publish=true` and a CalVer tag (`vYY.M.D`, no leading zeros) to publish to Hugging Face and attach provenance files to the GitHub Release.
