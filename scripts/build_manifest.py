#!/usr/bin/env python3
"""Generate checksums.sha256, meta.json, and HF Model Card README.md for an exported model."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from config_loader import load_config, resolve_out_dir

GENERATED_FILES = {"checksums.sha256", "meta.json", "README.md"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("local/out"))
    parser.add_argument("--version", type=str, default="")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_artifact_files(out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(out_dir).as_posix()
        if rel in GENERATED_FILES or rel.startswith(("_tmp_", ".")):
            continue
        records.append(
            {
                "path": rel,
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if not records:
        raise RuntimeError(f"no artifact files found in {out_dir}")
    return records


def build_meta(
    cfg: dict[str, Any],
    files: list[dict[str, Any]],
    version: str,
) -> dict[str, Any]:
    export_cfg = cfg["export"]
    upstream = cfg["upstream"]
    has_external_data = any(f["path"].endswith(".onnx.data") for f in files)
    quant = "int8_dynamic" if bool(export_cfg.get("quantize_int8", True)) else "fp32"

    gh_repo = os.environ.get("GITHUB_REPOSITORY", "chinayin/sherpa-onnx-models")
    gh_sha = os.environ.get("GITHUB_SHA", "")
    gh_server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    gh_run_id = os.environ.get("GITHUB_RUN_ID", "")
    run_url = f"{gh_server}/{gh_repo}/actions/runs/{gh_run_id}" if gh_run_id else ""

    return {
        "schema_version": 1,
        "model_id": cfg["model_id"],
        "family": cfg["family"],
        "version": version or "dev",
        "upstream": {
            "source": upstream["source"],
            "repo": upstream["repo"],
            "revision": upstream["revision"],
            "license": upstream["license"],
        },
        "export": {
            "chunk_size": int(export_cfg["chunk_size"]),
            "max_total_len": int(export_cfg["max_total_len"]),
            "opset": int(export_cfg["opset"]),
            "quantization": quant,
            "decoder_mode": export_cfg.get("decoder_mode", "dynamic")
            if quant == "int8_dynamic"
            else "fp32",
            "external_data": has_external_data,
        },
        "toolchain": {
            "python": platform.python_version(),
            "torch": _pkg_version("torch"),
            "onnx": _pkg_version("onnx"),
            "onnxruntime": _pkg_version("onnxruntime"),
            "sherpa_onnx": _pkg_version("sherpa-onnx"),
            "safetensors": _pkg_version("safetensors"),
        },
        "build": {
            "repo": gh_repo,
            "commit": gh_sha,
            "run_url": run_url,
            "built_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "files": files,
    }


def render_model_card(cfg: dict[str, Any], meta: dict[str, Any]) -> str:
    upstream = cfg["upstream"]
    publish = cfg["publish"]
    export_meta = meta["export"]
    build_meta = meta["build"]
    hf_repo = publish["hf_repo"]
    rev = upstream["revision"]
    short_rev = rev[:7]
    license_slug = str(upstream["license"]).lower()

    file_rows = "\n".join(
        f"| `{f['path']}` | {f['size'] / (1024 * 1024):.1f} MiB | `{f['sha256'][:16]}...` |"
        for f in meta["files"]
    )
    run_line = (
        f"- **Build log**: [{build_meta['run_url']}]({build_meta['run_url']})\n"
        if build_meta["run_url"]
        else ""
    )
    enc_file = (
        "encoder.int8.onnx"
        if export_meta["quantization"] == "int8_dynamic"
        else "encoder.onnx"
    )
    dec_file = (
        "decoder.int8.onnx"
        if export_meta["quantization"] == "int8_dynamic"
        else "decoder.onnx"
    )

    return f"""---
license: {license_slug}
base_model: {upstream["repo"]}
tags:
  - sherpa-onnx
  - onnx
  - qwen3-asr
  - automatic-speech-recognition
---

# {cfg["model_id"]}

ONNX export of [`{upstream["repo"]}`](https://huggingface.co/{upstream["repo"]}) (`{short_rev}`) packaged for [`k2-fsa/sherpa-onnx`](https://github.com/k2-fsa/sherpa-onnx)'s `OfflineQwen3ASRModel`.

## Provenance

- **Upstream weights**: `{upstream["repo"]}` @ [`{rev}`](https://huggingface.co/{upstream["repo"]}/tree/{rev}) (`{upstream["license"]}`)
- **Export recipe**: [`{build_meta["repo"]}`](https://github.com/{build_meta["repo"]}) (`{build_meta["commit"] or "local"}`)
{run_line}- **Release version**: `{meta["version"]}`
- **Quantization**: `{export_meta["quantization"]}` (`max_total_len={export_meta["max_total_len"]}`, `opset={export_meta["opset"]}`, `external_data={export_meta["external_data"]}`)
- **Decoder mode**: `{export_meta["decoder_mode"]}`
- **Built at**: `{build_meta["built_at"]}`

Full build metadata is recorded in `meta.json` and file digests in `checksums.sha256`.

## Files

| File | Size | SHA256 (prefix) |
| :--- | ---: | :--- |
{file_rows}

## Download & Verify

```bash
hf download {hf_repo} --revision {meta["version"]} --local-dir ./{cfg["model_id"]}
(cd ./{cfg["model_id"]} && sha256sum -c checksums.sha256)
```

## Usage with `sherpa-onnx`

```python
import sherpa_onnx

recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
    conv_frontend="./{cfg["model_id"]}/conv_frontend.onnx",
    encoder="./{cfg["model_id"]}/{enc_file}",
    decoder="./{cfg["model_id"]}/{dec_file}",
    tokenizer="./{cfg["model_id"]}/tokenizer",
    max_total_len={export_meta["max_total_len"]},
    provider="cpu",
)
```

## License

Derivative ONNX export of `{upstream["repo"]}` under `{upstream["license"]}`. Modifications: three-stage ONNX graph export and `{export_meta["quantization"]}` quantization for `sherpa-onnx`.
"""


def write_manifest_bundle(
    cfg: dict[str, Any], out_dir: Path, version: str = ""
) -> dict[str, Any]:
    files = collect_artifact_files(out_dir)
    meta = build_meta(cfg=cfg, files=files, version=version)

    checksum_lines = [f"{f['sha256']}  {f['path']}" for f in files]
    (out_dir / "checksums.sha256").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "README.md").write_text(render_model_card(cfg, meta), encoding="utf-8")
    return meta


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    out_dir = resolve_out_dir(cfg, args.out_root)
    if cfg["upstream"]["repo"] == "Qwen/Qwen3-ASR-1.7B" and cfg["export"].get(
        "quantize_int8", True
    ):
        import onnx
        from experiment_decoder import check_decoder_mode

        graph = onnx.load(out_dir / "decoder.int8.onnx", load_external_data=False)
        check_decoder_mode(graph, cfg["export"].get("decoder_mode", "dynamic"))
    meta = write_manifest_bundle(cfg=cfg, out_dir=out_dir, version=args.version)
    print(
        f"[manifest] wrote checksums.sha256, meta.json, README.md ({len(meta['files'])} files)",
        flush=True,
    )


if __name__ == "__main__":
    main()
