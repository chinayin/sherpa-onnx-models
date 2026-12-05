#!/usr/bin/env python3
"""Runtime verification gate using sherpa-onnx on a relocated clean copy of the artifacts."""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from config_loader import load_config, resolve_out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("local/out"))
    parser.add_argument(
        "--wav",
        type=Path,
        default=None,
        help="Optional 16 kHz mono WAV file for speech transcript assertion",
    )
    parser.add_argument(
        "--expect-substring",
        type=str,
        default="",
        help="Optional case-insensitive substring expected when --wav is provided",
    )
    return parser.parse_args()


def _pick(directory: Path, *names: str) -> Path:
    for name in names:
        p = directory / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"none of {names} found in {directory}")


def _stage_relocated_view(src_dir: Path, dst_dir: Path) -> None:
    """Symlink exported files into a brand-new directory to catch leaked absolute paths."""
    for item in src_dir.iterdir():
        if item.name.startswith("_tmp_") or item.name.startswith("."):
            continue
        os.symlink(item.resolve(), dst_dir / item.name)


def _decode(
    recognizer, samples: np.ndarray, sr: int = 16000, hotwords: str = ""
) -> tuple[str, float]:
    t0 = time.monotonic()
    stream = recognizer.create_stream()
    if hotwords:
        stream.set_option("hotwords", hotwords)
    stream.accept_waveform(sr, np.ascontiguousarray(samples, dtype=np.float32))
    recognizer.decode_stream(stream)
    elapsed = time.monotonic() - t0
    return (stream.result.text or "").strip(), elapsed


def main() -> None:
    import sherpa_onnx

    args = parse_args()
    cfg = load_config(args.config)
    out_dir = resolve_out_dir(cfg, args.out_root)
    max_total_len = int(cfg["export"]["max_total_len"])
    verify_cfg = cfg.get("verify") or {}
    num_threads = int(verify_cfg.get("num_threads", 4))
    max_new_tokens = int(verify_cfg.get("max_new_tokens", 128))

    with tempfile.TemporaryDirectory(prefix="sherpa_relocated_") as tmp:
        relocated = Path(tmp)
        _stage_relocated_view(out_dir, relocated)

        conv_frontend = _pick(relocated, "conv_frontend.onnx")
        encoder = _pick(relocated, "encoder.int8.onnx", "encoder.onnx")
        decoder = _pick(relocated, "decoder.int8.onnx", "decoder.onnx")
        tokenizer = relocated / "tokenizer"
        if not tokenizer.is_dir():
            raise FileNotFoundError(f"tokenizer directory missing in {relocated}")

        t0 = time.monotonic()
        recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(conv_frontend),
            encoder=str(encoder),
            decoder=str(decoder),
            tokenizer=str(tokenizer),
            num_threads=num_threads,
            provider="cpu",
            max_total_len=max_total_len,
            max_new_tokens=max_new_tokens,
            debug=False,
        )
        print(
            f"[verify] loaded recognizer from relocated dir in {time.monotonic() - t0:.2f}s",
            flush=True,
        )

        # Gate 1: 纯静音防幻觉检查（2s）
        silence = np.zeros(16000 * 2, dtype=np.float32)
        sil_text, sil_elapsed = _decode(recognizer, silence)
        print(
            f"[verify] silence(2.0s): elapsed={sil_elapsed:.2f}s text={sil_text!r}",
            flush=True,
        )
        if len(sil_text) > 12:
            raise RuntimeError(f"silence hallucination detected: {sil_text!r}")

        # Gate 2: 热词选项 + 10s 低能量音频，验证 KV-cache 长度分配与 hotwords 通路不崩溃
        t_axis = np.linspace(0.0, 10.0, 16000 * 10, endpoint=False, dtype=np.float32)
        tone = 0.01 * np.sin(2.0 * np.pi * 440.0 * t_axis)
        tone_text, tone_elapsed = _decode(
            recognizer, tone, hotwords="Qwen,sherpa-onnx,enterprise"
        )
        print(
            f"[verify] hotwords+10s: elapsed={tone_elapsed:.2f}s chars={len(tone_text)}",
            flush=True,
        )

        # Gate 3: 可选真实 WAV 语音断言
        if args.wav is not None:
            import soundfile as sf

            samples, sr = sf.read(str(args.wav), dtype="float32")
            if samples.ndim > 1:
                samples = samples[:, 0]
            wav_text, wav_elapsed = _decode(recognizer, samples, sr=sr)
            dur = len(samples) / float(sr)
            rtf = wav_elapsed / dur if dur > 0 else 0.0
            print(
                f"[verify] wav={args.wav} ({dur:.2f}s) elapsed={wav_elapsed:.2f}s "
                f"rtf={rtf:.3f} text={wav_text!r}",
                flush=True,
            )
            if not wav_text:
                raise RuntimeError(f"empty transcript for {args.wav}")
            if (
                args.expect_substring
                and args.expect_substring.lower() not in wav_text.lower()
            ):
                raise RuntimeError(
                    f"expected substring {args.expect_substring!r} not in {wav_text!r}"
                )

    print("[verify] all runtime gates passed", flush=True)


if __name__ == "__main__":
    main()
