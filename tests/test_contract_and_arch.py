"""Offline tests for Qwen3-ASR config parsing and tokenizer copy helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def test_parse_nested_thinker_config() -> None:
    from config_loader import parse_qwen3_asr_config

    raw_cfg = {
        "model_type": "qwen3_asr",
        "thinker_config": {
            "audio_config": {"d_model": 1024, "num_mel_bins": 128},
            "text_config": {"hidden_size": 2048, "tie_word_embeddings": True},
            "audio_token_id": 151676,
        },
    }
    audio_cfg, text_cfg, audio_token_id, tie_emb = parse_qwen3_asr_config(raw_cfg)
    assert audio_cfg["d_model"] == 1024
    assert text_cfg["hidden_size"] == 2048
    assert audio_token_id == 151676
    assert tie_emb is True


def test_parse_flat_config() -> None:
    from config_loader import parse_qwen3_asr_config

    raw_cfg = {
        "audio_config": {"d_model": 896, "num_mel_bins": 128},
        "text_config": {"hidden_size": 1024},
        "audio_token_id": 151676,
        "tie_word_embeddings": False,
    }
    audio_cfg, text_cfg, audio_token_id, tie_emb = parse_qwen3_asr_config(raw_cfg)
    assert audio_cfg["d_model"] == 896
    assert text_cfg["hidden_size"] == 1024
    assert audio_token_id == 151676
    assert tie_emb is False


def test_validate_contract_synthetic_onnx(tmp_path: Path) -> None:
    if not _has_module("onnx"):
        pytest.skip("onnx not installed in lightweight offline dev env")
    import onnx
    from onnx import TensorProto, helper
    from onnx_utils import validate_qwen3_asr_contract

    out_dir = tmp_path / "model"
    (out_dir / "tokenizer").mkdir(parents=True)
    (out_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")

    # 1. conv_frontend.onnx
    conv_g = helper.make_graph(
        [helper.make_node("Identity", ["input_features"], ["conv_output"])],
        "conv",
        [
            helper.make_tensor_value_info(
                "input_features", TensorProto.FLOAT, ["batch", "n_frames", 128]
            )
        ],
        [
            helper.make_tensor_value_info(
                "conv_output", TensorProto.FLOAT, ["batch", "n_audio_tokens", 1024]
            )
        ],
    )
    onnx.save(helper.make_model(conv_g), str(out_dir / "conv_frontend.onnx"))

    # 2. encoder.int8.onnx
    enc_g = helper.make_graph(
        [helper.make_node("Identity", ["input_features"], ["audio_features"])],
        "enc",
        [
            helper.make_tensor_value_info(
                "input_features", TensorProto.FLOAT, ["batch", "n_audio_tokens", 1024]
            ),
            helper.make_tensor_value_info(
                "feature_attention_mask", TensorProto.BOOL, ["batch", "n_audio_tokens"]
            ),
        ],
        [
            helper.make_tensor_value_info(
                "audio_features", TensorProto.FLOAT, ["batch", "n_audio_tokens", 2048]
            )
        ],
    )
    onnx.save(helper.make_model(enc_g), str(out_dir / "encoder.int8.onnx"))

    # 3. decoder.int8.onnx (1 layer, max_total_len=1024)
    dec_in = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"]),
        helper.make_tensor_value_info(
            "audio_features", TensorProto.FLOAT, ["batch", "n_audio_tokens", 2048]
        ),
        helper.make_tensor_value_info(
            "attention_mask", TensorProto.INT64, ["batch", "seq"]
        ),
        helper.make_tensor_value_info("cache_position", TensorProto.INT64, ["seq"]),
        helper.make_tensor_value_info(
            "cache_key_0", TensorProto.FLOAT, ["batch", 1024, 8, 128]
        ),
        helper.make_tensor_value_info(
            "cache_value_0", TensorProto.FLOAT, ["batch", 1024, 8, 128]
        ),
    ]
    dec_out = [
        helper.make_tensor_value_info(
            "logits", TensorProto.FLOAT, ["batch", "seq", 151936]
        ),
        helper.make_tensor_value_info(
            "key_delta_0", TensorProto.FLOAT, ["batch", "seq", 8, 128]
        ),
        helper.make_tensor_value_info(
            "value_delta_0", TensorProto.FLOAT, ["batch", "seq", 8, 128]
        ),
    ]
    dec_g = helper.make_graph([], "dec", dec_in, dec_out)
    onnx.save(helper.make_model(dec_g), str(out_dir / "decoder.int8.onnx"))

    summary = validate_qwen3_asr_contract(out_dir, max_total_len=1024, prefer_int8=True)
    assert summary["decoder"]["num_layers"] == 1
    assert summary["decoder"]["max_total_len"] == 1024
