"""ONNX patching (with >2 GiB external data support) and contract verification."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

REDUCE_OPS = {
    "ReduceMean",
    "ReduceSum",
    "ReduceMax",
    "ReduceMin",
    "ReduceProd",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "ReduceSumSquare",
}


def _reduce_axes_is_attr(op_type: str, opset: int) -> bool:
    if op_type == "ReduceSum":
        return opset < 13
    return opset < 18


def model_disk_bytes(onnx_path: Path) -> int:
    """Estimate serialized bytes for an ONNX model plus its referenced external data."""
    import onnx
    from onnx import TensorProto

    total = onnx_path.stat().st_size
    model = onnx.load_model(str(onnx_path), load_external_data=False)
    seen_files: set[str] = set()
    for init in model.graph.initializer:
        if init.data_location == TensorProto.EXTERNAL:
            for kv in init.external_data:
                if kv.key == "location" and kv.value not in seen_files:
                    seen_files.add(kv.value)
                    ext = onnx_path.parent / kv.value
                    if ext.is_file():
                        total += ext.stat().st_size
    return total


def patch_onnx(
    path_in: str | Path,
    path_out: str | Path,
    opset: int = 17,
    ir: int = 9,
    external_data_threshold_mb: int = 1900,
) -> bool:
    """Normalize opset/IR and save cleanly as single-file or consolidated .onnx.data.

    Returns True when external data was written alongside path_out, False otherwise.
    """
    import onnx
    from onnx import helper, numpy_helper

    src = Path(path_in)
    dst = Path(path_out)
    dst.parent.mkdir(parents=True, exist_ok=True)

    est_bytes = model_disk_bytes(src)
    threshold_bytes = int(external_data_threshold_mb) * 1024 * 1024
    use_external = est_bytes >= threshold_bytes

    model = onnx.load_model(str(src), load_external_data=True)
    inits = {it.name: it for it in model.graph.initializer}
    for node in model.graph.node:
        if (
            node.op_type in REDUCE_OPS
            and len(node.input) == 2
            and _reduce_axes_is_attr(node.op_type, opset)
        ):
            axes_name = node.input[1]
            if axes_name in inits:
                axes = [
                    int(x) for x in numpy_helper.to_array(inits[axes_name]).reshape(-1)
                ]
                node.input.pop(1)
                keep = [a for a in node.attribute if a.name != "axes"]
                del node.attribute[:]
                node.attribute.extend(keep)
                node.attribute.append(helper.make_attribute("axes", axes))
        if node.op_type == "Split":
            if opset < 18:
                keep = [a for a in node.attribute if a.name != "num_outputs"]
                del node.attribute[:]
                node.attribute.extend(keep)
            if len(node.output) == 1:
                inp0, out0 = node.input[0], node.output[0]
                node.op_type = "Identity"
                del node.input[:]
                node.input.append(inp0)
                del node.output[:]
                node.output.append(out0)
                del node.attribute[:]

    if not model.graph.name:
        model.graph.name = "graph_0"
    del model.opset_import[:]
    model.opset_import.append(helper.make_operatorsetid("", int(opset)))
    model.ir_version = int(ir)

    # 再按 protobuf 实际大小核对一次，防止估小触碰 2 GiB 硬上限
    if not use_external and model.ByteSize() >= threshold_bytes:
        use_external = True

    tmp_onnx = dst.parent / f".{dst.name}.tmp.onnx"
    final_data_name = f"{dst.name}.data"
    tmp_data_name = f".{dst.name}.tmp.data"
    tmp_data_path = dst.parent / tmp_data_name
    final_data_path = dst.parent / final_data_name

    for stale in (tmp_onnx, tmp_data_path):
        if stale.exists():
            stale.unlink()

    try:
        if use_external:
            # 直接按最终相对文件名写入外置权重，校验通过后原地切换，保证 protobuf 中 location 为纯相对路径
            if final_data_path.exists() and src.resolve() != dst.resolve():
                final_data_path.unlink()
            # 当 src == dst（原地覆盖）时先用临时目录隔离，避免读写同一 .data 文件冲突
            if src.resolve() == dst.resolve():
                staging = dst.parent / f".staging_{dst.stem}"
                staging.mkdir(parents=True, exist_ok=True)
                staged_onnx = staging / dst.name
                staged_data = staging / final_data_name
                onnx.save_model(
                    model,
                    str(staged_onnx),
                    save_as_external_data=True,
                    all_tensors_to_one_file=True,
                    location=final_data_name,
                    size_threshold=1024,
                )
                onnx.checker.check_model(str(staged_onnx))
                os.replace(staged_data, final_data_path)
                os.replace(staged_onnx, dst)
                staging.rmdir()
            else:
                onnx.save_model(
                    model,
                    str(tmp_onnx),
                    save_as_external_data=True,
                    all_tensors_to_one_file=True,
                    location=final_data_name,
                    size_threshold=1024,
                )
                onnx.checker.check_model(str(tmp_onnx))
                os.replace(tmp_onnx, dst)
        else:
            onnx.save_model(model, str(tmp_onnx), save_as_external_data=False)
            onnx.checker.check_model(str(tmp_onnx))
            os.replace(tmp_onnx, dst)
            if final_data_path.exists():
                final_data_path.unlink()
    except Exception:
        if tmp_onnx.exists():
            tmp_onnx.unlink()
        raise

    return use_external


def validate_external_data_paths(onnx_path: Path) -> list[str]:
    """Verify all external tensor references use safe relative filenames in the same dir."""
    import onnx
    from onnx import TensorProto

    model = onnx.load_model(str(onnx_path), load_external_data=False)
    locations: list[str] = []
    seen: set[str] = set()
    for init in model.graph.initializer:
        if init.data_location != TensorProto.EXTERNAL:
            continue
        loc = ""
        for kv in init.external_data:
            if kv.key == "location":
                loc = kv.value
                break
        if not loc:
            raise ValueError(
                f"{onnx_path}: external tensor {init.name!r} has empty location"
            )
        if os.path.isabs(loc) or "/" in loc or "\\" in loc or ".." in loc:
            raise ValueError(
                f"{onnx_path}: external data location must be a plain relative filename, got {loc!r}"
            )
        ext_file = onnx_path.parent / loc
        if not ext_file.is_file():
            raise FileNotFoundError(
                f"{onnx_path}: referenced external data file missing: {ext_file}"
            )
        if loc not in seen:
            seen.add(loc)
            locations.append(loc)
    return locations


def _pick_component(out_dir: Path, prefer_int8: bool, stem: str) -> Path:
    candidates = (
        (f"{stem}.int8.onnx", f"{stem}.onnx") if prefer_int8 else (f"{stem}.onnx",)
    )
    for name in candidates:
        p = out_dir / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"none of {candidates} found in {out_dir}")


def validate_qwen3_asr_contract(
    out_dir: Path,
    max_total_len: int,
    prefer_int8: bool = True,
) -> dict[str, Any]:
    """Validate sherpa-onnx OfflineQwen3ASRModel graph contract on exported ONNX files."""
    import onnx

    tok_vocab = out_dir / "tokenizer" / "vocab.json"
    if not tok_vocab.is_file():
        raise FileNotFoundError(f"missing tokenizer/vocab.json in {out_dir}")

    conv_path = out_dir / "conv_frontend.onnx"
    if not conv_path.is_file():
        raise FileNotFoundError(f"missing conv_frontend.onnx in {out_dir}")
    enc_path = _pick_component(out_dir, prefer_int8=prefer_int8, stem="encoder")
    dec_path = _pick_component(out_dir, prefer_int8=prefer_int8, stem="decoder")

    summary: dict[str, Any] = {}

    # 1. conv_frontend
    conv_m = onnx.load_model(str(conv_path), load_external_data=False)
    conv_in = [i.name for i in conv_m.graph.input]
    conv_out = [o.name for o in conv_m.graph.output]
    if conv_in != ["input_features"] or conv_out != ["conv_output"]:
        raise ValueError(f"conv_frontend IO mismatch: in={conv_in}, out={conv_out}")
    summary["conv_frontend"] = {
        "file": conv_path.name,
        "external_data": validate_external_data_paths(conv_path),
    }

    # 2. encoder
    enc_m = onnx.load_model(str(enc_path), load_external_data=False)
    enc_in = [i.name for i in enc_m.graph.input]
    enc_out = [o.name for o in enc_m.graph.output]
    if enc_in != ["input_features", "feature_attention_mask"] or enc_out != [
        "audio_features"
    ]:
        raise ValueError(f"encoder IO mismatch: in={enc_in}, out={enc_out}")
    summary["encoder"] = {
        "file": enc_path.name,
        "external_data": validate_external_data_paths(enc_path),
    }

    # 3. decoder
    dec_m = onnx.load_model(str(dec_path), load_external_data=False)
    dec_in = [i.name for i in dec_m.graph.input]
    dec_out = [o.name for o in dec_m.graph.output]
    if len(dec_out) < 3 or (len(dec_out) - 1) % 2 != 0:
        raise ValueError(f"decoder output count invalid: {len(dec_out)}")
    num_layers = (len(dec_out) - 1) // 2
    expected_in = [
        "input_ids",
        "audio_features",
        "attention_mask",
        "cache_position",
    ] + [
        f"cache_key_{i}" if j == 0 else f"cache_value_{i}"
        for i in range(num_layers)
        for j in range(2)
    ]
    expected_out = ["logits"] + [
        f"key_delta_{i}" if j == 0 else f"value_delta_{i}"
        for i in range(num_layers)
        for j in range(2)
    ]
    if dec_in != expected_in:
        raise ValueError(
            f"decoder inputs mismatch: expected {len(expected_in)} inputs, got {len(dec_in)}"
        )
    if dec_out != expected_out:
        raise ValueError(
            f"decoder outputs mismatch: expected {len(expected_out)} outputs, got {len(dec_out)}"
        )

    cache_k0_shape = dec_m.graph.input[4].type.tensor_type.shape.dim
    if len(cache_k0_shape) < 2 or cache_k0_shape[1].dim_value != max_total_len:
        actual = cache_k0_shape[1].dim_value if len(cache_k0_shape) >= 2 else None
        raise ValueError(
            f"decoder cache_key_0 dim[1] mismatch: expected max_total_len={max_total_len}, got {actual}"
        )

    summary["decoder"] = {
        "file": dec_path.name,
        "num_layers": num_layers,
        "max_total_len": max_total_len,
        "external_data": validate_external_data_paths(dec_path),
    }
    return summary
