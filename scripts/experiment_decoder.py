#!/usr/bin/env python3
"""Build an offline Qwen3-ASR decoder variant from the factory's dynamic INT8 export.

Example (run in the repository with the onnx dependency group installed):
    python scripts/experiment_decoder.py MODEL/decoder.int8.onnx NEW_DIR --select /down_proj

The output only contains decoder.onnx and its external data. Use the original
frontend, encoder and tokenizer. A stale decoder.int8.onnx in the same directory
would take precedence in the runtime verifier.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import onnx
from config_loader import DECODER_PROJECTIONS
from onnx import TensorProto, helper
from onnx_utils import validate_external_data_paths


def rewrite_decoder(model: onnx.ModelProto, select: str) -> int:
    """Replace matching integer products with weight-only DQ and float MatMul.

    Keep the original per-channel quantized tensors and all graph inputs/outputs.
    An execution provider may fuse this pattern again at session initialization.
    """
    pattern = re.compile(select)
    graph = model.graph
    params = {p.name: p for p in graph.initializer}
    quantizers = {
        n.output[0]: n for n in graph.node if n.op_type == "DynamicQuantizeLinear"
    }
    by_name = {n.name: n for n in graph.node if n.name}
    replacements = {}
    remove = set()

    # Check the integer product, cast and both scale multiplications. Never guess that
    # an arbitrary MatMulInteger or a differently quantized model is equivalent.
    for mm in graph.node:
        if mm.op_type != "MatMulInteger" or not pattern.search(mm.name):
            continue
        if len(mm.input) != 4:
            raise ValueError(f"Expected two zero points at {mm.name}")
        x, weight, x_zero, w_zero = mm.input
        q = quantizers.get(x)
        scales = by_name.get(mm.name + "_scales_mul")
        cast = by_name.get(mm.output[0] + "_cast")
        result = by_name.get(mm.name + "_output_scale_mul")
        if not (
            q
            and q.output[2] == x_zero
            and scales
            and scales.op_type == "Mul"
            and scales.input[0] == q.output[1]
            and cast
            and cast.op_type == "Cast"
            and cast.input[0] == mm.output[0]
            and result
            and result.op_type == "Mul"
            and set(result.input) == {cast.output[0], scales.output[0]}
        ):
            raise ValueError(f"Unexpected dynamic quantization pattern at {mm.name}")
        w_scale = scales.input[1]
        w = params.get(weight)
        if not (
            w
            and w.data_type == TensorProto.UINT8
            and len(w.dims) == 2
            and w_zero in params
            and w_scale in params
            and params[w_zero].data_type == TensorProto.UINT8
            and params[w_scale].data_type == TensorProto.FLOAT
            and list(params[w_scale].dims) == list(params[w_zero].dims) == [w.dims[1]]
        ):
            raise ValueError(f"Expected per-output-channel QUInt8 weights at {mm.name}")

        dequantized = weight + "_dequantized"
        replacements[result.name] = (
            helper.make_node(
                "DequantizeLinear",
                [weight, w_scale, w_zero],
                [dequantized],
                name=mm.name + "_weight_dq",
                axis=1,
            ),
            helper.make_node(
                "MatMul",
                [q.input[0], dequantized],
                list(result.output),
                name=mm.name + "_float",
            ),
        )
        remove.update([mm.name, cast.name, scales.name])

    if not replacements:
        raise ValueError(f"No MatMulInteger matched {select!r}")

    nodes = []
    for node in graph.node:
        if node.name not in remove:
            nodes.extend(replacements.get(node.name, (node,)))

    # Q/K/V and gate/up projections can share a single activation quantizer.
    used = {name for node in nodes for name in node.input}
    used.update(o.name for o in graph.output)
    del graph.node[:]
    graph.node.extend(
        n
        for n in nodes
        if n.op_type != "DynamicQuantizeLinear" or not used.isdisjoint(n.output)
    )
    return len(replacements)


def check_decoder_mode(model: onnx.ModelProto, mode: str) -> None:
    """Check the selected 1.7B projections before publishing the recipe."""
    actual = {
        n.name
        for n in model.graph.node
        if n.op_type == "MatMul" and n.name.endswith("/MatMul_quant_float")
    }
    expected = {f"/{name}/MatMul_quant_float" for name in DECODER_PROJECTIONS[mode]}
    if actual != expected:
        raise ValueError(f"Decoder graph does not match decoder_mode={mode}")


def apply_decoder_mode(path: Path, mode: str) -> None:
    """Update the final graph in place, leaving any external weights untouched."""
    if mode == "dynamic":
        return
    select = r"^/(" + "|".join(DECODER_PROJECTIONS[mode]) + r")/"
    model = onnx.load(path, load_external_data=False)
    count = rewrite_decoder(model, select)
    check_decoder_mode(model, mode)
    with NamedTemporaryFile(
        dir=path.parent, suffix=".onnx", delete_on_close=False
    ) as tmp:
        tmp.write(model.SerializeToString())
        tmp.close()
        onnx.checker.check_model(tmp.name)
        shutil.copymode(path, tmp.name)
        Path(tmp.name).replace(path)
    print(f"[quantize] decoder_mode={mode}, converted {count} projections", flush=True)


def build(source: Path, output: Path, select: str) -> int:
    """Write a standalone decoder directory without modifying the source model."""
    locations = validate_external_data_paths(source)
    if "decoder.onnx" in locations:
        raise ValueError("External weight filename conflicts with decoder.onnx")
    model = onnx.load(source, load_external_data=False)
    count = rewrite_decoder(model, select)
    output.mkdir()
    try:
        for name in locations:
            shutil.copyfile(source.parent / name, output / name)
        dst = output / "decoder.onnx"
        dst.write_bytes(model.SerializeToString())
        onnx.checker.check_model(str(dst))
    except Exception:
        shutil.rmtree(output)
        raise
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to decoder.int8.onnx")
    parser.add_argument("output", type=Path, help="New directory for the decoder only")
    parser.add_argument(
        "--select", required=True, help="Regex on MatMulInteger node names"
    )
    args = parser.parse_args()
    count = build(args.source, args.output, args.select)
    print(f"Converted {count} projections in {args.output / 'decoder.onnx'}")


if __name__ == "__main__":
    main()
