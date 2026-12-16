"""Offline decoder graph and relocation checks. No model download needed."""

from __future__ import annotations

from pathlib import Path

import pytest

onnx = pytest.importorskip("onnx")
np = pytest.importorskip("numpy")
ort = pytest.importorskip("onnxruntime")


@pytest.fixture
def decoder(tmp_path: Path) -> Path:
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.quantization import QuantType, quantize_dynamic

    rng = np.random.default_rng(123)
    weights = []
    outputs = []
    nodes = []
    for name in ("gate_proj", "up_proj"):
        w = rng.normal(size=(32, 8)).astype("float32")
        weights.append(numpy_helper.from_array(w, name + "_w"))
        outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 8]))
        nodes.append(
            helper.make_node(
                "MatMul", ["x", name + "_w"], [name], name=f"/{name}/MatMul"
            )
        )
    graph = helper.make_graph(
        nodes,
        "test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 32])],
        outputs,
        initializer=weights,
    )
    fp32 = tmp_path / "fp32.onnx"
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )
    onnx.save(model, fp32)
    source = tmp_path / "decoder.int8.onnx"
    quantize_dynamic(fp32, source, weight_type=QuantType.QUInt8, per_channel=True)
    return source


def test_shared_quantizer_and_values(decoder: Path, tmp_path: Path) -> None:
    from experiment_decoder import build

    original = decoder.read_bytes()
    dst = tmp_path / "variant"
    assert build(decoder, dst, "/gate_proj/") == 1
    assert decoder.read_bytes() == original
    model = onnx.load(dst / "decoder.onnx")
    ops = [node.op_type for node in model.graph.node]
    assert ops.count("DynamicQuantizeLinear") == 1
    assert ops.count("MatMulInteger") == 1
    assert ops.count("MatMul") == 1
    dq = next(n for n in model.graph.node if n.op_type == "DequantizeLinear")
    weights = {w.name: onnx.numpy_helper.to_array(w) for w in model.graph.initializer}
    w, scale, zero = (weights[key] for key in dq.input)
    x = np.linspace(-0.2, 0.3, 32, dtype="float32")[None, :]
    x[0, 1] = 100
    # Measure graph semantics before any provider-specific MatMulNBits fusion.
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    def run(path: Path):
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        return session.run(None, {"x": x})

    old = run(decoder)
    new = run(dst / "decoder.onnx")
    np.testing.assert_allclose(
        new[0], x @ ((w.astype("float32") - zero) * scale), atol=1e-4
    )
    assert not np.allclose(new[0], old[0])
    np.testing.assert_array_equal(new[1], old[1])


def test_relocated_external_weights(decoder: Path, tmp_path: Path) -> None:
    from experiment_decoder import build

    source = tmp_path / "external.onnx"
    onnx.save_model(
        onnx.load(decoder),
        str(source),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="weights.data",
        size_threshold=0,
    )
    out = tmp_path / "test"
    assert build(source, out, ".*") == 2
    assert (out / "weights.data").read_bytes() == (
        tmp_path / "weights.data"
    ).read_bytes()
    moved = out.rename(tmp_path / "moved")
    model = onnx.load(moved / "decoder.onnx")
    assert [o.name for o in model.graph.output] == ["gate_proj", "up_proj"]
    assert not any(
        n.op_type in {"DynamicQuantizeLinear", "MatMulInteger"}
        for n in model.graph.node
    )


def test_reject_invalid_or_existing_output(decoder: Path, tmp_path: Path) -> None:
    from experiment_decoder import build

    out = tmp_path / "test"
    with pytest.raises(ValueError, match="No MatMulInteger"):
        build(decoder, out, "absent")
    assert not out.exists()
    with pytest.raises(FileExistsError):
        build(decoder, tmp_path, ".*")
    assert decoder.is_file()
    model = onnx.load(decoder)
    scales = next(n for n in model.graph.node if n.name.endswith("_scales_mul"))
    scales.input.reverse()
    onnx.save(model, decoder)
    with pytest.raises(ValueError, match="Unexpected dynamic quantization"):
        build(decoder, out, ".*")
    assert not out.exists()


@pytest.mark.parametrize(
    "mode,count", [("dynamic", 0), ("down_proj_2", 1), ("down_proj_all", 28)]
)
def test_factory_decoder_modes(mode: str, count: int, tmp_path: Path) -> None:
    from experiment_decoder import apply_decoder_mode, check_decoder_mode
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.quantization import QuantType, quantize_dynamic

    names = ["down_proj"] + [f"down_proj_{i}" for i in range(1, 28)]
    rng = np.random.default_rng(20)
    graph = helper.make_graph(
        [
            helper.make_node(
                "MatMul", ["x", name + "w"], [name], name=f"/{name}/MatMul"
            )
            for name in names
        ],
        "decoder",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 8])
            for name in names
        ],
        [
            numpy_helper.from_array(
                rng.normal(size=(8, 8)).astype("float32"), name + "w"
            )
            for name in names
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )
    path = tmp_path / "decoder.int8.onnx"
    quantize_dynamic(model, path, weight_type=QuantType.QUInt8, per_channel=True)
    before = path.read_bytes()
    apply_decoder_mode(path, mode)
    result = onnx.load(path)
    check_decoder_mode(result, mode)
    assert sum(n.op_type == "MatMulInteger" for n in result.graph.node) == 28 - count
    if mode == "dynamic":
        assert path.read_bytes() == before
    else:
        with pytest.raises(ValueError, match="does not match"):
            check_decoder_mode(result, "dynamic")
    if count == 1:
        assert any(
            n.name == "/down_proj_2/MatMul_quant_float" for n in result.graph.node
        )


def test_incomplete_projection_set_keeps_original(decoder: Path) -> None:
    from experiment_decoder import apply_decoder_mode

    graph = onnx.load(decoder)
    for node in graph.graph.node:
        node.name = node.name.replace("/up_proj/", "/down_proj/")
    onnx.save(graph, decoder)
    before = decoder.read_bytes()
    with pytest.raises(ValueError, match="does not match"):
        apply_decoder_mode(decoder, "down_proj_all")
    assert decoder.read_bytes() == before
