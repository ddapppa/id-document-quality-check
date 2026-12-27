"""Versi INT8 dari model mainan. Butuh paket onnx, jadi dilewati di GitHub Actions."""
from types import SimpleNamespace

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")

from scripts.export_onnx import quantize  # noqa: E402
from src.inference import open_session  # noqa: E402

RNG = np.random.default_rng(0)
IMAGES = [RNG.random((1, 3, 24, 24), np.float32) for _ in range(8)]


@pytest.fixture
def toy_model(tmp_path):
    """Dua lapis konvolusi dengan bobot acak."""
    make, floats = onnx.helper, onnx.TensorProto.FLOAT
    weights = {"first": RNG.normal(0, 0.1, (32, 3, 3, 3)), "second": RNG.normal(0, 0.1, (32, 32, 3, 3))}
    nodes = [make.make_node("Conv", ["image", "first"], ["edges"], name="/block.0/Conv"), make.make_node("Relu", ["edges"], ["kept"]),
             make.make_node("Conv", ["kept", "second"], ["answer"], name="/block.1/Conv")]
    graph = make.make_graph(nodes, "mainan", [make.make_tensor_value_info("image", floats, [1, 3, 24, 24])], [make.make_tensor_value_info("answer", floats, [1, 32, 20, 20])],
                            [onnx.numpy_helper.from_array(value.astype(np.float32), name) for name, value in weights.items()])
    path = tmp_path / "full.onnx"
    onnx.save(make.make_model(graph, opset_imports=[make.make_opsetid("", 18)], ir_version=10), path)
    return path


def test_int8_model_is_smaller_and_gives_almost_the_same_answer(toy_model, tmp_path):
    small, checks = tmp_path / "small.onnx", []
    quantize(toy_model, small, iter(IMAGES), SimpleNamespace(check=lambda: checks.append(1)), ["Conv"], [])
    expected, answer = (open_session(path, threads=1).run(None, {"image": IMAGES[0]})[0] for path in (toy_model, small))
    assert small.stat().st_size < 0.5 * toy_model.stat().st_size
    assert 0 < np.abs(answer - expected).max() < 0.05 * np.abs(expected).max()
    assert len(checks) >= len(IMAGES)  # penjaga komputer tetap diperiksa selama kalibrasi


def test_chosen_blocks_stay_float(toy_model, tmp_path):
    small = tmp_path / "small.onnx"
    quantize(toy_model, small, iter(IMAGES), SimpleNamespace(check=lambda: None), ["Conv"], ["/block.0/"])
    kinds = {item.name: item.data_type for item in onnx.load(small).graph.initializer if item.name.startswith(("first", "second")) and len(item.dims) == 4}
    assert sorted(kinds.values()) == sorted([onnx.TensorProto.FLOAT, onnx.TensorProto.INT8]) and kinds["first"] == onnx.TensorProto.FLOAT
