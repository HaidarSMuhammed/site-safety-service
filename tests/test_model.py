"""The real architecture at a tiny size: PyTorch backend, ONNX export and parity."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from sitesafety import parity  # noqa: E402
from sitesafety.detector import Detector  # noqa: E402
from sitesafety.pipeline import check  # noqa: E402
from sitesafety.tiny import save  # noqa: E402


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    return save(tmp_path_factory.mktemp("tiny"))


def picture():
    return np.random.default_rng(0).integers(0, 256, (640, 640, 3), np.uint8)


def test_pytorch_backend(weights):
    from PIL import Image
    detector = Detector(weights, threads=2)
    found = detector(picture(), (480, 640))
    assert len(found["scores"]) == 20 * 12 and found["boxes"].shape == (240, 4)
    body, row = check(detector, Image.fromarray(picture()), 0.99)
    assert body["workers"] == [] and row["confidence"] is None


def test_a_folder_with_other_weights_is_refused(weights, tmp_path):
    from safetensors.torch import load_file, save_file

    from sitesafety.model import load
    (tmp_path / "config.json").write_bytes((weights / "config.json").read_bytes())
    state = load_file(weights / "model.safetensors")
    save_file(dict(list(state.items())[:10]), tmp_path / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError):
        load(tmp_path)


def test_onnx_matches_pytorch(weights, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from sitesafety.export_onnx import export
    path = export(weights, tmp_path / "model.onnx")
    a, b = (Detector(p, threads=2)(picture(), (640, 640)) for p in (weights, path))
    threshold = float(np.sort(a["scores"])[-20])
    result = parity.compare(a, b, threshold, box_tol=1.0, score_tol=0.01)
    assert result["problems"] == []
