"""A model folder: model.onnx (or PyTorch weights) plus optional release.json and drift_reference.json.

A deployment folder holds several of them and a file `current` that names the live one (see deploy.py)."""
import hashlib
import json
import os
from pathlib import Path

CURRENT = "current"
THRESHOLD = 0.4   # chosen on development images when the detector was trained


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def write_text(path, text):
    """Write next to the file, then swap it in, so a reader sees the old text or the new text and never half of it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(path.name + ".tmp")
    with open(fresh, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(fresh, path)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=1))


def open_release(folder):
    """(model path, info, drift reference). Refuses a model file that differs from the one that was released."""
    folder = Path(folder)
    if (folder / CURRENT).exists():
        folder = folder / "versions" / (folder / CURRENT).read_text().strip()
    model = folder / "model.onnx" if (folder / "model.onnx").exists() else folder
    weights = model if model.is_file() else folder / "model.safetensors"
    if not weights.exists():
        raise FileNotFoundError(f"no model.onnx or model.safetensors in {folder}")
    digest = sha256(weights)
    info = read_json(folder / "release.json", {})
    if info.get("sha256", digest) != digest:
        raise ValueError(f"{weights} does not match the hash in release.json")
    info = {"threshold": THRESHOLD, "metrics": None, "version": None, **info, "sha256": digest}
    return model, info, read_json(folder / "drift_reference.json")
