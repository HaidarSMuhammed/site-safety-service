"""Construction-PPE images, their labels, and a fingerprint that identifies an evaluation set."""
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "person", "no_helmet", "no_goggles", "no_gloves",
         "no_boots", "forklift", "no_vest"]


def download(root=Path("data")):
    folder = root / "construction-ppe"
    if not folder.exists():
        root.mkdir(exist_ok=True)
        archive = root / "ppe.zip"
        print("downloading Construction-PPE (648 MB)", flush=True)
        urllib.request.urlretrieve(URL, archive)
        zipfile.ZipFile(archive).extractall(root)
        archive.unlink()
    return folder


def splits(root, dev=100, seed=0):
    """Same split as training: the published validation images are the test set, dev comes out of the train part."""
    train = sorted((root / "images/train").glob("*.jpg"))
    order = np.random.default_rng(seed).permutation(len(train))
    return {"train": [train[i] for i in order[dev:]], "dev": [train[i] for i in order[:dev]],
            "test": sorted((root / "images/val").glob("*.jpg"))}


def label_path(image_path):
    path = Path(image_path)
    return path.parents[2] / "labels" / path.parent.name / (path.stem + ".txt")


def read_truth(image_path, width, height):
    """(classes, pixel corner boxes) from the label file that belongs to an image."""
    path = label_path(image_path)
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4), np.float32)
    rows = np.array(rows, float)
    centre, size = rows[:, 1:3], rows[:, 3:5]
    boxes = np.concatenate([centre - size / 2, centre + size / 2], 1) * [width, height, width, height]
    return rows[:, 0].astype(int), boxes.astype(np.float32)


def fingerprint(paths):
    """Hash over names, pixels and labels: two evaluations are comparable only if this matches."""
    h = hashlib.sha256()
    for path in sorted(paths, key=lambda p: Path(p).name):
        label = label_path(path)
        for part in (Path(path).name.encode(), Path(path).read_bytes(), label.read_bytes() if label.exists() else b""):
            h.update(hashlib.sha256(part).digest())
    return h.hexdigest()
