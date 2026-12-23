"""Detection quality, alarm quality per worker, and latency of a detector."""
import os
import platform
import time

import numpy as np
from PIL import Image

from . import degrade
from .compliance import GEAR, workers
from .data import NAMES, read_truth
from .decode import above
from .imaging import square, tensor
from .signals import signals


def predict(detector, paths, threshold, change=None):
    """[(detections, truth)] and the label-free signals per image. change = (kind, strength) degrades the input."""
    results, rows = [], []
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            pixels, (height, width) = square(image)
        if change:
            pixels = degrade.apply(pixels, *change, seed=i)
        found = detector(pixels, (height, width))
        classes, boxes = read_truth(path, width, height)
        results.append((found, {"labels": classes, "boxes": boxes}))
        rows.append(signals(pixels, above(found, threshold)["scores"]))
    return results, rows


def average_precision(results):
    import torch
    from torchmetrics.detection import MeanAveragePrecision
    metric = MeanAveragePrecision(class_metrics=True)
    metric.warn_on_many_detections = False
    for p, t in results:
        metric.update([{k: torch.from_numpy(np.array(v)) for k, v in p.items()}],
                      [{k: torch.from_numpy(np.array(v)) for k, v in t.items()}])
    m = metric.compute()
    return {"map": m["map"].item(), "map50": m["map_50"].item(), "map_small": m["map_small"].item(),
            "map_large": m["map_large"].item()}


def overlap(a, b):
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(2)
    area = lambda v: (v[:, 2:] - v[:, :2]).prod(1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def alarm_counts(results, threshold):
    """Per gear type: alarms on workers whose gear is really missing, against the workers derived from the labels."""
    n = {g: {"tp": 0, "fp": 0, "fn": 0} for g in GEAR}
    for p, t in results:
        p = above(p, threshold)
        found = workers(p["boxes"], p["scores"], [NAMES[i] for i in p["labels"]])
        real = workers(t["boxes"], np.ones(len(t["labels"])), [NAMES[i] for i in t["labels"]])
        match = {}
        if found and real:
            iou = overlap(np.stack([w.box for w in found]), np.stack([w.box for w in real]))
            for i, j in sorted(np.ndindex(iou.shape), key=lambda ij: -iou[ij]):
                if iou[i, j] >= 0.5 and i not in match and j not in match.values():
                    match[i] = j
        for g in GEAR:
            alarms = {i for i, w in enumerate(found) if w.gear[g] is False}
            missing = {j for j, w in enumerate(real) if w.gear[g] is False}
            hit = {i for i in alarms if match.get(i) in missing}
            n[g]["tp"] += len(hit)
            n[g]["fp"] += len(alarms) - len(hit)
            n[g]["fn"] += len(missing) - len(hit)
    for c in n.values():
        c["precision"] = c["tp"] / max(c["tp"] + c["fp"], 1)
        c["recall"] = c["tp"] / max(c["tp"] + c["fn"], 1)
    return n


def quality(results, threshold):
    """Flat dict of the numbers the release gate and the drift study use."""
    out = average_precision(results)
    for gear, c in alarm_counts(results, threshold).items():
        out.update({f"{gear}_precision": c["precision"], f"{gear}_recall": c["recall"],
                    f"{gear}_missing": c["tp"] + c["fn"]})
    return out


def latency(detector, reps=30, warmup=3):
    """One image, forward pass only."""
    x = tensor(np.random.default_rng(0).integers(0, 256, (640, 640, 3), np.uint8))
    times = []
    for i in range(reps + warmup):
        start = time.perf_counter()
        detector.raw(x)
        if i >= warmup:
            times.append(1000 * (time.perf_counter() - start))
    return {"latency_p50_ms": float(np.median(times)), "latency_p95_ms": float(np.percentile(times, 95))}


def machine(threads):
    name = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            name = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), name)
    return {"cpu": name, "cores": os.cpu_count(), "threads": threads}
