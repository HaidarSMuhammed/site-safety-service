"""Raw model outputs -> detections, in NumPy so that serving needs no PyTorch."""
import numpy as np


def decode(logits, boxes, size, threshold=0.0, top=300):
    """logits (queries, classes), boxes (queries, cx cy w h in 0..1), size (height, width).
    The head is one sigmoid per class, so there is no NMS."""
    scores = 1 / (1 + np.exp(-np.clip(logits.astype(np.float64), -60, 60))).ravel()
    order = np.argsort(-scores, kind="stable")[:top]
    order = order[scores[order] > threshold]
    query, label = np.divmod(order, logits.shape[-1])
    b = boxes[query].astype(np.float64)
    corners = np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
    height, width = size
    return {"scores": scores[order].astype(np.float32), "labels": label,
            "boxes": (corners * [width, height, width, height]).astype(np.float32)}


def above(detections, threshold):
    keep = detections["scores"] > threshold
    return {k: v[keep] for k, v in detections.items()}
