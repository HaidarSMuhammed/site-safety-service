"""Numbers about one request that need no labels. They are logged, monitored and compared for drift."""
import numpy as np

SIGNALS = ["brightness", "contrast", "sharpness", "detections", "confidence"]


def image_signals(pixels):
    grey = pixels.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255
    laplacian = (grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:] - 4 * grey[1:-1, 1:-1])
    return {"brightness": float(grey.mean()), "contrast": float(grey.std()),
            "sharpness": float(np.log(laplacian.var() + 1e-8))}


def signals(pixels, scores):
    """scores are those of the detections above the release threshold."""
    return {**image_signals(pixels), "detections": int(len(scores)),
            "confidence": float(np.mean(scores)) if len(scores) else None}
