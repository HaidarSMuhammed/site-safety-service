"""One interface over the two backends: an ONNX file (ONNX Runtime) or a weights folder (PyTorch)."""
import os
from pathlib import Path

from .decode import decode
from .imaging import tensor


def default_threads():
    return int(os.environ.get("THREADS", "0")) or min(os.cpu_count() or 1, 4)


class Detector:
    def __init__(self, path, threads=None):
        self.path, threads = Path(path), threads or default_threads()
        self.backend = "onnxruntime" if self.path.suffix == ".onnx" else "pytorch"
        if self.backend == "onnxruntime":
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            self.session = ort.InferenceSession(str(self.path), options, providers=["CPUExecutionProvider"])
        else:
            import torch

            from .model import load
            torch.set_num_threads(threads)
            self.model = load(self.path)

    def raw(self, x):
        """x (1, 3, 640, 640) float32 -> (logits, boxes) of the single image."""
        if self.backend == "onnxruntime":
            logits, boxes = self.session.run(["logits", "pred_boxes"], {"pixel_values": x})
            return logits[0], boxes[0]
        import torch
        with torch.inference_mode():
            r = self.model(pixel_values=torch.from_numpy(x))
        return r.logits[0].numpy(), r.pred_boxes[0].numpy()

    def __call__(self, pixels, size, threshold=0.0):
        return decode(*self.raw(tensor(pixels)), size, threshold)
