"""Export to ONNX, check parity with PyTorch, quantise, and measure size, CPU latency and quality."""
import argparse
import sys
from pathlib import Path

from PIL import Image

from sitesafety import parity
from sitesafety.compliance import workers
from sitesafety.data import NAMES, download, splits
from sitesafety.decode import above
from sitesafety.detector import Detector, default_threads
from sitesafety.evaluate import latency, machine, predict, quality
from sitesafety.export_onnx import export
from sitesafety.imaging import square, tensor
from sitesafety.release import THRESHOLD, write_json


def verdicts(found, threshold):
    d = above(found, threshold)
    return sorted((w.state, str(w.gear)) for w in workers(d["boxes"], d["scores"], [NAMES[i] for i in d["labels"]]))


def check_parity(reference, candidate, paths, a):
    a_results, _ = predict(reference, paths, a.threshold)
    b_results, _ = predict(candidate, paths, a.threshold)
    rows = [parity.compare(x, y, a.threshold, a.box_tol, a.score_tol)
            for (x, _), (y, _) in zip(a_results, b_results)]
    failed = {p.name: r["problems"] for p, r in zip(paths, rows) if r["problems"]}
    changed = sum(verdicts(x, a.threshold) != verdicts(y, a.threshold)
                  for (x, _), (y, _) in zip(a_results, b_results))
    return {"images": len(paths), "threshold": a.threshold, "box_tolerance_px": a.box_tol,
            "score_tolerance": a.score_tol, "max_box_diff_px": max(r["max_box_diff_px"] for r in rows),
            "max_score_diff": max(r["max_score_diff"] for r in rows), "images_with_other_verdicts": changed,
            "failed_images": failed, "passed": not failed}


class Calibration:
    """Development images, never test images, to choose the int8 ranges."""

    def __init__(self, paths):
        self.paths = iter(paths)

    def get_next(self):
        path = next(self.paths, None)
        if path is None:
            return None
        with Image.open(path) as image:
            return {"pixel_values": tensor(square(image)[0])}


def quantise(source, folder, calibration):
    """Both kinds; a failure is recorded with its message, not hidden."""
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_dynamic, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    def dynamic(target):
        # MatMul only: dynamically quantised convolutions with int8 weights have no CPU kernel
        quantize_dynamic(source, target, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])

    def static(target):
        prepared = folder / "prepared.onnx"
        quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
        quantize_static(prepared, target, Calibration(calibration), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True,
                        op_types_to_quantize=["Conv", "MatMul"])
        prepared.unlink()

    made, errors = {}, {}
    for name, run in (("int8_dynamic", dynamic), ("int8_static", static)):
        target = folder / name / "model.onnx"
        target.parent.mkdir(exist_ok=True)
        try:
            run(target)
            Detector(target)
            made[name] = target
        except Exception as e:
            errors[name] = f"{type(e).__name__}: {str(e)[:500]}"
            target.unlink(missing_ok=True)
            print(name, "failed:", errors[name], flush=True)
    return made, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0, help="test images, for a quick check")
    ap.add_argument("--calibration", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--box-tol", type=float, default=1.0)
    ap.add_argument("--score-tol", type=float, default=0.01)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--dynamo", action="store_true", help="use the torch.export based exporter (needs onnxscript)")
    a = ap.parse_args()
    out = Path(a.out)
    folder = out / "export"
    (folder / "fp32").mkdir(parents=True, exist_ok=True)
    parts = splits(download())
    test = parts["test"][:a.limit or None]

    fp32 = export(a.weights, folder / "fp32" / "model.onnx", a.opset, a.dynamo)
    reference = Detector(a.weights)
    report = check_parity(reference, Detector(fp32), test, a)
    write_json(out / "parity.json", report)
    print({k: v for k, v in report.items() if k != "failed_images"}, flush=True)
    if not report["passed"]:
        sys.exit(f"PARITY FAILED on {len(report['failed_images'])} of {len(test)} images, see {out / 'parity.json'}")

    calibration = parts["dev"][:min(a.calibration, a.limit or a.calibration)]
    made, errors = quantise(fp32, folder, calibration)
    variants = {"pytorch": Path(a.weights) / "model.safetensors", "onnx_fp32": fp32, **made}
    table = {}
    for name, path in variants.items():
        detector = reference if name == "pytorch" else Detector(path)
        table[name] = {"file_mb": path.stat().st_size / 1e6, **latency(detector),
                       **quality(predict(detector, test, a.threshold)[0], a.threshold)}
        print(name, table[name], flush=True)
    write_json(out / "export.json", {
        "images": len(test), "threshold": a.threshold, "machine": machine(default_threads()),
        "note": "file_mb of pytorch is the saved weights file, which training stored in float16",
        "variants": table, "failed_quantisations": errors})


if __name__ == "__main__":
    main()
