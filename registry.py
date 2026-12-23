"""Release pipeline: evaluate -> register -> gate -> champion -> deploy; rollback."""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from sitesafety.data import download, fingerprint, splits
from sitesafety.detector import Detector, default_threads
from sitesafety.evaluate import latency, machine, predict, quality
from sitesafety.registry import Registry
from sitesafety.release import THRESHOLD, read_json, sha256, write_json


def evaluate(model, folder, threshold, limit):
    """Score a candidate on the fixed test set and assemble its release folder."""
    model, folder = Path(model), Path(folder)
    if model.is_file():
        shutil.copy(model, folder / "model.onnx")
        weights = folder / "model.onnx"
    else:
        for name in ("config.json", "model.safetensors"):
            shutil.copy(model / name, folder / name)
        weights = folder / "model.safetensors"
    detector = Detector(weights if model.is_file() else folder)
    parts = splits(download())
    test = parts["test"][:limit or None]
    results, reference = predict(detector, test, threshold)
    metrics = {**latency(detector), **quality(results, threshold)}
    write_json(folder / "drift_reference.json", reference)
    release = {"sha256": sha256(weights), "threshold": threshold, "metrics": metrics, "images": len(test),
               "test_set": fingerprint(test)}
    write_json(folder / "release.json", release)
    params = {"backend": detector.backend, "threshold": threshold, "test_images": len(test),
              "test_set": release["test_set"], "source": str(model), **machine(default_threads())}
    return params, metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results")
    ap.add_argument("--home", default=".", help="where mlflow.db and mlruns/ live")
    ap.add_argument("--rules", default="gate.json")
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("evaluate", help="evaluate a model and register it as a new version")
    e.add_argument("--model", required=True, help="an .onnx file or a weights folder")
    e.add_argument("--threshold", type=float, default=THRESHOLD)
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--promote", action="store_true", help="send it through the gate right away")
    sub.add_parser("promote").add_argument("version")
    sub.add_parser("rollback")
    sub.add_parser("status")
    sub.add_parser("deploy").add_argument("--target", default="deploy/champion")
    a = ap.parse_args()
    registry = Registry(a.home, Path(a.out) / "registry.json")

    if a.command == "evaluate":
        with tempfile.TemporaryDirectory() as folder:
            params, metrics = evaluate(a.model, folder, a.threshold, a.limit)
            version = registry.register(folder, params)
        print("registered version", version, json.dumps(metrics, indent=1))
    elif a.command == "promote":
        version = a.version
    elif a.command == "rollback":
        print("champion is now version", registry.rollback())
    elif a.command == "deploy":
        print("deployed version", registry.deploy(a.target))
    else:
        print(json.dumps(registry.status(), indent=1))

    if a.command == "promote" or (a.command == "evaluate" and a.promote):
        passed, reasons = registry.promote(version, read_json(a.rules))
        print(f"version {version}:", "PROMOTED to champion" if passed else "REJECTED: " + "; ".join(reasons))
        # a rejection is a normal outcome of `evaluate --promote`; `promote` alone reports it as exit code 2
        if not passed and a.command == "promote":
            sys.exit(2)


if __name__ == "__main__":
    main()
