"""Drift monitor: `evaluate` measures the monitor on simulated changes, `check` reads the service log."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sitesafety import degrade, drift
from sitesafety.data import download, splits
from sitesafety.detector import Detector
from sitesafety.evaluate import predict, quality
from sitesafety.release import open_release, write_json
from sitesafety.signals import SIGNALS

SHARES = (0.1, 0.2, 0.3, 0.5)
LOSS = ("map50", "helmet_recall", "helmet_precision", "vest_recall", "vest_precision")


def alarm_rates(clean, rows, window, trials, seed=0, reference=None, share=1.0):
    """Share of random windows that raise the alarm, in total and per signal.

    clean and rows describe the same images before and after a change. Each trial draws a window from rows and
    compares it with the clean version of all other images, so no image is on both sides. With share < 1 only
    that part of the window is changed, as when one camera of several is fogged. A fixed `reference` replaces
    those other images."""
    rng = np.random.default_rng(seed)
    changed = round(share * window)
    hits, per_signal = 0, dict.fromkeys(SIGNALS, 0)
    for _ in range(trials):
        order = rng.permutation(len(rows))
        rest = reference or [clean[i] for i in order[window:]]
        found = drift.compare(rest, [(rows if k < changed else clean)[i] for k, i in enumerate(order[:window])])
        hits += found["alarm"]
        for name, value in found["signals"].items():
            per_signal[name] += value["drift"]
    return {"alarm_rate": hits / trials, "per_signal": {k: v / trials for k, v in per_signal.items()}}


def first_strength(conditions, kind, test):
    return next((c["strength"] for c in conditions if c["change"] == kind and test(c)), None)


def evaluate(a):
    model, info, _ = open_release(a.model_dir)
    detector, threshold = Detector(model), info["threshold"]
    parts = splits(download())
    dev, test = (parts[k][:a.limit or None] for k in ("dev", "test"))
    window = min(a.window, len(test) // 3)
    dev_rows = predict(detector, dev, threshold)[1]
    results, normal = predict(detector, test, threshold)
    clean = quality(results, threshold)
    report = {"reference_images": len(test) - window, "test_images": len(test), "window": window, "trials": a.trials,
              "alpha": drift.ALPHA, "min_effect": drift.MIN_EFFECT, "model": info["sha256"],
              "labels_needed": {"monitor_signals": False, "quality_numbers": True},
              "undisturbed": {**alarm_rates(normal, normal, window, a.trials), "quality": clean},
              "undisturbed_against_dev_images": {
                  "reference_images": len(dev), **alarm_rates(normal, normal, window, a.trials, reference=dev_rows)},
              "conditions": []}
    print("false alarm rate", report["undisturbed"]["alarm_rate"],
          "with development images as reference", report["undisturbed_against_dev_images"]["alarm_rate"], flush=True)
    for kind in degrade.KINDS:
        for strength in (1, 2, 3):
            results, rows = predict(detector, test, threshold, (kind, strength))
            q = quality(results, threshold)
            drop = {k: clean[k] - q[k] for k in LOSS}
            report["conditions"].append({
                "change": kind, "strength": strength, **alarm_rates(normal, rows, window, a.trials),
                "alarm_rate_by_share": {str(s): alarm_rates(normal, rows, window, a.trials, share=s)["alarm_rate"]
                                        for s in SHARES},
                "quality": q, "quality_drop": drop, "quality_lost": bool(max(drop.values()) > a.loss)})
            c = report["conditions"][-1]
            print(f"{kind} {strength}: alarm {c['alarm_rate']:.2f} by share {c['alarm_rate_by_share']} "
                  f"mAP50 {q['map50']:.3f} "
                  f"helmet recall {q['helmet_recall']:.3f}", flush=True)
    report["quality_loss_margin"] = a.loss
    report["first_strength"] = {kind: {
        "alarm_in_80_percent_of_windows": first_strength(report["conditions"], kind, lambda c: c["alarm_rate"] >= 0.8),
        "quality_lost": first_strength(report["conditions"], kind, lambda c: c["quality_lost"])}
        for kind in degrade.KINDS}
    write_json(Path(a.out) / "drift.json", report)


def check(a):
    """Compare the last window of logged requests with the release's reference; exit code 3 on drift."""
    _, _, reference = open_release(a.model_dir)
    if reference is None:
        sys.exit("the model folder has no drift_reference.json (deploy it from the registry)")
    rows = []
    with open(a.log) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("event") == "check" and row.get("status") == 200:
                rows.append(row)
    rows = rows[-(a.limit or a.window):]
    if len(rows) < 5:
        sys.exit(f"only {len(rows)} successful requests in {a.log}")
    found = drift.compare(reference, rows)
    write_json(Path(a.out) / "drift_check.json", {"requests": len(rows), **found})
    print(json.dumps(found, indent=1))
    sys.exit(3 if found["alarm"] else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["evaluate", "check"])
    ap.add_argument("--model-dir", default="deploy/champion")
    ap.add_argument("--out", default="results")
    ap.add_argument("--log", default="service.log")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--loss", type=float, default=0.02, help="a drop of any quality number above this is a loss")
    ap.add_argument("--limit", type=int, default=0, help="images per split (check: requests)")
    a = ap.parse_args()
    {"evaluate": evaluate, "check": check}[a.command](a)


if __name__ == "__main__":
    main()
