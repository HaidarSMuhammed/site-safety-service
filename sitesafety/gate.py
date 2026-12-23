"""The written rules a candidate must pass to replace the champion (values in gate.json)."""


def check(candidate, champion, rules):
    """candidate and champion are release dicts; returns the list of reasons to reject (empty = passed)."""
    reasons, m = [], candidate["metrics"]
    if candidate["images"] < rules["min_test_images"]:
        reasons.append(f"evaluated on {candidate['images']} images, at least {rules['min_test_images']} required")
    for name, floor in rules["floors"].items():
        if m[name] < floor:
            reasons.append(f"{name} {m[name]:.3f} is below the floor {floor}")
    if m["latency_p95_ms"] > rules["max_latency_p95_ms"]:
        reasons.append(f"p95 latency {m['latency_p95_ms']:.0f} ms exceeds {rules['max_latency_p95_ms']} ms")
    if champion is None:
        return reasons
    if candidate["test_set"] != champion["test_set"]:
        return reasons + ["test set differs from the champion's, the numbers are not comparable"]
    for name, margin in rules["max_drop"].items():
        drop = champion["metrics"][name] - m[name]
        if drop > margin + 1e-9:
            reasons.append(f"{name} dropped by {drop:.3f} ({champion['metrics'][name]:.3f} -> {m[name]:.3f}), "
                           f"allowed {margin}")
    return reasons
