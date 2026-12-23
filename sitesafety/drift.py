"""Compare a window of requests with reference images, one signal at a time."""
import numpy as np
from scipy.stats import ks_2samp, mannwhitneyu

from .signals import SIGNALS

ALPHA, MIN_EFFECT = 0.01, 0.3


def holm(p):
    """Holm-Bonferroni adjusted p-values: controls the chance of any false alarm across the signals."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1)
    return out


def compare(reference, window, alpha=ALPHA, min_effect=MIN_EFFECT, min_values=5):
    """reference and window are lists of signal dicts. A signal drifts if the Kolmogorov-Smirnov test is
    significant after correction AND Cliff's delta (-1..1, share above minus share below) is large enough."""
    found = {}
    for name in SIGNALS:
        r, w = ([row[name] for row in rows if row.get(name) is not None] for rows in (reference, window))
        if len(r) < min_values or len(w) < min_values:
            continue
        delta = 2 * mannwhitneyu(w, r).statistic / (len(w) * len(r)) - 1
        found[name] = {"p": float(ks_2samp(w, r).pvalue), "effect": float(delta)}
    for name, p in zip(found, holm([v["p"] for v in found.values()])):
        found[name].update(p_adjusted=float(p), drift=bool(p < alpha and abs(found[name]["effect"]) >= min_effect))
    return {"alarm": any(v["drift"] for v in found.values()), "signals": found}
