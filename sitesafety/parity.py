"""Do two backends report the same detections?"""
import numpy as np

from .data import NAMES
from .decode import above


def compare(a, b, threshold, box_tol=1.0, score_tol=0.01):
    """Differences between two detection dicts of one image. A detection may be missing on one side only if
    its score is within score_tol of the threshold, where rounding decides which side it falls on."""
    a, b = above(a, threshold), above(b, threshold)
    free = list(range(len(b["scores"])))
    problems, box_diff, score_diff = [], 0.0, 0.0
    for i in range(len(a["scores"])):
        same = [j for j in free if b["labels"][j] == a["labels"][i]]
        dist = [float(np.abs(a["boxes"][i] - b["boxes"][j]).max()) for j in same]
        if same and min(dist) <= box_tol:
            j = same[int(np.argmin(dist))]
            free.remove(j)
            gap = float(abs(a["scores"][i] - b["scores"][j]))
            box_diff, score_diff = max(box_diff, min(dist)), max(score_diff, gap)
            if gap > score_tol:
                problems.append(f"{NAMES[a['labels'][i]]}: score differs by {gap:.4f}")
        elif a["scores"][i] - threshold > score_tol:
            problems.append(f"{NAMES[a['labels'][i]]} ({a['scores'][i]:.3f}) only in the reference")
    problems += [f"{NAMES[b['labels'][j]]} ({b['scores'][j]:.3f}) only in the candidate"
                 for j in free if b["scores"][j] - threshold > score_tol]
    return {"problems": problems, "max_box_diff_px": box_diff, "max_score_diff": score_diff}
