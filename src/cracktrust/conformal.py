"""Split conformal prediction sets for the two-class crack problem.

A set is {crack}, {no crack} or {crack, no crack}; the last one means "send it to an inspector".
Calibration uses the LAC score 1 - p(true class). With `by_class=True` the threshold is computed
separately for each true class (Mondrian conformal), which guarantees coverage for cracks on their own
rather than only on average.
"""
import numpy as np


def _quantile(scores, alpha):
    n = len(scores)
    if n == 0:
        return 1.0
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def calibrate(probs_cal, labels_cal, alpha=0.1, by_class=False):
    scores = 1.0 - probs_cal[np.arange(len(labels_cal)), labels_cal]
    if not by_class:
        return {"all": _quantile(scores, alpha)}
    return {int(c): _quantile(scores[labels_cal == c], alpha) for c in (0, 1)}


def predict_sets(probs, qhat):
    """Boolean (N, 2) membership matrix."""
    if "all" in qhat:
        return (1.0 - probs) <= qhat["all"]
    return np.stack([(1.0 - probs[:, c]) <= qhat[c] for c in (0, 1)], axis=1)


def summarize(sets, labels):
    covered = sets[np.arange(len(labels)), labels]
    size = sets.sum(axis=1)
    crack = labels == 1
    return {
        "coverage": float(covered.mean()),
        "crack_coverage": float(covered[crack].mean()) if crack.any() else float("nan"),
        "avg_size": float(size.mean()),
        "ambiguous_rate": float((size == 2).mean()),
        "empty_rate": float((size == 0).mean()),
    }
