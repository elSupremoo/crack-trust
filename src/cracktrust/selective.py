"""Calibration and selective prediction: when should an inspection model hand a photo to a person?

All functions take NumPy arrays. `logits` is (N, 2); `labels` is (N,) with 1 = crack.
"""
import numpy as np
import torch


def softmax(logits, temperature=1.0):
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits, labels, max_iter=200):
    """Temperature scaling (Guo et al., 2017) fitted on held-out logits by minimizing NLL."""
    x = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(x / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def ece(probs, labels, n_bins=15):
    """Expected calibration error of the top-class confidence."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == labels[m]).mean() - conf[m].mean())
    return float(total)


def confidence(logits, kind="msp", temperature=1.0):
    """Higher means more confident. kind: msp (max softmax prob), margin, or energy."""
    if kind == "msp":
        return softmax(logits, temperature).max(axis=1)
    if kind == "margin":
        p = np.sort(softmax(logits, temperature), axis=1)
        return p[:, -1] - p[:, -2]
    if kind == "energy":
        z = logits / temperature
        m = z.max(axis=1)
        return temperature * (m + np.log(np.exp(z - m[:, None]).sum(axis=1)))
    raise ValueError(kind)


def risk_coverage(conf, correct):
    """Error rate among the most-confident fraction of images, for every coverage level."""
    order = np.argsort(-conf, kind="stable")
    errors = 1.0 - correct[order].astype(float)
    n = len(conf)
    coverage = np.arange(1, n + 1) / n
    risk = np.cumsum(errors) / np.arange(1, n + 1)
    return coverage, risk


def aurc(conf, correct):
    """Area under the risk-coverage curve (lower is better)."""
    _, risk = risk_coverage(conf, correct)
    return float(risk.mean())


def review_rate_for_miss_rate(probs, labels, conf, target_miss=0.01):
    """Smallest share of photos sent to a human so that cracks missed by the model stay at or below
    `target_miss` of all cracks.

    The model decides the most-confident photos and a person reviews the rest; a crack counts as
    missed only if the model decided it and called it "no crack". Returns (review_rate, miss_rate).
    """
    order = np.argsort(-conf, kind="stable")
    pred = probs.argmax(axis=1)[order]
    y = labels[order]
    n_cracks = max(int(y.sum()), 1)
    missed_if_kept = np.cumsum((y == 1) & (pred == 0)) / n_cracks
    ok = np.nonzero(missed_if_kept <= target_miss)[0]
    keep = int(ok.max()) + 1 if len(ok) else 0
    miss = float(missed_if_kept[keep - 1]) if keep else 0.0
    return 1.0 - keep / len(y), miss


def binary_metrics(probs, labels):
    pred = probs.argmax(axis=1)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    return {
        "accuracy": (tp + tn) / max(len(labels), 1),
        "crack_recall": recall,
        "crack_precision": precision,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "specificity": tn / max(tn + fp, 1),
        "auroc": auroc(probs[:, 1], labels),
    }


def auroc(scores, labels):
    """Area under the ROC curve via the rank-sum statistic (ties get average ranks)."""
    pos, neg = labels == 1, labels == 0
    if not pos.any() or not neg.any():
        return float("nan")
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = pos.sum(), neg.sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
