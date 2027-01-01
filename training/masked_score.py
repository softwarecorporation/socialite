"""Score emotion sets and forced choices against one category per masked description."""

import numpy as np

LABELS = ("anger", "disgust", "fear", "joy", "sadness", "surprise", "shame_guilt", "trust", "none",
          "boredom", "pride", "relief")
SHARED = (*LABELS[:6], "none")


def decisions(logits, thresholds=None):
    z = np.asarray(logits)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError("Missing or invalid emotion scores")
    top = np.eye(z.shape[1], dtype=bool)[z.argmax(axis=1)]
    if thresholds is None:
        return top
    limits = np.asarray(thresholds)
    if limits.shape != (z.shape[1],) or not ((limits > 0) & (limits < 1)).all():
        raise ValueError("Missing or invalid per-label thresholds")
    passed = 1 / (1 + np.exp(-z.astype(np.float64))) >= limits
    return np.where(passed.any(1, keepdims=True), passed, top)


def measure(target, called, labels=LABELS):
    n = len(labels)
    if (target.ndim != 1 or target.dtype.kind not in "iu" or not np.array_equal(np.unique(target), np.arange(n))
            or called.shape != (len(target), n) or called.dtype != bool):
        raise ValueError("Expected one reference per account, every class and a complete binary decision matrix")
    counts = np.bincount(target)
    none = labels.index("none")
    size = called.sum(1)
    matrix = np.zeros((n, n + 1), dtype=int)
    np.add.at(matrix[:, :n], target, called)
    np.add.at(matrix[:, n], target, size == 0)
    tp = matrix.diagonal()
    exact = called[np.arange(len(target)), target] & (size == 1)
    feelings = np.delete(called, none, axis=1).any(1)
    return dict(correct=int(exact.sum()), accuracy=float(exact.mean()), macro=float((2 * tp / (counts + called.sum(0))).mean()),
                recall=(tp / counts).tolist(), balanced=float((tp / counts).mean()), confusion=matrix.tolist(),
                missed=int(len(target) - tp.sum()), extra=int(called.sum() - tp.sum()), multiple=int((size > 1).sum()),
                rejected=int((size == 0).sum()), false_feelings=int(feelings[target == none].sum()),
                no_feeling=int((~feelings & (size > 0) & (target != none)).sum()))


def compare(target, readers, selected, labels=LABELS):
    results = {name: measure(target, pred, labels) for name, pred in readers.items()}
    names = list(results)
    reference = names.index(selected)
    counts = np.bincount(target)
    predictions = np.stack(list(readers.values()), axis=1)
    rng = np.random.default_rng(1776)
    draws = np.zeros((10000, len(readers)))
    for start in range(0, len(draws), 100):
        samples = [rng.choice(np.flatnonzero(target == k), (100, count)) for k, count in enumerate(counts)]
        totals = np.zeros((100, len(readers), len(labels)), dtype=int)
        hits = np.zeros_like(totals)
        for k, idx in enumerate(samples):
            block = predictions[idx].sum(1)
            hits[:, :, k] = block[:, :, k]
            totals += block
        draws[start:start + 100] = (2 * hits / (counts + totals)).mean(2)
    estimates = np.array([r["macro"] for r in results.values()])
    residuals = draws - estimates
    radius = np.quantile(np.abs(residuals[:, reference, None] - residuals).max(1), .95)
    gaps = {}
    for i, name in enumerate(names):
        results[name]["interval"] = np.quantile(draws[:, i], [.025, .975]).tolist()
        if i != reference:
            delta = estimates[reference] - estimates[i]
            gaps[name] = dict(delta=float(delta), simultaneous=[float(delta - radius), float(delta + radius)])
    return dict(rows=len(target), counts=counts.tolist(), labels=list(labels), selected=selected, results=results, gaps=gaps)
