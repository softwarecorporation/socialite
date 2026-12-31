"""Use the same multi-label decisions and paired comparisons for every emotion reader."""

import numpy as np

from training.goemotions import fingerprint


def decisions(gold, predicted):
    if (gold.shape != predicted.shape or gold.ndim != 2 or not len(gold)
            or gold.dtype != bool or predicted.dtype != bool):
        raise ValueError("Expected one prediction per comment and label")
    correct = (gold & predicted).sum(axis=0)
    wanted = gold.sum(axis=0)
    found = predicted.sum(axis=0)
    f1 = 2 * correct / np.maximum(wanted + found, 1)
    return dict(macro=float(f1.mean()), micro=float(2 * correct.sum() / max(1, (wanted + found).sum())),
                exact=int((gold == predicted).all(axis=1).sum()), rows=len(gold),
                expected=wanted.tolist(), predicted=found.tolist(), matched=correct.tolist(), f1=f1.tolist())


def ranked(gold, scores):
    """Yield precision/recall counts at each distinct cutoff. Never split a tie."""
    if (gold.shape != scores.shape or gold.ndim != 2 or not len(gold) or gold.dtype != bool
            or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1):
        raise ValueError("Invalid multi-label probability matrix")
    for targets, values in zip(gold.T, scores.T, strict=True):
        order = np.argsort(-values, kind="stable")
        values = values[order].astype(np.float64)
        end = np.flatnonzero(np.r_[values[1:] != values[:-1], True])
        yield values[end], targets[order].cumsum()[end], end + 1


def calibrate(gold, scores):
    cutoffs = []
    for values, hits, count in ranked(gold, scores):
        if hits[-1] == 0:
            raise ValueError("No positive validation examples for a label")
        best = int(np.argmax(2 * hits / (hits[-1] + count)))
        # Any cutoff between adjacent scores gives the same decisions. Use the midpoint.
        lower = values[best + 1] if best + 1 < len(values) else 0
        cutoffs.append((values[best] + lower) / 2)
    return np.array(cutoffs)


def average_precision(gold, scores):
    return [float((np.diff(hits, prepend=0) * hits / count).sum() / max(1, hits[-1]))
            for _, hits, count in ranked(gold, scores)]


def development(texts, gold, scores):
    """Calibrate on four folds and predict the fifth, keeping duplicate comments together."""
    fold = np.array([int.from_bytes(fingerprint(text)[:4], "big") % 5 for text in texts])
    choices = np.empty_like(gold)
    for i in range(5):
        held = fold == i
        choices[held] = scores[held] >= calibrate(gold[~held], scores[~held])
    result = decisions(gold, choices)
    return {name: result[name] for name in ("macro", "micro", "exact")} | {
        "mean_ap": float(np.mean(average_precision(gold, scores))),
    }


def comparison(texts, gold, predictions, draws=10000):
    """Resample comments jointly, including identical copies whenever one is drawn."""
    if len(texts) != len(gold) or len(predictions) < 2 or "socialite" not in predictions:
        raise ValueError("Expected matching comments and at least two readers")
    names = list(predictions)
    base = names.index("socialite")
    observed = np.array([decisions(gold, p)["macro"] for p in predictions.values()])
    unique, group = np.unique([fingerprint(text) for text in texts], return_inverse=True)
    # F1 only needs twice the true positives and the sum of actual and predicted positives.
    totals = np.zeros((len(unique), len(names), 2, gold.shape[1]), dtype=np.float32)
    for i, predicted in enumerate(predictions.values()):
        np.add.at(totals[:, i, 0], group, 2 * (gold & predicted))
        np.add.at(totals[:, i, 1], group, gold.astype(np.int8) + predicted)
    rng = np.random.default_rng(1776)
    gaps = []
    for first in range(0, draws, 128):
        samples = rng.integers(0, len(unique), size=(min(128, draws - first), len(unique)))
        weights = np.stack([np.bincount(sample, minlength=len(unique)) for sample in samples]).astype(np.float32)
        counts = np.dot(weights, totals.reshape(len(unique), -1)).reshape(len(samples), len(names), 2, -1)
        hit, size = counts.astype(np.float64).transpose(2, 0, 1, 3)
        f1 = (hit / np.maximum(size, 1)).mean(axis=-1)
        gaps.append(f1[:, base, None] - f1)
    samples = np.concatenate(gaps)
    tail = 0.025 / (len(names) - 1)
    return {name: dict(delta=float(observed[base] - observed[i]),
                       interval=np.quantile(samples[:, i], [0.025, 0.975]).tolist(),
                       simultaneous=np.quantile(samples[:, i], [tail, 1 - tail]).tolist())
            for i, name in enumerate(names) if i != base}
