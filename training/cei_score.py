"""Compare one emotion choice per speaker with CEI's final label and all three votes."""

from collections import Counter
from math import comb

import numpy as np

LABELS = ("joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation")
N = len(LABELS)


def targets(rows):
    gold = np.array([LABELS.index(r["gold_standard"]) for r in rows])
    votes = np.array([[LABELS.index(r[f"ann{i}_emotion"]) for i in (1, 2, 3)] for r in rows])
    counts = (votes[:, :, None] == np.arange(N)).sum(axis=1)
    return gold, counts


def measure(gold, counts, subtypes, pred):
    if not (gold.shape == pred.shape == (len(subtypes),) and pred.dtype.kind == "i"
            and np.all((pred >= -1) & (pred < N))):
        raise ValueError("Supply one prediction or a missing answer (-1) for each speaker")
    matrix = np.zeros((N, N + 1), dtype=int)
    np.add.at(matrix, (gold, pred), 1)  # The final column records missing answers.
    total = matrix.sum(1) + matrix[:, :N].sum(0)
    f1 = 2 * matrix.diagonal() / np.maximum(1, total)
    hits = gold == pred
    votes = (counts * (pred[:, None] == np.arange(N))).sum()

    def breakdown(groups):
        return {str(g): dict(rows=int((groups == g).sum()), correct=int(hits[groups == g].sum()))
                for g in np.unique(groups)}

    return dict(correct=int(hits.sum()), missing=int((pred == -1).sum()), accuracy=float(hits.mean()),
                macro=float(f1.mean()), votes=int(votes), agreement=float(votes / (3 * len(gold))),
                subtype=breakdown(subtypes), distinct=breakdown((counts > 0).sum(1)), confusion=matrix.tolist())


def draws(subtypes):
    rng = np.random.default_rng(1776)
    groups = [np.flatnonzero(subtypes == name) for name in sorted(set(subtypes))]
    # Count multiplicities instead of materializing 50,000 copies of each reader's scores.
    counts = np.empty((50_000, len(subtypes)), dtype=np.int32)
    for group in groups:
        for start in range(0, len(counts), 1000):
            sample = rng.integers(len(group), size=(1000, len(group)))
            sample += len(group) * np.arange(len(sample))[:, None]
            counts[start:start + len(sample), group] = np.bincount(sample.ravel(), minlength=sample.size).reshape(sample.shape)
    return counts


def differences(values, candidate, samples):
    others = [name for name in values if name != candidate]
    delta = np.stack([values[candidate] - values[name] for name in others], axis=1)
    resampled = np.einsum("ij,jk->ik", samples, delta) / samples.shape[1]
    tail = .025 / len(others)
    low, high, adjusted_lo, adjusted_hi = np.quantile(resampled, [.025, .975, tail, 1 - tail], axis=0)
    result = {}
    for j, name in enumerate(others):
        result[name] = dict(gap=float(delta[:, j].mean()), interval=[float(low[j]), float(high[j])],
                            simultaneous=[float(adjusted_lo[j]), float(adjusted_hi[j])])
        if delta.dtype.kind == "i":
            wins, losses = int((delta[:, j] > 0).sum()), int((delta[:, j] < 0).sum())
            n = wins + losses
            p = min(1., 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
            result[name].update(wins=wins, losses=losses, exact_p=p)
    return result


def compare(rows, candidate, choices, distributions=None):
    gold, counts = targets(rows)
    subtypes = np.array([r["subtype"] for r in rows])
    samples = draws(subtypes)
    results = {name: measure(gold, counts, subtypes, pred) for name, pred in choices.items()}
    alternate = np.array([LABELS.index(r["split_label"]) for r in rows])
    for name, pred in choices.items():
        results[name]["split_label_correct"] = int((pred == alternate).sum())
    correct = {name: (pred == gold).astype(int) for name, pred in choices.items()}
    gaps = differences(correct, candidate, samples)
    out = dict(rows=len(rows), candidate=candidate, labels=LABELS, results=results, accuracy_gaps=gaps,
               distinct_votes=dict(sorted(Counter(map(str, (counts > 0).sum(1))).items())))
    if distributions:
        losses = {}
        for name, probabilities in distributions.items():
            if (probabilities.shape != counts.shape or not np.isfinite(probabilities).all()
                    or np.any(probabilities < 0) or not np.allclose(probabilities.sum(1), 1, rtol=0, atol=1e-12)
                    or not np.array_equal(probabilities.argmax(1), choices[name])):
                raise ValueError(f"Invalid distribution for {name}")
            losses[name] = ((probabilities - counts / 3) ** 2).sum(1)
            results[name]["vote_error"] = float(losses[name].mean())
        out["error_reductions"] = differences({k: -v for k, v in losses.items()}, candidate, samples)
    return out
