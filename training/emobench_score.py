"""Score English emotion and cause pairs without counting orders as independent stories."""

from collections import Counter
import re

import numpy as np


def letter(reply, size):
    text = reply.strip().lower()
    if not re.fullmatch(r"(?:[a-z]|\([a-z]\)|\[[a-z]\])\.?", text):
        return -1
    index = ord(text.strip(".()[]")) - ord("a")
    return index if index < size else -1


def vote(values):
    # The published evaluator drops -1 but can still select a letter beyond the list.
    common = Counter(i for i in values if i != -1).most_common(1)
    return common[0][0] if common else -1


def probability(logits):
    x = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Invalid letter score")
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def pair(table):
    return divmod(int(np.argmax(table)), table.shape[1])


def predictions(orders, records):
    """Map decisions back to the first order after breaking ties in displayed order."""
    free, greedy, joint, tables = [], [], [], []
    for choices, record in zip(orders, records, strict=True):
        mapping = [np.array([original.index(s) for s in current])
                   for original, current in zip(orders[0], choices, strict=True)]
        left, right = map(len, choices)
        if (len(record["emotion"]) != left or np.shape(record["cause"]) != (left, right)
                or any(set(m) != set(range(len(m))) for m in mapping)):
            raise ValueError("Incorrect option alignment or incomplete scores")
        e, c = record["free"]
        if not (-1 <= e < left and -1 <= c < right and (e >= 0 or c == -1)):
            raise ValueError("Invalid local answer pair")
        free.append(tuple(-1 if k < 0 else int(m[k]) for k, m in zip((e, c), mapping)))
        emotion = probability(record["emotion"])
        cause = probability(record["cause"])
        table = emotion[:, None] * cause
        a = int(emotion.argmax())
        b = int(cause[a].argmax())
        greedy.append((int(mapping[0][a]), int(mapping[1][b])))
        a, b = pair(table)
        joint.append((int(mapping[0][a]), int(mapping[1][b])))
        aligned = np.empty_like(table)
        aligned[np.ix_(*mapping)] = table
        tables.append(aligned)
    if len(tables) != 4:
        raise ValueError("Expected all four orders")
    pooled = np.mean(tables, axis=0)
    a = int(pooled.sum(axis=1).argmax())
    plurality = Counter(joint)
    most = min(key for key, count in plurality.items() if count == max(plurality.values()))
    return dict(free=free, greedy=greedy, joint=joint, pooled_greedy=[(a, int(pooled[a].argmax()))],
                pair_vote=[most], pooled_joint=[pair(pooled)])


def summary(values, gold):
    guesses = np.asarray(values, dtype=np.int32)
    if guesses.shape not in ((len(gold), 4, 2), (len(gold), 1, 2)):
        raise ValueError("Expected one pair per order, or one per target after pooling")
    exact = guesses == np.asarray(gold)[:, None, :]
    right = exact.all(2)
    result = dict(correct=int(right.sum()), attempts=right.size, accuracy=float(right.mean()),
                  emotion=int(exact[:, :, 0].sum()), cause=int(exact[:, :, 1].sum()),
                  invalid_emotion=int((guesses[:, :, 0] < 0).sum()), invalid_cause=int((guesses[:, :, 1] < 0).sum()))
    if right.shape[1] == 4:
        result.update(by_order=right.sum(0).tolist(), all_orders=int(right.all(1).sum()),
                      changes=int((guesses != guesses[:, :1]).any(axis=(1, 2)).sum()))
    return result, right.mean(1)


def gaps(scenarios, target, others):
    _, units = np.unique(scenarios, return_inverse=True)
    counts = np.bincount(units)
    delta = np.column_stack([target - other for other in others.values()])
    grouped = np.zeros((len(counts), len(others)))
    np.add.at(grouped, units, delta)
    rng = np.random.default_rng(1776)
    draws = []
    for _ in range(200):
        idx = rng.integers(len(counts), size=(250, len(counts)))
        draws.append(grouped[idx].sum(1) / counts[idx].sum(1)[:, None])
    tail = .025 / len(others)
    bounds = np.quantile(np.vstack(draws), [.025, .975, tail, 1 - tail], axis=0)
    return {name: dict(gap=float(delta[:, j].mean()), better=int((delta[:, j] > 0).sum()),
                       worse=int((delta[:, j] < 0).sum()), interval=bounds[:2, j].tolist(),
                       simultaneous=bounds[2:, j].tolist()) for j, name in enumerate(others)}
