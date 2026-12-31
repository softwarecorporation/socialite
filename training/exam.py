"""Keep identical replies in different batches. Pair them again before drawing an interval."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from socialite import signals
from training.signal_comparison import unmatched
from training.signals import score

FORMAT = """Each numbered line below is a separate input. For each line, give its three-digit number, a tab, then your JSON array on that same line. Do not wrap the answers in a code block. Read every input independently."""


def batches(rows):
    groups = defaultdict(list)
    for key, (text, _, _) in rows.items():
        groups[text].append(key)
    bins = [[] for _ in range(4)]
    for group in sorted(groups.values(), key=lambda keys: (-len(keys), sorted(keys))):
        if len(group) > 2:
            raise ValueError("Expected singletons or pairs")
        rank = sorted(range(4), key=lambda i: (len(bins[i]), hashlib.sha256(f"{i}:{group[0]}".encode()).digest()))
        for key, i in zip(group, rank):
            bins[i].append(key)
    for batch in bins:
        yield sorted(batch, key=lambda k: hashlib.sha256(f"passage:{k}".encode()).digest())


def questions(rows, batch):
    parts = [signals.INSTRUCTIONS, "", FORMAT, ""]
    for i, key in enumerate(batch, 1):
        text, previous, _ = rows[key]
        data = json.dumps(dict(previous=previous, text=text), ensure_ascii=False)
        parts.append(f"{i:03}\t{data}")
    return "\n".join(parts) + "\n"


def responses(rows, batch, raw):
    assigned = {f"{i:03}": key for i, key in enumerate(batch, 1)}
    readings = {}
    for line in raw.splitlines():
        number, answer = line.split(maxsplit=1)
        if number not in assigned:
            raise ValueError(f"Unexpected or duplicate passage {number}")
        key = assigned.pop(number)
        text, previous, _ = rows[key]
        readings[key] = signals.parse(answer, text, previous)
    if assigned:
        raise ValueError(f"Missing answers: {sorted(assigned)}")
    return readings


def gaps(rows, results, draws=10000):
    names = list(results)
    baseline = names.index("socialite")
    original = names.index("original")
    by_writer = defaultdict(lambda: defaultdict(list))
    for i, (key, (text, _, _)) in enumerate(rows.items()):
        by_writer[key.rstrip("0123456789")][text].append(i)
    if len(by_writer) < 2:
        raise ValueError("At least two writers are needed for a sensitivity check")
    correct = np.array([[key not in r["misses"] for r in results.values()] for key in rows], dtype=int)
    if any(sum(v) != r["correct"] for v, r in zip(correct.T, results.values(), strict=True)):
        raise ValueError("Different score and decision set")
    diffs = correct[:, baseline, None] - correct
    samples = np.zeros((draws, len(names)), dtype=int)
    omissions = []
    rng = np.random.default_rng(1776)
    for grouped in by_writer.values():
        writer = [i for group in grouped.values() for i in group]
        omissions.append(np.delete(diffs, writer, axis=0).mean(axis=0))
        for size in [1, 2]:
            strata = [batch for batch in grouped.values() if len(batch) == size]
            if strata:
                units = diffs[strata].sum(axis=1)
                picks = rng.integers(0, len(units), size=(draws, len(units)))
                samples += units[picks].sum(axis=1)
    out = {}
    for i, name in enumerate(names):
        if i == baseline:
            continue
        side = 0.025 if i == original else 0.025 / (len(names) - 2)
        out[name] = dict(delta=float(diffs[:, i].mean()),
                         fixes=int((diffs[:, i] == 1).sum()), losses=int((diffs[:, i] == -1).sum()),
                         interval=np.quantile(samples[:, i] / len(rows), [side, 1 - side]).tolist(),
                         omit_writer=np.quantile(np.array(omissions)[:, i], [0, 1]).tolist())
    return out


def advances(summary, delta):
    old, new = summary["original"], summary["socialite"]
    return (delta["original"]["interval"][0] > 0 and delta["original"]["omit_writer"][0] > 0
            and new["both_correct"] > old["both_correct"]
            and new["empty_correct"] >= old["empty_correct"] - 2
            and new["multiple_correct"] >= old["multiple_correct"] - 2
            and unmatched(new) <= unmatched(old))
