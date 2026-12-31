"""Count complete sets on comments with two or more non-neutral reference labels."""

import json

import numpy as np

from socialite.affect import LABELS
from socialite.assets import digest, verify
from training.compare_emotions import FROZEN, SCORES, freeze
from training.goemotions import ROOT, examples
from training.replay import write
from training.specialists import load


def count(gold, predicted):
    if (gold.shape != predicted.shape or gold.ndim != 2 or gold.shape[1] != len(LABELS)
            or gold.dtype != bool or predicted.dtype != bool or LABELS[-1] != "neutral"):
        raise ValueError("Expected one decision per GoEmotions label with neutral last")
    mixed = gold[:, :-1].sum(1) >= 2
    exact = (gold == predicted).all(1)
    complete = ~(gold & ~predicted).any(1)
    some = (gold[:, :-1] & predicted[:, :-1]).any(1)
    return dict(exact=int(sum(mixed & exact)), extra=int(sum(mixed & complete & ~exact)),
                partial=int(sum(mixed & some & ~complete)), missed=int(sum(mixed & ~some)),
                overcalled=int(sum(~mixed & (predicted[:, :-1].sum(1) >= 2))))


def evaluate():
    records = json.loads(FROZEN.read_text())
    primary = ROOT / "test.json"
    test = json.loads(primary.read_text())
    if records != freeze() or records.keys() != test["readers"].keys() or test["labels"] != list(LABELS):
        raise ValueError("Use the original calibration and GoEmotions comparison")
    texts, _, gold = examples("test")
    reports = {}
    for name, record in records.items():
        path = verify(SCORES / name / "test.npz", test["readers"][name]["sha256"])
        values = load(path, texts, record["revision"])
        reports[name] = count(gold, values >= np.array(record["thresholds"]))
    return dict(test_sha256=digest(primary), rows=len(texts), mixed=int(sum(gold[:, :-1].sum(1) >= 2)),
                readers=reports)


if __name__ == "__main__":
    result = evaluate()
    write(ROOT / "mixed.json", result)
    print(result)
