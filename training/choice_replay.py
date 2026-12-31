"""Evaluate an admitted fit. All settings come from validation, never from a test batch."""

import argparse
import json
from pathlib import Path

import numpy as np

from socialite.assets import digest, verify
from training import eight
from training.choice_fusion import N, OUTPUT, apply, conditions, development, inputs, measure
from training.goemotions import ROOT
from training.replay import write


def paired(gold, groups, predictions, draws=10_000, *, reference="combined"):
    names = [name for name in predictions if name != reference]
    correct = (predictions[reference] == gold).astype(float)
    delta = np.column_stack([correct - (predictions[k] == gold) for k in names])
    units, group = np.unique(groups, return_inverse=True)
    # The first column counts examples. The remaining columns count paired gains minus losses.
    blocks = np.zeros((len(units), N, len(names) + 1))
    np.add.at(blocks, (group, gold), np.column_stack([np.ones(len(gold)), delta]))

    def gaps(rows):
        tally = rows[:, :, :1]
        if np.any(tally == 0):
            raise ValueError("A resample omitted an entire feeling")
        balanced = (rows[:, :, 1:] / tally).mean(axis=1)
        ordinary = rows[:, :, 1:].sum(axis=1) / tally.sum(axis=1)
        return np.stack([balanced, ordinary], axis=1)

    point = gaps(blocks.sum(axis=0, keepdims=True))[0]
    rng = np.random.default_rng(1776)
    samples = []
    for start in range(0, draws, 96):
        pick = rng.integers(len(units), size=(min(draws - start, 96), len(units)))
        weights = np.stack([np.bincount(row, minlength=len(units)) for row in pick])
        total = np.dot(weights, blocks.reshape(len(units), -1))
        samples.append(gaps(total.reshape(len(pick), N, -1)))
    tail = 0.025 / len(names)
    bounds = np.quantile(np.concatenate(samples), [0.025, 0.975, tail, 1 - tail], axis=0)
    result = {}
    for i, name in enumerate(names):
        result[name] = dict(gained=int(sum(delta[:, i] > 0)), lost=int(sum(delta[:, i] < 0)))
        for j, metric in enumerate(("balanced", "accuracy")):
            result[name][metric] = dict(delta=float(point[j, i]), interval=bounds[:2, j, i].tolist(),
                                        simultaneous=bounds[2:, j, i].tolist())
    return result


def evaluate(split, expected):
    path = verify(OUTPUT / "selection.json", expected)
    selection = json.loads(path.read_bytes())
    if not selection["qualifies"] or selection != development():
        raise ValueError("The frozen validation fit did not qualify or cannot be reproduced")
    scores, choices, gold, groups, forms, sources = inputs(split)
    raw = json.loads((ROOT / f"eight-{split}.json").read_bytes())
    if forms is not None:
        sources["writing"] = digest(eight.FICTION)
        for path in sorted(Path("benchmarks/affect/answers").glob("*.txt")):
            if path.stem in sources:
                raise ValueError("Duplicate answer file")
            choices[path.stem] = eight.answers(path.read_text(), len(gold))
            sources[path.stem] = digest(path)
    if (raw["sha256"] != sources or raw["labels"] != selection["labels"]
            or raw["readers"].keys() != choices.keys()):
        raise ValueError("The readers or inputs differ from the original test")
    for name, values, _ in conditions(scores):
        if name in choices:
            raise ValueError("A control would replace an original reader")
        choices[name] = apply(values, selection["fits"][name]["full"])
    reports = {}
    for name, answer in choices.items():
        row = measure(gold, answer)
        if forms is not None:
            row["forms"] = {form: int(sum((gold == answer) & (forms == form))) for form in eight.FORMS}
            row["decisions"] = "".join(eight.LETTERS[c] for c in answer)
        if name in raw["readers"] and row != raw["readers"][name]:
            raise ValueError(f"Could not reproduce the original reading for {name}")
        reports[name] = row
    return dict(sha256=dict(sources, selection=expected), rows=len(gold), groups=len(set(groups)),
                labels=selection["labels"], readers=reports, gaps=paired(gold, groups, choices))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("test", "eight"))
    parser.add_argument("--selection-sha256", required=True)
    args = parser.parse_args()
    report = evaluate(args.split, args.selection_sha256)
    write(OUTPUT / f"{args.split}.json", report)
    for name, row in report["readers"].items():
        print(name, row["correct"], row["balanced"], row["accuracy"])
