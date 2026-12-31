"""Compare letter and name decisions from a single prediction on each validation comment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from socialite.assets import CACHE
from socialite.context import REVISIONS
from training import eight
from training.answer_order import validation
from training.choice_fusion import N, OUTPUT, apply, measure, optimize
from training.replay import write

QUESTION = eight.QUESTION.replace("one letter", "one answer")
ANSWERS = (*eight.LETTERS, *eight.CHOICES)
RESULTS = OUTPUT / "answer-names"


def request(texts):
    return sha256(eight.questions(texts, QUESTION).encode()).hexdigest()


def extract(directory):
    texts, *_ = validation()
    values = eight.qwen(texts, directory, QUESTION, ANSWERS)
    RESULTS.mkdir(exist_ok=True, parents=True)
    np.savez(RESULTS / "scores.npz", request=request(texts), revision=REVISIONS["9B"],
             answers=ANSWERS, values=values)


def paired(truth, groups, choices, draws=10_000):
    # Each group contributes all its rows to the F1 numerator and denominator.
    units, group = np.unique(groups, return_inverse=True)
    labels = np.arange(N)
    wanted = (truth[:, None] == labels).astype(int)
    guessed = (np.stack(list(choices.values()), axis=1)[:, :, None] == labels).astype(int)
    counts = np.stack((2 * guessed * wanted[:, None], guessed + wanted[:, None]), axis=1)
    blocks = np.zeros((len(units), *counts.shape[1:]))
    np.add.at(blocks, group, counts)

    def macro(totals):
        return (totals[:, 0] / np.maximum(1, totals[:, 1])).mean(axis=-1)

    estimate = macro(blocks.sum(axis=0, keepdims=True))[0]
    rng = np.random.default_rng(1776)
    samples = []
    for offset in range(0, draws, 96):
        ids = rng.integers(len(units), size=(min(draws - offset, 96), len(units)))
        weights = np.stack([np.bincount(row, minlength=len(units)) for row in ids])
        totals = np.dot(weights, blocks.reshape(len(units), -1))
        samples.append(macro(totals.reshape(len(ids), *blocks.shape[1:])))
    scores = np.concatenate(samples)
    k = list(choices).index("names")
    gaps = {}
    for i, (name, choice) in enumerate(choices.items()):
        if i == k:
            continue
        interval = np.quantile(scores[:, k] - scores[:, i], [0.025, 0.975, 0.0125, 0.9875])
        gaps[name] = dict(delta=float(estimate[k] - estimate[i]), interval=interval[:2].tolist(),
                          simultaneous=interval[2:].tolist(),
                          gained=int(sum((choices["names"] == truth) & (choice != truth))),
                          lost=int(sum((choices["names"] != truth) & (choice == truth))))
    return gaps


def compare(truth, groups, values):
    if (len(groups) != len(truth) or set(values) != {"original", "letters", "names"}
            or any(x.shape != (len(truth), N) or not np.isfinite(x).all() for x in values.values())):
        raise ValueError("Missing or invalid answer scores")
    folds = np.array([int.from_bytes(group[:4], "big") % 5 for group in groups])
    raw, adjusted, fits = {}, {}, {}
    for name, scores in values.items():
        raw[name] = scores.argmax(1)
        adjusted[name] = np.full(len(truth), -1, dtype=int)
        fits[name] = []
        features = scores.astype(np.float64)[:, :, None]
        for fold in range(5):
            keep = folds == fold
            fit = optimize(features[~keep], truth[~keep], True)
            if fit["slopes"][0] <= 0:
                raise ValueError("Nonpositive calibration scale")
            adjusted[name][keep] = apply(features[keep], fit)
            fits[name].append(fit)

    def metrics(choice):
        report = measure(truth, choice)
        matrix = np.array(report["confusion"])
        report["macro"] = float(np.mean(2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))))
        return report

    gaps = paired(truth, groups, raw)
    adjusted = {k: metrics(v) for k, v in adjusted.items()}
    raw = {k: metrics(v) for k, v in raw.items()}
    for name, x in values.items():
        raw[name]["ties"] = int(sum((x == x.max(axis=1, keepdims=True)).sum(axis=1) > 1))
    maximum = values["names"].max(axis=1) - values["letters"].max(axis=1)
    preference = dict(names=int(sum(maximum > 0)), letters=int(sum(maximum < 0)), tied=int(sum(maximum == 0)))
    checks = dict(raw=all(v["simultaneous"][0] > 0 for v in gaps.values()),
                  adjusted=all(adjusted["names"]["macro"] > adjusted[k]["macro"] for k in gaps),
                  recall=adjusted["names"]["balanced"] >= adjusted["original"]["balanced"])
    return dict(rows=len(truth), groups=len(set(groups)), labels=list(eight.CHOICES), maximum=preference,
                raw=raw, gaps=gaps, adjusted=adjusted, fits=fits, checks=checks, qualifies=all(checks.values()))


def report():
    texts, truth, groups, original = validation()
    with np.load(RESULTS / "scores.npz", allow_pickle=False) as data:
        if (str(data["request"]) != request(texts) or str(data["revision"]) != REVISIONS["9B"]
                or data["answers"].tolist() != list(ANSWERS)):
            raise ValueError("Changed inputs, decoder or answer order")
        letters, names = np.split(data["values"], 2, axis=1)
    result = compare(truth, groups, dict(original=original, letters=letters, names=names))
    earlier = json.loads((OUTPUT / "selection.json").read_bytes())
    if result["fits"]["original"] != earlier["fits"]["balanced-qwen"]["folds"]:
        raise ValueError("Original calibrated decisions do not reproduce")
    return dict(revision=REVISIONS["9B"], request=request(texts), instruction=QUESTION, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.action == "extract":
        extract(args.directory)
    else:
        result = report()
        write(RESULTS / "comparison.json", result)
        for setting in ("raw", "adjusted"):
            print(setting, {k: (v["correct"], v["macro"], v["balanced"]) for k, v in result[setting].items()})
        print(result["maximum"], result["gaps"], result["checks"])
