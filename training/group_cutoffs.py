"""Fit five broad decisions on GoEmotions and replay the frozen BRIGHTER comparison."""

import json
from pathlib import Path

import numpy as np

from socialite.affect import BROAD_CUTOFFS, WEIGHTS
from socialite.assets import digest, verify
from training import brighter
from training.affect import average_precision, calibrate, comparison, decisions, ranked
from training.compare_emotions import SCORES
from training.goemotions import examples, fingerprint
from training.specialists import MODELS, load

BENCH = Path("benchmarks/affect")
LABELS = ("anger", "fear", "joy", "sadness", "surprise")


def balanced(gold, scores):
    cutoffs = []
    for values, hits, count in ranked(gold, scores):
        if not 0 < hits[-1] < len(gold):
            raise ValueError("Each group needs positive and negative development examples")
        # Sensitivity minus false-positive rate, multiplied by positives × negatives.
        gain = hits * len(gold) - count * hits[-1]
        best = int(gain.argmax())
        if gain[best] <= 0:
            cutoffs.append(np.nextafter(values[0], np.inf))
        else:
            cutoffs.append((values[best] + values[best + 1]) / 2)
    return np.array(cutoffs)


def fit():
    records = json.loads((BENCH / "calibration.json").read_bytes())
    revisions = {k: v[1] for k, v in MODELS.items()} | {"socialite": digest(WEIGHTS)}
    texts, _, targets = examples("dev")
    if len(texts) != 5414 or {k: v["revision"] for k, v in records.items()} != revisions:
        raise ValueError("Changed development comments or readers")
    gold = brighter.collapse(targets, LABELS)
    fits = {}
    for name, record in records.items():
        path = verify(SCORES / name / "dev.npz", record["dev_sha256"])
        fine = load(path, texts, record["revision"])
        if not np.array_equal(calibrate(targets, fine), record["thresholds"]):
            raise ValueError(f"Changed original cutoffs for {name}")
        scores = brighter.collapse(fine, LABELS)
        fits[name] = dict(f1=calibrate(gold, scores).tolist(), balanced=balanced(gold, scores).tolist())
    if dict(zip(LABELS, fits["socialite"]["balanced"], strict=True)) != BROAD_CUTOFFS:
        raise ValueError("Packaged broad cutoffs differ from the development fit")
    return records, fits


def evaluate(records, fits, table):
    earlier = json.loads((BENCH / "brighter.json").read_bytes())
    texts = table["text"]
    labels = np.column_stack([table[k] for k in LABELS])
    groups = len(set(map(fingerprint, texts)))
    if (earlier["labels"] != list(LABELS) or len(texts) != 5528 or groups != 2762
            or not np.isin(labels, [0, 1]).all() or earlier["readers"].keys() != records.keys()):
        raise ValueError("Changed transfer panel")
    gold = labels.astype(bool)
    readers, paired = {}, {}
    for name, record in records.items():
        old = earlier["readers"][name]
        path = verify(SCORES / name / "brighter.npz", old["sha256"])
        values = load(path, texts, record["revision"])
        scores = brighter.collapse(values, LABELS)
        original = brighter.collapse(values >= record["thresholds"], LABELS)
        choices = {"original": original, **{key: scores >= cuts for key, cuts in fits[name].items()}}
        results = {key: decisions(gold, pred) for key, pred in choices.items()}
        if (any(old[k] != v for k, v in results["original"].items())
                or average_precision(gold, scores) != old["ap"]):
            raise ValueError(f"Did not reproduce the original transfer scores for {name}")
        readers[name] = results
        paired[name] = choices["balanced"]
        if name == "socialite":
            paired.update(original=original, f1=choices["f1"])
    gaps = comparison(texts, gold, paired)
    return dict(protocol=digest(Path(__file__).with_suffix(".md")), source=digest(BENCH / "calibration.json"),
                previous=digest(BENCH / "brighter.json"), labels=list(LABELS), groups=groups, fits=fits,
                readers=readers, gaps=gaps, leads={k: g["simultaneous"][0] > 0 for k, g in gaps.items()})


if __name__ == "__main__":
    records, fits = fit()
    table = brighter.table("test", ["text", *LABELS])
    print(json.dumps(evaluate(records, fits, table), indent=2, allow_nan=False))
