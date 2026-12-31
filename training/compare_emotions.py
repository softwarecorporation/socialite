"""Calibrate on GoEmotions validation, then score the same two tests for every reader."""

import argparse
import json

import numpy as np

from socialite.affect import LABELS, WEIGHTS
from socialite.assets import digest, verify
from training import brighter
from training.affect import average_precision, calibrate, comparison, decisions, development
from training.goemotions import CONSENSUS, ROOT, count_votes, examples
from training.replay import write
from training.specialists import MODELS, load

SCORES = ROOT / "predictions"
FROZEN = ROOT / "calibration.json"


def validation(name, revision):
    texts, _, gold = examples("dev")
    path = SCORES / name / "dev.npz"
    scores = load(path, texts, revision)
    return dict(revision=revision, dev_sha256=digest(path), **development(texts, gold, scores),
                thresholds=calibrate(gold, scores).tolist())


def freeze():
    records = {name: validation(name, model[1]) for name, model in MODELS.items()}
    records["socialite"] = validation("socialite", digest(WEIGHTS))
    with np.load(WEIGHTS, allow_pickle=False) as head:
        if (head["labels"].tolist() != list(LABELS)
                or not np.array_equal(head["thresholds"], records["socialite"]["thresholds"])):
            raise ValueError("Packaged decision thresholds differ from the validation fit")
    return records


def evaluate(records, split):
    transfer = split == "brighter"
    if transfer:
        texts, keep = brighter.inputs()
        labels, gold = brighter.targets(keep)
    else:
        texts, _, gold = examples("test")
        labels = list(LABELS)
    predictions, reports = {}, {}
    for name, record in records.items():
        path = SCORES / name / f"{split}.npz"
        values = load(path, texts, record["revision"])
        chosen = values >= np.array(record["thresholds"])
        if transfer:
            direct = chosen[:, [LABELS.index(label) for label in labels]]
            alternate = dict(direct=decisions(gold, direct))
            chosen = brighter.collapse(chosen, labels)
            values = brighter.collapse(values, labels)
        else:
            alternate = dict(fixed=decisions(gold, values >= 0.5))
        ap = average_precision(gold, values)
        predictions[name] = chosen
        reports[name] = dict(sha256=digest(path), **decisions(gold, chosen), ap=ap,
                             mean_ap=float(np.mean(ap)), **alternate)
    return dict(labels=labels, readers=reports, gaps=comparison(texts, gold, predictions))


def raters(records):
    """Compare the original scores with human votes, without fitting a new calibration."""
    texts = examples("test")[0]
    votes, counts, _ = count_votes("test")
    share = votes / counts[:, None]
    variance = float((share * (1 - share)).mean())
    with np.load(verify(ROOT / "ratings.npz", CONSENSUS), allow_pickle=False) as data:
        prior = (data["votes"] / data["counts"][:, None]).mean(axis=0)
    errors = {"training_mean": float(np.square(prior - share).mean())}
    for name, record in records.items():
        values = load(SCORES / name / "test.npz", texts, record["revision"])
        errors[name] = float(np.square(values - share).mean())
    return dict(rows=len(texts), ratings=int(counts.sum()), disagreement=variance, vote_mse=errors,
                brier={name: variance + error for name, error in errors.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dev", "freeze", "test", "brighter", "raters"))
    args = parser.parse_args()
    if args.action == "dev":
        for key, (_, rev, *_) in MODELS.items():
            if (SCORES / key / "dev.npz").exists():
                result = validation(key, rev)
                print(key, {k: result[k] for k in ("macro", "micro", "exact", "mean_ap")})
    elif args.action == "freeze":
        write(FROZEN, freeze())
        print("Calibration SHA-256:", digest(FROZEN))
    else:
        records = json.loads(FROZEN.read_text())
        verify(WEIGHTS, records["socialite"]["revision"])
        if freeze() != records:
            raise ValueError("Calibration changed since freeze")
        report = raters(records) if args.action == "raters" else evaluate(records, args.action)
        write(ROOT / f"{args.action}.json", report)
        if args.action == "raters":
            print(report)
        for key, result in report.get("readers", {}).items():
            print(key, {k: result[k] for k in ("macro", "micro", "exact", "mean_ap")}, report["gaps"].get(key))
