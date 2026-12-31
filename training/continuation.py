"""Compare continued optimization with the same fit at epoch ten, using training comments only."""

import argparse
import json

import numpy as np

from socialite.assets import digest, verify
from training.affect import average_precision, calibrate, decisions
from training.emotion_states import LAYERS
from training.goemotions import ROOT, examples, fingerprint
from training.replay import write
from training.tune_emotions import BATCH, fit, states

OUTPUT = ROOT / "continuation"
SEEDS = (42, 43, 44)
STEPS = (10, 40)


def loss(x, y, head):
    """Evaluate the ranking objective on the fitting partition, without dropout."""
    total = 0.0
    for i in range(0, len(x), BATCH):
        labels = y[i:i + BATCH]
        z = np.dot(x[i:i + BATCH].astype(np.float64), head["weight"]) + head["bias"]
        bce = np.logaddexp(0, np.where(labels, -z, z)).mean(1)
        p = np.exp(-np.logaddexp(0, -z))
        pos = np.mean(np.exp(-p), axis=1, where=labels)
        neg = np.mean(np.exp(p), axis=1, where=~labels)
        total += (0.8 * bce + 0.2 * pos * neg).sum()
    return float(total / len(x))


def experiment(seed):
    texts, _, y = examples("train")
    x = states("train", LAYERS)
    group = np.array([int.from_bytes(fingerprint(t)[:4], "big") % 5 for t in texts])
    folder = OUTPUT / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    folds = []
    for held in range(5):
        calibration = group == (held + 1) % 5
        train = (group != held) & ~calibration
        test = group == held
        inputs, labels = x[train], y[train]
        ordered = np.concatenate([x[calibration], x[test]])
        record = dict(train=len(inputs), calibration=int(calibration.sum()), held=int(test.sum()), epochs={})
        for epoch, _, head, values in fit(inputs, labels, ordered, "stack", seed, "ranking", checkpoints=STEPS):
            cut = calibrate(y[calibration], values[:record["calibration"]])
            path = folder / f"{held}-{epoch}.npz"
            np.savez(path, thresholds=cut, scores=values[record["calibration"]:])
            record["epochs"][str(epoch)] = dict(sha256=digest(path), loss=loss(inputs, labels, head))
        folds.append(record)
        print("Seed", seed, "completed group", held, flush=True)
    write(folder / "folds.json", folds)


def compare():
    texts, _, y = examples("train")
    group = np.array([int.from_bytes(fingerprint(t)[:4], "big") % 5 for t in texts])
    runs = []
    for seed in SEEDS:
        folder = OUTPUT / str(seed)
        folds = json.loads((folder / "folds.json").read_bytes())
        if len(folds) != 5:
            raise ValueError("Expected a prediction for each group")
        choices, scores = {}, {}
        for epoch in STEPS:
            p = np.full(y.shape, np.nan, dtype=np.float32)
            chosen = np.empty_like(y)
            for held, fold in enumerate(folds):
                record = fold["epochs"][str(epoch)]
                path = verify(folder / f"{held}-{epoch}.npz", record["sha256"])
                with np.load(path, allow_pickle=False) as data:
                    p[group == held] = data["scores"]
                    chosen[group == held] = data["scores"] >= data["thresholds"]
            summary = decisions(y, chosen)
            scores[epoch] = {key: summary[key] for key in ("macro", "micro", "exact")}
            scores[epoch]["mean_ap"] = float(np.mean(average_precision(y, p)))
            choices[epoch] = chosen
        short, long = STEPS
        change = {k: scores[long][k] - scores[short][k] for k in scores[short]}
        flips = float(np.mean(choices[short] != choices[long]))
        runs.append(dict(seed=seed, scores=scores, delta=change, changed=flips, folds=folds))
        print(seed, scores, change, "fraction changed", flips)
    gains = {key: float(np.mean([r["delta"][key] for r in runs])) for key in ("macro", "micro", "mean_ap")}
    consistent = all(r["delta"][k] > 0 for r in runs for k in ("macro", "mean_ap"))
    eligible = consistent and gains["macro"] >= 0.005 and gains["mean_ap"] >= 0.01 and gains["micro"] >= 0
    print("Average changes", gains, "eligible", eligible)
    write(OUTPUT / "comparison.json", dict(rows=len(texts), runs=runs, gains=gains, eligible=eligible))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "compare"))
    parser.add_argument("--seed", choices=SEEDS, type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if args.action == "compare":
        compare()
    else:
        for seed in args.seed:
            experiment(seed)
