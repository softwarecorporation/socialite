"""Check whether the identities of the *other* 27 emotion scores help on withheld training data."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from socialite.affect import LABELS
from socialite.assets import digest, verify
from training.affect import average_precision, calibrate, decisions
from training.continuation import OUTPUT as SOURCE, SEEDS
from training.goemotions import ROOT, examples, fingerprint
from training.replay import write

RECORD = Path("benchmarks/affect/continuation.json")
OUTPUT = ROOT / "other-scores"
ARMS = ("original", "strength", "identity")


def correct(x, offset, y):
    """Newton steps for a convex logistic residual with a zero-centered ridge prior."""
    w = np.zeros(x.shape[1])
    for _ in range(30):
        z = offset + np.dot(x, w)
        p = np.exp(-np.logaddexp(0, -z))
        g = np.dot(x.T, p - y) + 2 * w
        if np.max(np.abs(g)) <= 1e-7:
            return w
        h = np.dot(x.T, (p * (1 - p))[:, None] * x) + 2 * np.eye(len(w))
        step = np.linalg.solve(h, g)
        before = np.logaddexp(0, np.where(y, -z, z)).sum() + np.dot(w, w)
        for power in range(24):
            trial = w - step / (2 ** power)
            a = offset + np.dot(x, trial)
            loss = np.logaddexp(0, np.where(y, -a, a)).sum() + np.dot(trial, trial)
            if loss <= before + 1e-11:
                w = trial
                break
        else:
            raise ValueError("Residual correction did not descend")
    raise ValueError("Residual correction did not converge")


def adjust(p, y, fit, other, arm):
    """The target score is an offset. It is never one of its own predictors."""
    clipped = p.clip(1e-6, 1 - 1e-6)
    logits = np.log(clipped) - np.log1p(-clipped)
    result = np.empty((len(other), p.shape[1]))
    weights = []
    for i in range(p.shape[1]):
        values = np.delete(p, i, axis=1)
        if arm == "strength":
            values = np.sort(values, axis=1)[:, ::-1]
        elif arm != "identity":
            raise ValueError("Unknown adjustment")
        center = values[fit].mean(axis=0)
        x = np.column_stack((np.ones(len(p)), values - center))
        w = correct(x[fit], logits[fit, i], y[fit, i])
        weights.append(w)
        z = logits[other, i] + np.dot(x[other], w)
        result[:, i] = np.exp(-np.logaddexp(0, -z))
    return result, np.stack(weights)


def source(seed):
    texts, _, labels = examples("train")
    groups = np.array([[int.from_bytes(fingerprint(t)[i:i + 4], "big") % 5 for i in (0, 4)] for t in texts])
    report = json.loads(RECORD.read_bytes())
    run, = [entry for entry in report["runs"] if entry["seed"] == seed]
    p = np.empty(labels.shape, dtype=np.float32)
    original = np.empty_like(labels)
    if p.shape != (43252, len(LABELS)) or len(run["folds"]) != 5:
        raise ValueError("Wrong number of comments, labels or original fits")
    for j, fold in enumerate(run["folds"]):
        ix = groups[:, 0] == j
        path = verify(SOURCE / str(seed) / f"{j}-10.npz", fold["epochs"]["10"]["sha256"])
        with np.load(path, allow_pickle=False) as file:
            if file["scores"].shape != (ix.sum(), len(LABELS)) or fold["held"] != int(ix.sum()):
                raise ValueError("Incorrect held-out group")
            p[ix] = file["scores"]
            original[ix] = p[ix] >= file["thresholds"]
    summary = decisions(labels, original)
    summary["mean_ap"] = float(np.mean(average_precision(labels, p)))
    if any(summary[key] != v for key, v in run["scores"]["10"].items()):
        raise ValueError("Original checkpoint did not replay")
    return groups, p.astype(np.float64), labels


def counts(y, p, chosen, parts):
    summary = decisions(y, chosen)
    mixed = y.sum(axis=1) > 1
    neutral = LABELS.index("neutral")
    false = chosen & ~y
    return dict(macro=summary["macro"], micro=summary["micro"], exact=summary["exact"],
                mean_ap=float(np.mean(average_precision(y, p))), within_ap=float(np.mean(parts)),
                mixed=int(mixed.sum()), mixed_exact=int((chosen[mixed] == y[mixed]).all(axis=1).sum()),
                extra_neutral=int(false[:, neutral].sum()), extra_other=int(np.delete(false, neutral, axis=1).sum()),
                f1=summary["f1"])


def experiment(seed):
    groups, base, y = source(seed)
    scores = {arm: np.full_like(base, np.nan) for arm in ARMS}
    choices = {arm: np.zeros_like(y) for arm in ARMS}
    ap = {arm: [] for arm in ARMS}
    weights, rotations = {}, []
    for j in range(5):
        rows = np.flatnonzero(groups[:, 0] == j)
        inner, p, gold = groups[rows, 1], base[rows], y[rows]
        for k in range(5):
            held = np.flatnonzero(inner == k)
            cal = np.flatnonzero(inner == (k + 1) % 5)
            use = np.concatenate((cal, held))
            fit = np.setdiff1d(np.arange(len(rows)), use)
            available = gold[cal].any(axis=0)
            rotations.append(dict(group=j, part=k, fit=len(fit), calibrate=len(cal), held=len(held),
                                  absent=np.flatnonzero(~available).tolist()))
            for arm in ARMS:
                if arm == "original":
                    values = p[use]
                else:
                    values, w = adjust(p, gold, fit, use, arm)
                    weights[f"{arm}-{j}-{k}"] = w
                cutoffs = np.full(len(LABELS), np.inf)
                cutoffs[available] = calibrate(gold[cal][:, available], values[:len(cal), available])
                pred = values[len(cal):]
                scores[arm][rows[held]] = pred
                choices[arm][rows[held]] = pred >= cutoffs
                ap[arm].extend(np.array(average_precision(gold[held], pred))[gold[held].any(axis=0)])
        print(seed, "finished group", j, flush=True)
    if not np.array_equal(scores["original"], base) or any(not np.isfinite(p).all() for p in scores.values()):
        raise ValueError("Missing or out-of-order predictions")
    results = {a: counts(y, scores[a], choices[a], ap[a]) for a in ARMS}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{seed}.npz"
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        staged = Path(tmp) / path.name
        np.savez(staged, **weights)
        if path.exists() and digest(path) != digest(staged):
            raise ValueError("Changed fitted corrections")
        staged.replace(path)
    return dict(seed=seed, rows=len(y), source_sha256=digest(RECORD), weights_sha256=digest(path),
                rotations=rotations, results=results)


def compare():
    runs = []
    for seed in SEEDS:
        report = json.loads((OUTPUT / f"{seed}.json").read_bytes())
        verify(OUTPUT / f"{seed}.npz", report["weights_sha256"])
        if report["seed"] != seed or report["source_sha256"] != digest(RECORD):
            raise ValueError("Changed comparison input")
        runs.append(report["results"])
    gains = {arm: {key: float(np.mean([r["identity"][key] - r[arm][key] for r in runs]))
                   for key in ("macro", "micro", "mean_ap", "within_ap", "mixed_exact")}
             for arm in ("original", "strength")}
    consistent = all(r["identity"][k] > r["original"][k] for k in ("macro", "mean_ap") for r in runs)
    improved = all(gains["original"][k] >= 0.005 and gains["strength"][k] > 0 for k in ("macro", "mean_ap"))
    retained = all(gains["original"][k] >= 0 for k in ("micro", "mixed_exact", "within_ap"))
    return dict(gains=gains, consistent=consistent, improved=improved, retained=retained,
                qualifies=consistent and improved and retained)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "compare"))
    parser.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if args.action == "fit":
        for seed in args.seed:
            result = experiment(seed)
            write(OUTPUT / f"{seed}.json", result)
            print({a: {k: v for k, v in row.items() if k != "f1"} for a, row in result["results"].items()})
    else:
        summary = compare()
        write(OUTPUT / "comparison.json", summary)
        print(summary)
