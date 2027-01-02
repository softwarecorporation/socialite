"""Select four related scores using only voters on the training rows of each nested fit."""

import argparse
import json
from pathlib import Path

import numpy as np

from socialite.affect import LABELS
from socialite.assets import digest, verify
from training import other_scores
from training.affect import average_precision, calibrate
from training.continuation import SEEDS
from training.goemotions import CONSENSUS, ROOT
from training.replay import write

OUTPUT = ROOT / "related"
EARLIER = Path("benchmarks/affect/other-scores")
ARMS = ("original", "random", "hard", "votes")


def neighbors(ratings):
    """Absolute Pearson correlation. Use integer units to keep zero covariance exact."""
    totals = ratings.sum(axis=0)
    cross = len(ratings) * (ratings.T @ ratings) - np.outer(totals, totals)
    norms = np.sqrt(np.diag(cross))
    scale = np.outer(norms, norms)
    corr = np.divide(abs(cross), scale, out=np.zeros_like(scale), where=scale > 0)
    np.fill_diagonal(corr, -1)
    return np.argsort(-corr, kind="stable")[:, :4]


def experiment(seed):
    groups, base, y = other_scores.source(seed)
    controls = EARLIER / f"{seed}.json"
    previous = json.loads(controls.read_bytes())
    if previous["source_sha256"] != digest(other_scores.RECORD) or previous["seed"] != seed:
        raise ValueError("The earlier controls used different inputs")
    with np.load(verify(ROOT / "ratings.npz", CONSENSUS), allow_pickle=False) as data:
        counts, votes = data["counts"].astype(np.int64), data["votes"].astype(np.int64)
    if not np.array_equal(votes >= 2, y) or not np.isin(counts, (2, 3, 4, 5)).all():
        raise ValueError("Rater totals disagree with the training split")
    # One unit is 1/60. All the possible vote fractions have a common denominator.
    shares = votes * (60 // counts)[:, None]
    rng = np.random.default_rng(1776)
    indices = np.arange(len(LABELS))
    random = np.stack([rng.choice(indices[indices != i], 4, replace=False) for i in indices])
    held_scores = {arm: np.full_like(base, np.nan) for arm in ARMS}
    choices = {arm: np.zeros_like(y) for arm in ARMS}
    ap = {arm: [] for arm in ARMS}
    saved = {}
    clipped = base.clip(1e-6, 1 - 1e-6)
    offsets = np.log(clipped) - np.log1p(-clipped)
    for outer in range(5):
        rows = np.flatnonzero(groups[:, 0] == outer)
        inner = groups[rows, 1]
        for k in range(5):
            held = rows[inner == k]
            cal = rows[inner == (k + 1) % 5]
            fit = rows[(inner != k) & (inner != (k + 1) % 5)]
            use = np.concatenate([cal, held])
            available = y[cal].any(axis=0)
            selections = dict(random=random, hard=neighbors(y[fit].astype(np.int64)), votes=neighbors(shares[fit]))
            for arm in ARMS:
                scores = base[use]
                if arm != "original":
                    selected = selections[arm]
                    weights = []
                    for i, columns in enumerate(selected):
                        values = base[np.ix_(fit, columns)]
                        center = values.mean(axis=0)
                        x = np.column_stack([np.ones(len(fit)), values - center])
                        w = other_scores.correct(x, offsets[fit, i], y[fit, i])
                        correction = np.sum((base[np.ix_(use, columns)] - center) * w[1:], axis=1)
                        z = offsets[use, i] + w[0] + correction
                        scores[:, i] = np.exp(-np.logaddexp(0, -z))
                        weights.append(w)
                    saved[f"{arm}-{outer}-{k}"] = np.column_stack([selected, weights])
                cut = np.full(len(LABELS), np.inf)
                cut[available] = calibrate(y[cal][:, available], scores[:len(cal), available])
                predicted = scores[len(cal):]
                held_scores[arm][held] = predicted
                choices[arm][held] = predicted >= cut
                ap[arm].extend(np.asarray(average_precision(y[held], predicted))[y[held].any(axis=0)])
        print(seed, "completed group", outer, flush=True)
    if any(not np.isfinite(scores).all() for scores in held_scores.values()):
        raise ValueError("Missing or nonfinite held-out scores")
    results = {arm: other_scores.counts(y, held_scores[arm], choices[arm], ap[arm]) for arm in ARMS}
    if results["original"] != previous["results"]["original"]:
        raise ValueError("The earlier nested decisions did not replay")
    results.update({arm: previous["results"][arm] for arm in ("identity", "strength")})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{seed}.npz"
    np.savez(path, **saved)
    return dict(seed=seed, controls=digest(controls), weights=digest(path), results=results)


def compare():
    runs = []
    for seed in SEEDS:
        row = json.loads((OUTPUT / f"{seed}.json").read_bytes())
        verify(OUTPUT / f"{seed}.npz", row["weights"])
        verify(EARLIER / f"{seed}.json", row["controls"])
        if row["seed"] != seed:
            raise ValueError("Mismatched fit")
        runs.append(row["results"])
    gains = {arm: {m: float(np.mean([r["votes"][m] - r[arm][m] for r in runs]))
                   for m in ("macro", "mean_ap", "micro", "mixed_exact", "within_ap")}
             for arm in ("original", "random", "hard", "identity", "strength")}
    target = gains["original"]
    tests = dict(consistent=all(r["votes"][m] > r["original"][m] for r in runs for m in ("macro", "mean_ap")),
                 improved=min(target["macro"], target["mean_ap"]) >= .005,
                 retained=min(target["micro"], target["mixed_exact"], target["within_ap"]) >= 0,
                 controls=all(min(row["macro"], row["mean_ap"]) > 0 for row in gains.values()))
    return dict(gains=gains, checks=tests, eligible=all(tests.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "compare"))
    parser.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if args.action == "fit":
        for seed in args.seed:
            write(OUTPUT / f"{seed}.json", experiment(seed))
    else:
        result = compare()
        write(OUTPUT / "comparison.json", result)
        print(result)
