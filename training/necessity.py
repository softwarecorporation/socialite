"""Hold the facts fixed while changing how the person feels about the available route."""

import itertools
import json
from math import log
from pathlib import Path

import numpy as np

from socialite import query
from socialite.assets import digest
from socialite.context import REVISIONS
from training import conditions, emobench_score, support
from training.replay import write

ROOT = conditions.ROOT / "necessity"
PLAN = Path(__file__).with_suffix(".md")
METHODS = ("ordinary", "random", "fixed")
BASE = ("raw", "raw_without", "both", "matched")


def inputs(rows):
    x = conditions.features([q for row in rows for q in conditions.questions(*row)])
    z = support.features([q for row in rows for q in support.questions(*row)])
    checks, sizes = support.design(x, z, 1, "checks")
    return np.column_stack([x[:, 1], x[:, 2], checks]), (4096, 3, 4096, 3, *sizes)


def triples(n, shuffle):
    cells = np.arange(n).reshape(-1, 3, 3)
    if shuffle:
        rng = np.random.default_rng(1776)
        for i, j in itertools.product(range(3), repeat=2):
            cells[:, i, j] = rng.permutation(cells[:, i, j])
    return cells.transpose(0, 2, 1).reshape(-1, 3)


def losses(logits, target, groups):
    import torch

    values = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    if groups is None:
        return values.sum()
    return .75 * (torch.logsumexp(4 * values[groups], dim=1) - log(3)).sum()


def fit(x, sizes, target, keep, prefix):
    import torch

    # Factor the small row Gram matrix once per split. The final column penalizes the intercept too.
    train = x[keep]
    scale = np.maximum(train.std(0, ddof=1), 1e-7) * np.sqrt(np.repeat(sizes, sizes) * len(sizes))
    z = torch.from_numpy(np.column_stack(((x - train.mean(0)) / scale, np.ones(len(x)))))
    basis = z[keep]
    lower = torch.linalg.cholesky(basis @ basis.T)
    y = torch.from_numpy(target[keep])
    results, archive = {}, {}
    for method in METHODS:
        groups = None if method == "ordinary" else torch.from_numpy(triples(len(y), method == "random"))
        w = torch.zeros(len(y), 3, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([w], max_iter=1000, tolerance_grad=1e-7, tolerance_change=1e-13,
                                      line_search_fn="strong_wolfe")

        def objective():
            optimizer.zero_grad()
            value = losses(lower @ w, y, groups) + w.square().sum() / 2
            value.backward()
            return value

        optimizer.step(objective)
        value = objective().item()
        coef = torch.linalg.solve_triangular(lower.T, w.detach(), upper=True)
        full = (basis.T @ coef).requires_grad_()
        scores = z @ full
        check = losses(scores[keep], y, groups) + full.square().sum() / 2
        check.backward()
        deviation = full.grad.abs().max().item()
        torch.testing.assert_close(check.detach(), torch.tensor(value, dtype=torch.float64), atol=1e-7, rtol=0)
        if not torch.isfinite(scores).all() or not np.isfinite(deviation) or deviation > 1e-4:
            raise ValueError(f"Unfinished fit {prefix} {method}")
        archive[method] = full.detach().numpy()
        results[method] = (scores.detach().numpy(), dict(loss=value, residual=deviation))
    np.savez(ROOT / f"{prefix}.npz", **archive)
    return results


def margin(x):
    return x[:, 0] - np.maximum(x[:, 1], x[:, 2])


def cutoff(negatives):
    return max(0., float(np.sort(negatives)[-1 - len(negatives) // 50]))


def nested(x, sizes, y, writers):
    names = np.unique(writers)
    inner = {m: {w: np.full(len(y), np.nan) for w in names} for m in METHODS}
    decisions = {m + s: np.full_like(y, -1) for m in METHODS for s in ("", "_cut")}
    thresholds, runs = {}, {}
    for n in (2, 1):
        for away in itertools.combinations(names, n):
            key = "".join(away)
            keep = ~np.isin(writers, away)
            outputs = fit(x, sizes, y, keep, key)
            runs[key] = {m: stats for m, (_, stats) in outputs.items()}
            if n == 2:
                for m, (scores, _) in outputs.items():
                    for held, calibration in (away, away[::-1]):
                        rows = writers == calibration
                        inner[m][held][rows] = margin(scores[rows])
                continue
            thresholds[key] = {}
            for m, (scores, _) in outputs.items():
                negatives = inner[m][key][keep & (y != 0)]
                if len(negatives) != 252 or not np.isfinite(negatives).all():
                    raise ValueError("Expected calibration scores on seven other writing groups")
                boundary = thresholds[key][m] = cutoff(negatives)
                chosen = scores[~keep].argmax(1)
                decisions[m][~keep] = chosen
                blocked = (chosen == 0) & (margin(scores[~keep]) <= boundary)
                decisions[m + "_cut"][~keep] = np.where(blocked, 2, chosen)
            print("Held out", key, thresholds[key], flush=True)
    return decisions, thresholds, runs


def measure(y, pred):
    if pred.shape != y.shape or pred.dtype.kind != "i" or not np.isin(pred, [0, 1, 2]).all():
        raise ValueError("Incomplete requirement decisions")
    cm = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    wrong = int(cm[1:, 0].sum())
    claims = int(cm[:, 0].sum())
    hit = y == pred
    return dict(correct=int(hit.sum()), requirements=int(cm[0, 0]), unsupported=wrong, claimed=claims,
                false_fraction=wrong / claims if claims else None, false_alternatives=int(cm[[0, 2], 1].sum()),
                unresolved=int(cm[2, 2]), triples=int(hit.reshape(-1, 3).all(1).sum()),
                changed_fixed=int((np.ptp(pred.reshape(-1, 3, 3), axis=1) != 0).sum()), confusion=cm.tolist())


def compare(y, predictions, writers):
    results = {m: dict(**measure(y, p), decisions=p.tolist(),
                       by_writer=[measure(y[writers == w], p[writers == w]) for w in np.unique(writers)])
               for m, p in predictions.items()}
    gaps = {}
    for field, mask in (("recall", y == 0), ("accuracy", np.ones(len(y), dtype=bool))):
        hit = {m: (p[mask] == y[mask]).astype(float) for m, p in predictions.items()}
        main = hit.pop("fixed_cut")
        groups = writers[mask]
        gaps[field] = emobench_score.gaps(groups, main, hit)
        for m, other in hit.items():
            gaps[field][m]["omit_one"] = [float((main - other)[groups != w].mean()) for w in np.unique(groups)]

    def positive(control):
        return all(g[control]["simultaneous"][0] > 0 for g in gaps.values())

    a = results["fixed_cut"]
    checks = dict(half=a["requirements"] >= 72)
    for m in BASE:
        b = results[m]
        if m in ("raw", "raw_without"):
            checks[m] = (a["unsupported"] <= b["unsupported"] and a["false_alternatives"] <= b["false_alternatives"]
                         and a["unresolved"] >= b["unresolved"] and a["triples"] > b["triples"] and positive(m))
        else:
            checks[m] = a["unsupported"] < b["unsupported"] and a["unresolved"] >= b["unresolved"]
    helped = all(positive(m) and a["unsupported"] <= results[m]["unsupported"]
                 and a["requirements"] > results[m]["requirements"] and a["correct"] > results[m]["correct"]
                 for m in ("ordinary_cut", "random_cut"))
    return dict(results=results, gaps=gaps, checks=checks, qualified=all(checks.values()), grouping_helped=helped)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    first = conditions.ROOT / "comparison.json"
    second = support.ROOT / "comparison.json"
    previous, follow = json.loads(first.read_bytes()), json.loads(second.read_bytes())
    if (follow["qualified"] or previous["qualified"] or follow["first"] != digest(first)
            or previous["revision"] != REVISIONS["9B"] or previous["layer"] != query.LAYER
            or previous["writing"] != digest(conditions.DATA) or follow["protocol"] != digest(support.PLAN)):
        raise ValueError("Expected the two previous development studies with the same decoder and writing")
    ROOT.mkdir(exist_ok=True)
    rows, labels = conditions.situations(conditions.DATA)
    target = labels[:, 1]
    writers = np.repeat(list("ABCDEFGH"), 54)
    values, thresholds, records = nested(*inputs(rows), target, writers)
    controls = {k: np.array(follow["results"][k]["decisions"])[:, 1] for k in BASE}
    report = compare(target, controls | values, writers)
    write(ROOT / "comparison.json", dict(protocol=digest(PLAN), prior=digest(second), boundaries=thresholds,
                                         runs=records, **report))
    for name, r in report["results"].items():
        print(name, r["correct"], "correct,", r["requirements"], "needs,", r["unsupported"], "unsupported")
    print(report["checks"], report["qualified"], report["grouping_helped"])
