"""Can training against the most convincing nonrequirements improve recall at a strict cutoff?"""

from itertools import combinations, product
import json
from math import log
from pathlib import Path

import numpy as np

from socialite.assets import digest
from socialite.context import REVISIONS
from training import conditions, emobench_score, focus, necessity, necessity_order
from training.replay import write

PLAN = Path(__file__).with_suffix(".md")
ROOT = conditions.ROOT / "priority"
METHODS = ("individual", "all", "hard")
CONTROLS = ("raw", "raw_without", "fixed_cut", "random_cut", "named_agree")
CANDIDATE = "extra_hard"


def inputs(rows):
    from training import routes

    x, sizes = necessity.inputs(rows)
    prompts = [q for row in rows for q in routes.questions(row)]
    blocks = focus.state_blocks("conditions/routes", prompts, None, render=str, answers=conditions.LETTERS)
    named = np.concatenate(list(blocks), dtype=np.float64).reshape(len(rows), 2, 6, 4099)[:, 1]
    state = named[:, :, :-3].mean(1)
    scores = np.take_along_axis(named[:, :, -3:], routes.ORDERS.argsort(1)[None], axis=2).mean(1)
    scores -= scores.mean(1, keepdims=True)
    return {"base": (x, sizes), "extra": (np.column_stack((x, state, scores)), (*sizes, 4096, 3))}


def loss(logits, target, method):
    import torch
    from torch.nn.functional import softplus

    individual = softplus(torch.where(target, -logits, logits)).sum()
    if method == "individual":
        return individual
    negative = softplus(logits[~target, None] - logits[target]).mean(1)
    if method == "all":
        ranking = negative.mean()
    elif method == "hard":
        ranking = (torch.logsumexp(4 * negative, dim=0) - log(len(negative))) / 4
    else:
        raise ValueError("Unknown comparison loss")
    return .8 * individual + .2 * len(target) * ranking


def fit(x, sizes, required, keep):
    import torch

    train = x[keep]
    scale = np.maximum(train.std(0, ddof=1), 1e-7) * np.sqrt(len(sizes) * np.repeat(sizes, sizes))
    z = torch.from_numpy(np.column_stack(((x - train.mean(0)) / scale, np.ones(len(x)))))
    basis = z[keep]
    lower = torch.linalg.cholesky(basis @ basis.T)
    target = torch.from_numpy(required[keep])
    for method in METHODS:
        w = torch.zeros(len(target), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([w], max_iter=1000, tolerance_grad=1e-7,
                                      tolerance_change=1e-13, line_search_fn="strong_wolfe")

        def objective():
            optimizer.zero_grad()
            value = loss(lower @ w, target, method) + w.square().sum() / 2
            value.backward()
            return value

        optimizer.step(objective)
        value = objective().item()
        coef = torch.linalg.solve_triangular(lower.T, w.detach()[:, None], upper=True)
        full = (basis.T @ coef[:, 0]).requires_grad_()
        scores = z @ full
        check = loss(scores[keep], target, method) + full.square().sum() / 2
        check.backward()
        residual = full.grad.abs().max().item()
        torch.testing.assert_close(check.detach(), torch.tensor(value, dtype=torch.float64), atol=1e-7, rtol=0)
        if not torch.isfinite(scores).all() or not residual <= .0001:
            raise ValueError(f"Unfinished {method} fit: {residual}")
        yield method, full.detach().numpy(), scores.detach().numpy(), dict(loss=value, residual=residual)


def nested(views, target, group, controls):
    sessions = np.unique(group)
    keys = [f"{name}_{m}" for name, m in product(views, METHODS)]
    inner = {w: {k: np.full(len(group), np.nan) for k in keys} for w in sessions}
    held = {k: np.full(len(group), np.nan) for k in keys}
    fallback = np.where(controls["random_cut"] == 1, 1, 2)
    decisions = {k: np.full_like(target, -1) for k in keys}
    runs, boundaries = {}, {}
    for n in (2, 1):
        for away in combinations(sessions, n):
            split = "".join(away)
            keep = ~np.isin(group, away)
            runs[split], weights = {}, {}
            if n == 1:
                boundaries[split] = {}
            for name, (x, sizes) in views.items():
                for method, w, scores, stats in fit(x, sizes, target == 0, keep):
                    key = f"{name}_{method}"
                    runs[split][key] = stats
                    weights[key] = w
                    if n == 2:
                        for outer, other in (away, away[::-1]):
                            inner[outer][key][group == other] = scores[group == other]
                        continue
                    negatives = inner[split][key][keep & (target != 0)]
                    if len(negatives) != 252 or not np.isfinite(negatives).all():
                        raise ValueError("Incomplete calibration outside the held-out session")
                    cut = boundaries[split][key] = necessity.cutoff(negatives)
                    held[key][~keep] = scores[~keep]
                    decisions[key][~keep] = np.where(scores[~keep] > cut, 0, fallback[~keep])
            np.savez(ROOT / f"{split}.npz", **weights)
            print("Held out", split, "maximum derivative", max(v["residual"] for v in runs[split].values()))
    return decisions, held, boundaries, runs


def compare(target, readers, group):
    results = {k: dict(**necessity.measure(target, p), decisions=p.tolist(),
                       by_writer=[necessity.measure(target[group == w], p[group == w]) for w in np.unique(group)])
               for k, p in readers.items()}
    gaps = {}
    for name, use in (("accuracy", np.ones(len(target), dtype=bool)), ("recall", target == 0)):
        hit = {k: (p[use] == target[use]).astype(float) for k, p in readers.items()}
        gaps[name] = emobench_score.gaps(group[use], hit.pop(CANDIDATE), hit)

    def improves(other):
        return all(v[other]["simultaneous"][0] > 0 for v in gaps.values())

    def matches(a, b):
        return all(a[k] >= b[k] for k in ("correct", "triples", "requirements"))

    a = results[CANDIDATE]
    checks = dict(half=a["requirements"] >= 72, limit=a["unsupported"] <= 7,
                  alternatives=a["false_alternatives"] <= results["random_cut"]["false_alternatives"])
    for name in CONTROLS:
        checks[name] = improves(name) if name in ("raw", "raw_without") else matches(a, results[name])
    for name, b in results.items():
        if name != CANDIDATE and name not in CONTROLS:
            checks[name] = not (matches(b, a) and b["unsupported"] <= a["unsupported"]
                                and b["false_alternatives"] <= a["false_alternatives"])
    return dict(results=results, gaps=gaps, checks=checks, qualified=all(checks.values()),
                hard_helped=improves("extra_all") and a["unsupported"] <= results["extra_all"]["unsupported"],
                extra_helped=improves("base_hard") and a["unsupported"] <= results["base_hard"]["unsupported"])


if __name__ == "__main__":
    import torch
    from training import routes

    torch.set_num_threads(1)
    path = routes.ROOT / "comparison.json"
    previous = json.loads(path.read_bytes())
    if (previous["qualified"] or previous["writing"] != digest(conditions.DATA)
            or previous["prior"] != digest(necessity.ROOT / "comparison.json")
            or previous["plan"] != digest(routes.PLAN) or previous["decoder"] != REVISIONS["9B"]):
        raise ValueError("Expected the unsuccessful substitute comparison on these same passages")
    ROOT.mkdir(exist_ok=True)
    rows, labels = conditions.situations(conditions.DATA)
    y = labels[:, 1]
    writers = np.repeat(list("ABCDEFGH"), 54)
    control = {k: np.array(previous["results"][k]["decisions"]) for k in CONTROLS}
    choices, scores, thresholds, runs = nested(inputs(rows), y, writers, control)
    report = compare(y, control | choices, writers)
    write(ROOT / "comparison.json", dict(plan=digest(PLAN), prior=digest(path), runs=runs, boundaries=thresholds,
                                         raw_scores={k: v.tolist() for k, v in scores.items()},
                                         order={k: necessity_order.order(v) for k, v in scores.items()}, **report))
    for name, r in report["results"].items():
        print(name, r["correct"], "correct,", r["requirements"], "required,", r["unsupported"], "unsupported")
    print(report["checks"], report["qualified"], report["hard_helped"], report["extra_helped"])
