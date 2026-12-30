"""Test whether one prompt changes how to interpret the other, holding out whole writers."""

import hashlib
import json
from pathlib import Path

import numpy as np

from socialite.assets import CACHE, digest, verify
from training.data import groups, switches
from training.replay import FOLLOWUP, write
from training.represent import STATES, TRAIN, inputs, read_states, state_path

RECIPES = [("linear", 0)] + [(kind, q) for kind in ("cross", "within") for q in (0.125, 0.5, 0.875)]


def training():
    rows, folds = [], []
    reference = json.loads((FOLLOWUP / "selection.json").read_text())
    views = {name: [] for name in ("examples", "evidence")}
    for split in TRAIN["call"]:
        path = Path("data", split + ".tsv")
        verify(path, reference["inputs_sha256"][str(path)])
        for view, blocks in views.items():
            part, _, signature = inputs(split, "9B", view)
            block = read_states(state_path(STATES, "9B", view, 27, split), signature, 27)
            if block.shape != (len(part), 4096):
                raise ValueError(f"Incomplete training states for {split}, {view}")
            blocks.append(block)
        writers = [r.group.split("-")[0] for r in part]
        index = {w: i % 3 for i, w in enumerate(sorted(set(writers)))}
        rows.extend(part)
        folds.extend(index[w] for w in writers)
    authors = {r.group.split("-")[0] for r in rows}
    if len(rows) != 1425 or len(authors) != 15 or any(len({folds[i] for i in unit}) != 1 for unit in groups(rows)):
        raise ValueError("Expected 15 distinct writers and intact scenarios")
    a, b = (np.concatenate(blocks) for blocks in views.values())
    sha = hashlib.sha256(np.column_stack((a, b)).astype("<f4", copy=False)).hexdigest()
    if sha != reference["state_sha256"]["call"]["train"]:
        raise ValueError("The two prompt matrices differ from the published training run")
    return rows, np.asarray(folds), a, b, sha


def gram(states, keep):
    # The omitted writers contribute neither to scaling nor to the columns of the kernel.
    train = states[keep].astype(np.float64)
    scale = np.maximum(train.std(0, ddof=1), 1e-7) * np.sqrt(states.shape[1])
    x = (states - train.mean(0)) / scale
    return x.dot(x[keep].T)


def kernel(a, b, kind, share):
    if kind == "linear":
        return a + b
    # Elementwise products are inner products of outer products, without storing them.
    quadratic = 2 * a * b if kind == "cross" else a * a + b * b
    return (1 - share) * (a + b) + share * quadratic


def fit(k, y, width):
    """Solve weighted logistic regression in the span of the training rows."""
    weights = np.bincount(y)[y].astype(float) ** -0.45
    weights /= weights.mean()
    # A log-odds coefficient w corresponds to columns -w/2, w/2 in the original fit.
    penalty = 0.6 * len(y) / (2 * width)
    alpha = np.zeros(len(y))
    intercept = 0.0
    logits = np.zeros(len(y))

    def objective(scores, coef):
        return weights.dot(np.logaddexp(0, (1 - 2 * y) * scores)) + 0.5 * penalty * coef.dot(k.dot(coef))

    for step in range(35):
        p = np.exp(-np.logaddexp(0, -logits))
        residual = weights * (p - y)
        gradient = residual + penalty * alpha
        error = max(float(np.abs(gradient).max()), float(abs(residual.mean())))
        if error < 1e-8:
            return alpha, intercept, dict(steps=step, residual=error)

        # Newton step with an unpenalized intercept. Its gradient requires sum(alpha) = 0.
        curvature = np.maximum(weights * p * (1 - p), 1e-12)
        system = k.copy()
        system.flat[::len(y) + 1] += penalty / curvature
        u, v = np.linalg.solve(system, np.column_stack((-gradient / curvature, np.ones(len(y))))).T
        db = (u.sum() + alpha.sum()) / v.sum()
        da = u - db * v
        slope = residual.dot(k.dot(da) + db) + penalty * k.dot(alpha).dot(da)
        value = objective(logits, alpha)
        amount = 1.0
        while amount >= 2 ** -20:
            proposal = alpha + amount * da
            bias = intercept + amount * db
            scores = k.dot(proposal) + bias
            if objective(scores, proposal) <= value + 1e-4 * amount * slope + 1e-11:
                alpha, intercept, logits = proposal, bias, scores
                break
            amount *= 0.5
        else:
            raise RuntimeError("Line search did not converge")
    raise RuntimeError("The fitted coefficients failed the optimality check")


def score(rows, margins):
    if margins.shape != (len(rows),) or not np.isfinite(margins).all():
        raise ValueError("Expected one finite held-out margin per call")
    author = np.array([r.group.split("-")[0] for r in rows])
    intent = np.array([r.intent for r in rows])
    correct = (margins > 0) == (intent != "literal")
    writers = {str(w): [int(correct[author == w].sum()), int((author == w).sum())] for w in sorted(set(author))}
    by_class = {str(c): int(correct[intent == c].sum()) for c in sorted(set(intent))}
    pairs = correct[switches(rows)].all(1)
    swaps = correct[[unit for unit in groups(rows) if len(unit) == 4]].all(1)
    accuracy = np.mean([right / count for right, count in writers.values()])
    result = float(accuracy + 0.2 * (pairs.mean() + swaps.mean()))
    return dict(score=result, correct=int(correct.sum()), by_class=by_class, writers=writers,
                pairs=int(pairs.sum()), pair_count=len(pairs), swaps=int(swaps.sum()), swap_count=len(swaps))


def compare():
    rows, folds, a, b, sha = training()
    labels = np.array([int(r.intent != "literal") for r in rows])
    margins = np.full((len(RECIPES), len(rows)), np.nan)
    records = [[] for _ in RECIPES]
    for i in range(3):
        keep = folds != i
        first, second = gram(a, keep), gram(b, keep)
        omitted = [r for r, held in zip(rows, ~keep, strict=True) if held]
        for j, (kind, q) in enumerate(RECIPES):
            values = kernel(first, second, kind, q)
            coef, offset, diagnostic = fit(values[keep], labels[keep], a.shape[1])
            held = values[~keep].dot(coef) + offset
            margins[j, ~keep] = held
            result = score(omitted, held)
            records[j].append(dict(fold=i, diagnostic=diagnostic, **result))
            print(i, kind, q, result["correct"], result["pairs"], result["swaps"], flush=True)
    trials = [dict(kind=k, share=q, folds=records[j], **score(rows, margins[j])) for j, (k, q) in enumerate(RECIPES)]
    linear = trials[0]
    cross = max(trials[1:4], key=lambda t: t["score"])
    within = max(trials[4:], key=lambda t: t["score"])
    checks = dict(score=cross["score"] >= linear["score"] + 0.005,
                  folds=sum(x["score"] > y["score"] for x, y in zip(cross["folds"], linear["folds"], strict=True)) >= 2,
                  serious=cross["by_class"]["literal"] >= linear["by_class"]["literal"] - 2,
                  groups=cross["pairs"] + cross["swaps"] >= linear["pairs"] + linear["swaps"] + 2,
                  within=cross["score"] > within["score"])
    out = CACHE / "matched"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "interactions.npy", margins)
    write(out / "interactions.json", dict(trials=trials, best_cross=cross["share"], best_within=within["share"],
                                         checks=checks, advance=all(checks.values()), training_states=sha,
                                         script=digest(Path(__file__)), protocol=digest(Path("training/interactions.md"))))


if __name__ == "__main__":
    compare()
