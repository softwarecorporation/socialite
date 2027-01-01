"""Compare two readings of one decoder with each reading calibrated on its own."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from socialite.affect import LABELS, WEIGHTS
from socialite.assets import CACHE, REVISION, digest, verify
from socialite.context import REVISIONS
from training import eight
from training.compare_emotions import FROZEN, SCORES, freeze
from training.goemotions import ROOT, examples, fingerprint
from training.replay import write
from training.specialists import load

OUTPUT = ROOT / "choice-fusion"
N = len(eight.CHOICES)
COLUMNS = [LABELS.index(k) for k in eight.CHOICES]
VIEWS = ("socialite", "qwen")


def optimize(x, gold, balanced, *, classes=N):
    """One shared slope per view and one intercept per answer, fit in double precision."""
    rows = len(gold)
    if (x.ndim != 3 or x.shape[:2] != (rows, classes) or not np.isfinite(x).all()
            or not np.array_equal(np.unique(gold), np.arange(classes))):
        raise ValueError("Expected every feeling and a complete score matrix")
    target = np.eye(classes)[gold]
    mass = 1 / (classes * np.bincount(gold)[gold]) if balanced else np.full(rows, 1 / rows)
    centered = x - x.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(np.square(centered), axis=(0, 1)))
    if not np.all(rms > 0):
        raise ValueError("A view never distinguishes any choices")
    design = np.concatenate([centered / rms, np.broadcast_to(np.eye(classes), (rows, classes, classes))], axis=2)

    def objective(beta):
        z = design @ beta
        z -= z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        value = -np.dot(logp[np.arange(rows), gold], mass) + 0.5 * np.dot(beta, beta) / rows
        return value, np.exp(logp)

    beta = np.zeros(design.shape[2])
    for _ in range(50):
        value, p = objective(beta)
        gradient = np.einsum("i,ij,ijk->k", mass, p - target, design) + beta / rows
        if np.max(np.abs(gradient)) < 1e-9:
            return dict(slopes=(beta[:-classes] / rms).tolist(), bias=beta[-classes:].tolist())
        residual = design - np.einsum("ij,ijk->ik", p, design)[:, None, :]
        flat = residual.reshape(-1, len(beta))
        hessian = np.dot(flat.T, flat * (mass[:, None] * p).reshape(-1, 1)) + np.eye(len(beta)) / rows
        step = np.linalg.solve(hessian, gradient)
        for _ in range(32):
            if objective(beta - step)[0] <= value - 1e-4 * (gradient @ step):
                beta -= step
                break
            step *= 0.5
        else:
            raise ArithmeticError("Could not reduce the choice loss")
    raise ArithmeticError("Choice calibration did not converge")


def apply(scores, fit):
    return (scores @ np.array(fit["slopes"]) + fit["bias"]).argmax(axis=1)


def panel(split):
    if split == "eight":
        rows = eight.writing()
        return ([r["text"] for r in rows], np.ones(len(rows), dtype=bool),
                np.array([eight.CHOICES.index(r["label"]) for r in rows]),
                [r["id"][:-2] for r in rows], np.array([r["form"] for r in rows]))
    texts, _, truth = examples(split)
    keep = (truth.sum(1) == 1) & truth[:, COLUMNS].any(1)
    groups = [fingerprint(text) for text, ok in zip(texts, keep, strict=True) if ok]
    return texts, keep, truth[keep][:, COLUMNS].argmax(1), groups, None


def extract(directory):
    texts, keep, *_ = panel("dev")
    selected = [text for text, ok in zip(texts, keep, strict=True) if ok]
    path = OUTPUT / "baselines-dev.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tone = eight.tone(selected)
    qwen = eight.qwen(selected, directory)
    np.savez(path, tone_revision=REVISION, qwen_revision=REVISIONS["9B"], labels=eight.CHOICES,
             questions=hashlib.sha256(eight.questions(selected).encode()).hexdigest(), tone=tone, qwen=qwen)


def inputs(split):
    texts, keep, gold, groups, forms = panel(split)
    selected = [text for text, ok in zip(texts, keep, strict=True) if ok]
    base = OUTPUT if split == "dev" else ROOT
    path = base / f"baselines-{split}.npz"
    questions = hashlib.sha256(eight.questions(selected).encode()).hexdigest()
    manifest = dict(baselines=digest(path), questions=questions)
    with np.load(path, allow_pickle=False) as saved:
        if (str(saved["questions"]) != questions or saved["labels"].tolist() != list(eight.CHOICES)
                or str(saved["qwen_revision"]) != REVISIONS["9B"] or str(saved["tone_revision"]) != REVISION):
            raise ValueError("The question, order or reader changed")
        scores = {k: saved[k].astype(np.float64) for k in ("tone", "qwen")}
    if any(v.shape != (len(gold), N) or not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Missing or invalid baseline scores")
    records = json.loads(FROZEN.read_bytes())
    verify(WEIGHTS, records["socialite"]["revision"])
    if freeze() != records:
        raise ValueError("The original validation records changed")
    choices = {name: value.argmax(1) for name, value in scores.items()}
    for name, record in records.items():
        path = SCORES / name / f"{split}.npz"
        manifest[name] = digest(path)
        raw = load(path, texts, record["revision"])[keep][:, COLUMNS].astype(np.float64)
        choices[name] = raw.argmax(1)
        p = np.clip(raw, 1e-6, 1 - 1e-6)
        scores[name] = np.log(p) - np.log1p(-p)
    return scores, choices, gold, groups, forms, manifest


def conditions(scores):
    for name, values in scores.items():
        yield f"balanced-{name}", values[:, :, None], True
    together = np.stack([scores[k] for k in VIEWS], axis=2)
    yield "ordinary", together, False
    yield "combined", together, True


def measure(gold, choice):
    matrix = np.zeros((N, N), dtype=int)
    np.add.at(matrix, (gold, choice), 1)
    recall = matrix.diagonal() / matrix.sum(axis=1)
    return dict(correct=int(matrix.trace()), accuracy=float(matrix.trace() / len(gold)),
                balanced=float(recall.mean()), recall=recall.tolist(), confusion=matrix.tolist())


def cross_fit(rules, gold, groups):
    fold = np.array([int.from_bytes(key[:4], "big") % 5 for key in groups])
    fits, predictions = {}, {}
    for name, x, balanced in rules:
        out = np.full(len(gold), -1, dtype=int)
        held = []
        for i in range(5):
            test = fold == i
            fit = optimize(x[~test], gold[~test], balanced)
            held.append(fit)
            out[test] = apply(x[test], fit)
        predictions[name] = out
        fits[name] = dict(folds=held, full=optimize(x, gold, balanced))
    return fits, predictions


def development():
    scores, predictions, gold, groups, _, manifest = inputs("dev")
    fits, held = cross_fit(conditions(scores), gold, groups)
    predictions.update(held)
    results = {k: measure(gold, v) for k, v in predictions.items()}
    candidate = results["combined"]
    own = [results[f"balanced-{key}"] for key in VIEWS]
    combined = fits["combined"]
    criteria = dict(positive=all(min(f["slopes"]) > 0 for f in [*combined["folds"], combined["full"]]),
                    improves=all(candidate["balanced"] >= r["balanced"] + .005 for r in own),
                    prior=candidate["balanced"] > results["ordinary"]["balanced"],
                    raw=all(candidate["balanced"] > results[k]["balanced"] for k in VIEWS),
                    overall=all(candidate["accuracy"] >= r["accuracy"] - .01 for r in own))
    return dict(sha256=manifest, rows=len(gold), groups=len(set(groups)), labels=list(eight.CHOICES),
                results=results, fits=fits, criteria=criteria, qualifies=all(criteria.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "fit"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.action == "extract":
        extract(args.directory)
    else:
        report = development()
        write(OUTPUT / "selection.json", report)
        for name, row in report["results"].items():
            print(name, row["correct"], row["accuracy"], row["balanced"])
        print(report["criteria"], report["qualifies"])
