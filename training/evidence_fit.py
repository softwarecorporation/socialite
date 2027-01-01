"""Learn whether a view is supported without changing which direction the earlier reader prefers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from socialite.assets import digest
from training import basis, conditions, emobench_score, focus, opinion, preferences, scene
from training.replay import write

PLAN = Path(__file__).with_suffix(".md")
ROOT = preferences.ROOT / "evidence_fit"
ANSWERS = preferences.BENCH / "basis/answers.json"
EARLIER = (*opinion.BASES, "hint_letters_first", "hint_words_mean", "source")
METHODS = ("plain", "joint", "direct", "evidence", "letters", "shuffled", "gate")
THREE_WAY = ("plain", "joint")


def source():
    return dict(plan=digest(PLAN), writing=digest(preferences.TEST), original=digest(opinion.ORIGINAL),
                basis=digest(ANSWERS), reminder=digest(basis.REMINDER))


def features():
    rows = preferences.writing()
    direct = [conditions.questions(*row)[0] for row in rows]
    old = json.loads(opinion.ORIGINAL.read_bytes())
    x = np.concatenate(list(focus.state_blocks("conditions/preferences/test", direct, render=str,
                                               answers=conditions.LETTERS)), dtype=np.float64)
    x[:, -3:] -= x[:, -3:].mean(1, keepdims=True)
    if old["writing"] != digest(preferences.TEST) or old["features"] != sha256(x.tobytes()).hexdigest():
        raise ValueError("Changed direct questions or states")
    prompts = [q for row in rows for q in basis.questions(row)]
    blocks = focus.state_blocks("conditions/preferences/basis", prompts, render=str, answers=basis.LETTERS)
    values = np.concatenate(list(blocks), dtype=np.float64).reshape(len(rows), 8, 4100)
    np.testing.assert_array_equal(values[:, :, -4:], json.loads(ANSWERS.read_bytes())["values"])
    evidence = values[:, :4]
    logits = basis.pooled(evidence[:, :, -4:])
    logits -= logits.mean(1, keepdims=True)
    return x, np.column_stack([evidence[:, :, :-4].mean(1), logits])


def train():
    import torch

    torch.set_num_threads(1)
    direct, evidence = features()
    target = np.tile(np.arange(3), 48)
    writers = np.arange(144) // 18
    scores = {k: np.full((144, 3 if k in THREE_WAY else 2), np.nan) for k in METHODS}
    combined = np.column_stack([direct, evidence])
    letters = np.column_stack([direct[:, -3:], evidence[:, -4:]])
    runs, coefficients = [], {}
    for fold in range(8):
        train = np.flatnonzero(writers != fold)
        test = writers == fold
        balanced = np.concatenate([train, train[target[train] == 2]])
        shuffled = combined.copy()
        shuffled[train, direct.shape[1]:] = evidence[np.random.default_rng(1776 + fold).permutation(train)]
        fits = {}
        for name in METHODS:
            if name in ("direct", "plain"):
                x, widths = direct, (4096, 3)
            elif name == "evidence":
                x, widths = evidence, (4096, 4)
            elif name == "letters":
                x, widths = letters, (3, 4)
            else:
                x, widths = (shuffled if name == "shuffled" else combined), (4096, 3, 4096, 4)
            indices = train if name in THREE_WAY else balanced
            labels = target if name in THREE_WAY else (target != 2).astype(int)
            w, b, fits[name] = scene.fit(x[indices], labels[indices], widths, 1., classes=scores[name].shape[1])
            scores[name][test] = np.einsum("ij,jk->ik", x[test], w) + b
            coefficients[f"{fold}_{name}_w"], coefficients[f"{fold}_{name}_b"] = w, b
        runs.append(fits)
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(ROOT / "coefficients.npz", **coefficients)
    write(ROOT / "training.json", dict(source=source(), folds=runs, scores={k: x.tolist() for k, x in scores.items()}))


def compare(record):
    if record["source"] != source() or set(record["scores"]) != set(METHODS):
        raise ValueError("Changed study inputs or missing fit")
    old = np.asarray(json.loads(opinion.ORIGINAL.read_bytes())["scores"]["combined"], dtype=float)
    direction = np.where(old[:, 0] == old[:, 1], 2, old[:, :2].argmax(1))
    values = np.asarray(json.loads(ANSWERS.read_bytes())["values"], dtype=float)
    previous = basis.compare(values)["results"]
    decisions = {k: previous[k]["decisions"] for k in EARLIER}
    strength = basis.pooled(values[:, :4])
    decisions["fixed_direction"] = np.where(strength[:, :2].max(1) > strength[:, 2:].max(1), direction, 2)
    for name, scores in record["scores"].items():
        x = np.asarray(scores, dtype=float)
        if x.shape != (144, 3 if name in THREE_WAY else 2) or not np.isfinite(x).all():
            raise ValueError("Incomplete preference readings")
        decisions[name] = x.argmax(1) if name in THREE_WAY else np.where(x[:, 1] > x[:, 0], direction, 2)
    results, hits = {}, {}
    for name, pred in decisions.items():
        results[name], hits[name] = preferences.measure(pred)
    writers = np.arange(48) // 6
    main = hits.pop("gate")
    gaps = emobench_score.gaps(writers, main, hits)
    for name, gap in gaps.items():
        delta = main - hits[name]
        gap["omit_one"] = [float(delta[writers != i].mean()) for i in range(8)]
    c = results["gate"]
    checks = dict(coverage=c["complete"] >= 32 and c["correct"] >= 124 and c["invented"] <= 10
                  and c["confusion"][0][0] >= 45 and c["confusion"][1][1] >= 42 and c["opposite"] <= 3)
    for name in (*EARLIER[:-1], "plain", "shuffled"):
        r = results[name]
        checks[name] = (c["complete"] > r["complete"] and c["correct"] >= r["correct"] and c["invented"] < r["invented"]
                        and all(c[m] <= r[m] for m in ("unsupported_wishes", "unsupported_aversions")))
    for name in ("scores", "combined"):
        checks[name + "_omissions"] = min(gaps[name]["omit_one"]) > 0
    for name in ("plain", "joint", "direct", "evidence", "letters", "fixed_direction"):
        r = results[name]
        checks[name + "_tradeoff"] = not (r["complete"] >= c["complete"] and r["correct"] >= c["correct"]
                                          and r["invented"] <= c["invented"] and r["opposite"] <= c["opposite"])
    return dict(results=results, gaps=gaps, checks=checks, qualified=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "compare"))
    parser.add_argument("--training", type=Path, default=preferences.BENCH / "evidence_fit/training.json")
    args = parser.parse_args()
    if args.action == "train":
        train()
    else:
        report = compare(json.loads(args.training.read_bytes()))
        write(ROOT / "comparison.json", dict(training=digest(args.training), **report))
        for name, r in report["results"].items():
            print(name, r["complete"], r["correct"], r["invented"], r["opposite"], r["missed"])
        print(report["checks"], report["qualified"])
