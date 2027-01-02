"""Test whether reversing the choices reveals evidence inside the same decoder."""

import argparse
import json
from pathlib import Path

import numpy as np

from socialite.assets import CACHE, digest
from training import focus, holder, roles, sharing, voices
from training.replay import write

PLAN = Path(__file__).with_suffix(".md")
ROOT = CACHE / "affect/direction"
BENCH = roles.BENCH / "direction"
VIEWS = {"ridge": ("margins",), "difference": ("difference",),
         "mean": ("margins", "mean"), "candidate": ("margins", "difference")}


def states(split, texts, record, key):
    choices, prompts = sharing.inputs(texts)[key]
    blocks = focus.state_blocks(f"{split}-{key}", prompts, render=str, answers=choices)
    rows = np.concatenate(list(blocks)).reshape(len(texts), 5, 2, -1)
    if not np.array_equal(rows[..., 4096:], record[key]):
        raise ValueError(f"Question scores changed in {split}-{key}")
    return rows[..., :4096]


def train():
    calibration, labels = sharing.calibration(sharing.CALIBRATION)
    earlier, gold = voices.writing(sharing.DATA)
    notes, _ = voices.writing(roles.DATA)
    saved = json.loads(holder.CALIBRATION.read_bytes())
    recorded = json.loads((roles.BENCH / "answers/local.json").read_bytes())
    if saved["source"] != sharing.source(calibration, earlier) or recorded["source"] != roles.source(notes):
        raise ValueError("Study materials or decoder changed")
    splits = [("sharing-calibration", calibration, saved["calibration"]),
              ("sharing-test", earlier, saved["test"]), ("roles-test", notes, recorded["test"])]
    y = np.concatenate((labels, gold))
    rates = y.mean(axis=0)
    target = (y - rates).ravel()
    n = target.size
    grams = {key: np.zeros((n + len(notes) * 5, n)) for key in ("margins", "difference", "mean")}

    def add(name, block):
        centered = block - block[:len(y)].mean(axis=0)
        x = centered.reshape(len(centered) * 5, -1)
        energy = np.square(x[:n]).sum() / n
        if not np.isfinite(energy) or energy <= 0:
            raise ValueError(f"Degenerate training block for {name}")
        grams[name] += np.dot(x, x[:n].T) / energy

    margins = [sharing.scores(row, len(texts))[0] for _, texts, row in splits]
    for margin in ("binary", "roles"):
        add("margins", np.concatenate([m[margin] for m in margins]))
    for key in ("logits", "roles"):
        block = np.concatenate([states(*split, key) for split in splits], dtype=np.float64)
        add("difference", block[:, :, 0] - block[:, :, 1])
        add("mean", block.mean(axis=2))
        del block

    decisions, verification = {}, {}
    for name, columns in VIEWS.items():
        kernel = sum(grams[k] for k in columns)
        system = kernel[:n] + np.eye(n)
        dual = np.linalg.solve(system, target)
        np.testing.assert_allclose(np.dot(system, dual), target, atol=1e-9, rtol=0)
        scores = np.dot(kernel[n:], dual).reshape(len(notes), 5) + rates
        if not np.isfinite(scores).all():
            raise ValueError("Invalid held-out scores")
        verification[f"dual_{name}"] = dual
        verification[f"score_{name}"] = scores
        decisions[name] = ["".join(map(str, row)) for row in (scores > .5).astype(int)]
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(ROOT / "verify.npz", **verification)
    write(ROOT / "decisions.json", decisions)


def compare(path):
    notes, gold = voices.writing(roles.DATA)
    folder = roles.BENCH / "answers"
    previous, answers = roles.compare(notes, gold, folder)
    if previous != json.loads((roles.BENCH / "comparison.json").read_bytes()):
        raise ValueError("Earlier comparison changed")
    answers["logistic"] = answers.pop("candidate")
    new = json.loads(path.read_bytes())
    if new.keys() != VIEWS.keys():
        raise ValueError("Missing or unexpected state rule")
    local = {}
    for key, rows in {**answers, **new}.items():
        if key in holder.OUTSIDE:
            continue
        if len(rows) != len(notes) or any(len(r) != 5 or set(r) - {"0", "1"} for r in rows):
            raise ValueError(f"Incomplete decisions for {key}")
        local[key] = np.array([list(r) for r in rows]) == "1"
    results, readings, gaps, files, missing = sharing.evaluate(
        gold, local, folder, readers=holder.OUTSIDE, order=roles.ORDER, changes=np.array(list(previous["schedule"])))
    if missing or any(readings[k] != rows for k, rows in answers.items()):
        raise ValueError("Original answers or outside packets differ")
    candidate, binary = results["candidate"], results["binary"]
    leads = {key: gap["simultaneous"][0] > 0 and min(gap["omit_one"]) > 0
             and candidate["pairs"] > results[key]["pairs"] for key, gap in gaps.items()}
    checks = {k: leads[k] for k in ("maximum", "binary", "logistic")}
    checks.update(state=leads["ridge"] and leads["mean"], exact=candidate["exact"] > binary["exact"],
                  micro=candidate["micro"] >= binary["micro"], extra=candidate["extra"] <= binary["extra"],
                  missed=candidate["missed"] <= binary["missed"],
                  shared=candidate["changes"]["S"]["caught"] >= binary["changes"]["S"]["caught"])
    source = dict(plan=digest(PLAN), previous=digest(roles.BENCH / "comparison.json"), decisions=digest(path))
    return dict(source=source, results=results, gaps=gaps, checks=checks, qualified=all(checks.values()),
                change_helped=checks["state"], ahead=[k for k in files if leads[k]]), readings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "compare"))
    parser.add_argument("--decisions", type=Path, default=BENCH / "decisions.json")
    args = parser.parse_args()
    if args.action == "train":
        train()
    else:
        report, answers = compare(args.decisions)
        write(ROOT / "comparison.json", report)
        write(ROOT / "readings.json", answers)
        print(report["checks"], report["qualified"])
