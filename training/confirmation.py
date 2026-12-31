"""Can one decoder's yes/no answer complement its hidden state?"""

import argparse
from functools import cache
import json
from pathlib import Path

import numpy as np

from socialite import evidence, query
from socialite.assets import CACHE, digest
from socialite.context import Encoder, REVISIONS
from training import ownership
from training.replay import write

ROOT = ownership.ROOT / "confirmation"
INSTRUCTION = ownership.SUPPORT + " Answer Yes or No."
VIEWS = {"hidden": slice(None, -1), "answer": slice(-1, None), "both": slice(None)}


def question(text, previous, item):
    return evidence.question(text, previous, item).replace(evidence.BASIS, INSTRUCTION, 1)


def read(encoder, prompt, check=False):
    state, (yes, no) = query.features(encoder, prompt, ("Yes", "No"), check=check)
    return np.append(state, yes - no)


def train(encoder):
    rows = ownership.examples()
    states = []
    for i, (_, text, previous, item, _) in enumerate(rows):
        states.append(read(encoder, question(text, previous, item), check=i % 64 == 0))
        if len(states) % 64 == 0:
            print(len(states), "of", len(rows), flush=True)
    x = np.stack(states)
    ROOT.mkdir(parents=True, exist_ok=True)
    weights, studies = {}, {}
    for view, columns in VIEWS.items():
        groups = {"hidden": (4096,), "answer": (1,), "both": (4096, 1)}[view]
        (w, b), summary = ownership.fit(rows, x[:, columns].copy(), groups=groups, penalty_width=4096)
        weights[view], weights[view + "_bias"] = w, b
        held = np.asarray(summary["held"])[:444].reshape(-1, 2)
        writers = np.array([k[:-2] for k, *_ in rows[:444:2]])
        per_writer = {}
        for name, boundary in summary["boundaries"].items():
            pairs = held[writers == name]
            per_writer[name] = ownership.counts(pairs, pairs > boundary)
        errors = [s["false_accepts"] for s in per_writer.values()]
        studies[view] = dict(**summary, writers=per_writer, worst=max(errors), affected=sum(v > 0 for v in errors))
        print(view, summary["total"], "unchanged", summary["fixed_accepted"], "worst", max(errors), flush=True)
    np.savez(ROOT / "weights.npz", **weights)
    original = json.loads((ownership.ROOT / "fit.json").read_bytes())
    if (original["sources"] != [digest(p) for p in ownership.FILES] or original["revision"] != REVISIONS["9B"]
            or original["layer"] != evidence.LAYER or original["instruction"] != ownership.SUPPORT):
        raise ValueError("The original support method changed")
    old = original["studies"]["support"]
    baseline = old["total"]
    turns = original["studies"]["turns"]["total"]
    combined = studies["both"]
    a = combined["total"]
    controls = [studies[v]["total"] for v in ("hidden", "answer")]
    checks = dict(rank=a["rank"] >= 0.8 and a["rank"] > turns["rank"],
                  owner=combined["groups"]["owner"]["rank"] > 0.5,
                  separated=a["separated"] > turns["separated"],
                  rejection=10 * a["false_accepts"] <= a["pairs"], coverage=2 * a["accepted"] >= a["pairs"],
                  accepts_more=a["accepted"] > baseline["accepted"], separates_more=a["separated"] > baseline["separated"],
                  no_more_false=a["false_accepts"] <= baseline["false_accepts"],
                  unchanged=combined["fixed_accepted"] >= old["fixed_accepted"],
                  adds_value=a["separated"] > max(c["separated"] for c in controls),
                  matched_errors=a["false_accepts"] <= min(c["false_accepts"] for c in controls))
    references = {"support": old, "hidden": studies["hidden"], "answer": studies["answer"]}
    gaps = {name: ownership.intervals(rows, study, combined) for name, study in references.items()}
    write(ROOT / "fit.json", dict(revision=REVISIONS["9B"], instruction=INSTRUCTION, layer=evidence.LAYER,
                                  sources=original["sources"], control=digest(ownership.ROOT / "fit.json"),
                                  weights=digest(ROOT / "weights.npz"), studies=studies, differences=gaps,
                                  checks=checks, qualifies=all(checks.values())))
    print("Training checks", checks)


def compare(encoder):
    report = json.loads((ROOT / "fit.json").read_bytes())
    if (report["sources"] != [digest(p) for p in ownership.FILES] or report["revision"] != REVISIONS["9B"]
            or report["layer"] != evidence.LAYER or report["instruction"] != INSTRUCTION
            or report["weights"] != digest(ROOT / "weights.npz")
            or report["control"] != digest(ownership.ROOT / "fit.json")):
        raise ValueError("The support reader changed")
    with np.load(ROOT / "weights.npz", allow_pickle=False) as store:
        weights = dict(store)

    @cache
    def encode(prompt):
        return read(encoder, prompt, check=True)

    def margin(text, previous, item, view):
        features = encode(question(text, previous, item))[VIEWS[view]]
        return float(np.dot(features, weights[view]) + weights[view + "_bias"])

    ownership.evaluate(ROOT, report, tuple(VIEWS), "both", margin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    (train if args.stage == "train" else compare)(Encoder(args.directory, "9B"))
