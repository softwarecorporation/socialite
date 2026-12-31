"""Separate the decision to keep a claim from the decision that its words are explicit."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from socialite import evidence, signals
from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder, REVISIONS
from training import attribution, interactions
from training.replay import write
from training.signals import cases, score
from training.tune_signals import DATA, OUTPUT

TRIALS = ("passage", "basis", "both")
FOLDER = OUTPUT / "components"
TRAIN = DATA / "train.tsv"
CONTROL = Path("benchmarks/signals/dev.json")


def questions():
    groups = {"passage": [], "basis": []}
    with TRAIN.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            writer = row["id"][:-2]
            text, previous = row["text"], row["previous"]
            answer = signals.parse(row["answer"], text, previous)
            if answer["status"] != "ok":
                raise ValueError(f"Invalid supervision: {row['id']}")
            items = answer["signals"]
            groups["passage"].append((writer, evidence.question(text, previous), not items))
            for item in items:
                groups["basis"].append((writer, evidence.question(text, previous, item), item["basis"] == "stated"))
    return groups


def boundary(task, scores, positive):
    if task == "passage":
        return max(0.0, float(scores[~positive].max()))
    # A score equal to the cutoff stays implied. A tie in recall favors the larger cutoff.
    choices = np.unique(scores)
    decisions = scores[:, None] > choices
    direct = decisions[positive].mean(0)
    implied = (~decisions[~positive]).mean(0)
    best = max((direct[i] + implied[i], value) for i, value in enumerate(choices) if implied[i] >= 0.95)
    return float(best[1])


def train(task, writers, states, positive):
    rows, width = states.shape
    if len(np.unique(writers)) != 8 or rows != len(positive) or not np.isfinite(states).all():
        raise ValueError("Expected complete training data from eight writers")
    held = np.full(rows, np.nan)
    for writer in [*np.unique(writers), None]:
        keep = writers != writer if writer is not None else np.ones(rows, dtype=bool)
        gram = interactions.gram(states, keep)
        alpha, bias, _ = interactions.fit(gram[keep], positive[keep].astype(int), width)
        values = gram.dot(alpha) + bias
        if writer is not None:
            held[~keep] = values[~keep]
    if not np.isfinite(held).all():
        raise ValueError("Not every writer received a held-out prediction")
    cut = boundary(task, held, positive)
    x = states.astype(np.float64)
    scale = np.maximum(x.std(0, ddof=1), 1e-7) * np.sqrt(width)
    weight = ((x - x.mean(0)) / scale).T.dot(alpha) / scale
    offset = bias - x.mean(0).dot(weight) - cut
    np.testing.assert_allclose(x.dot(weight) + offset, values - cut, rtol=0, atol=1e-8)
    report = dict(rows=rows, positive=int(positive.sum()), cutoff=cut, held_out=held.tolist(),
                  true_positive=int((held[positive] > cut).sum()), false_positive=int((held[~positive] > cut).sum()))
    return weight, offset, report


def fit(encoder):
    panels = {}
    weights = dict(revision=REVISIONS["9B"], train_sha256=digest(TRAIN), layer=evidence.LAYER)
    for task, group in questions().items():
        writers, prompts, targets = zip(*group)
        states = np.stack([encoder.encode([p], [evidence.LAYER])[0] for p in prompts])
        weight, offset, result = train(task, np.array(writers), states, np.array(targets))
        weights[task] = weight
        weights[f"{task}_bias"] = offset
        panels[task] = result
        print(task, {k: v for k, v in result.items() if k != "held_out"}, flush=True)
    FOLDER.mkdir(exist_ok=True, parents=True)
    path = FOLDER / "evidence.npz"
    np.savez(path, **weights)
    write(FOLDER / "fit.json", dict(revision=REVISIONS["9B"], train_sha256=digest(TRAIN),
                                   reader_sha256=digest(path), layer=evidence.LAYER, panels=panels))


def revise(rows, answers, margins, policy):
    keys = {key for key, answer in answers.items() if answer["signals"]}
    if margins.keys() != keys or any(len(margins[k]) != len(answers[k]["signals"]) + 1
                                     or not np.isfinite(margins[k]).all() for k in keys):
        raise ValueError("Missing or invalid evidence margins")
    revised = {k: evidence.apply(answer, margins.get(k), policy) for k, answer in answers.items()}
    return score(rows, revised)


def compare(encoder, record, path, policies, weights):
    rows = cases(path)
    baseline = json.loads(record.read_text())
    answers = baseline["answers"]
    if (baseline["revision"] != REVISIONS["9B"] or baseline["split_sha256"] != digest(path)
            or baseline["results"] != score(rows, answers) or baseline["instructions"] != signals.INSTRUCTIONS):
        raise ValueError("Changed baseline")
    margins = {key: evidence.margins(encoder, weights, text, previous, answers[key]["signals"])
               for key, (text, previous, _) in rows.items() if answers[key]["signals"]}
    trials = {p: revise(rows, answers, margins, p) for p in policies}
    return dict(original_sha256=digest(record), margins=margins, results=trials)


def evaluate(encoder):
    original = OUTPUT / "dev/original.json"
    base = json.loads(original.read_text())["results"]
    fit_record = json.loads((FOLDER / "fit.json").read_text())
    path = verify(FOLDER / "evidence.npz", fit_record["reader_sha256"])
    with np.load(path, allow_pickle=False) as fitted:
        weights = dict(fitted)
    if (str(weights["revision"]) != REVISIONS["9B"] or str(weights["train_sha256"]) != digest(TRAIN)
            or int(weights["layer"]) != evidence.LAYER):
        raise ValueError("Changed training inputs")
    trial = compare(encoder, original, DATA / "dev.tsv", TRIALS, weights)
    qualified = [k for k, result in trial["results"].items() if attribution.improves(base, result)]
    controls = compare(encoder, CONTROL, attribution.ORIGINAL, qualified, weights) if qualified else None
    selected = attribution.choose(base, trial["results"], controls["results"] if controls else {})
    write(FOLDER / "selection.json", dict(reader_sha256=digest(path), development=trial,
                                         controls=controls, selected=selected))
    for k, result in trial["results"].items():
        print(k, result["correct"], result["both_correct"], result["items"]["implied"], flush=True)
    print("Selected:", selected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "evaluate"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    (fit if args.action == "fit" else evaluate)(Encoder(args.directory, "9B"))
