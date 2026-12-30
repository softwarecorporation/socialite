"""Choose a shared text decoder and two readouts on the six development splits only."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from socialite.assets import CACHE
from socialite.context import REVISIONS
from training.readout import comparisons, development, fit, matrix
from training.represent import DEV, FIRST_FORMS, STATES, TRAIN, input_digests

LAYERS = (16, 20, 24, 27, 30, 32)
BASE = dict(regularization=0.02, balance=0.45, dropout=0.2, joint=0, cross=0)


def quality(task, result):
    panels = [result[name] for name in DEV[task]]
    loss = mean(p["log_loss"] for p in panels)
    a, b, c = panels
    grid = c["crossed_all_four"] / c["crossed_scenarios"]
    if task == "intent":
        accuracy = mean((p["correct"] - p["false_literal"]) / p["rows"] for p in panels)
        switches = mean(p["switch_both"] / p["switch_pairs"] for p in panels)
        return (accuracy + 0.4 * switches + 0.1 * grid - 0.1 * loss) / 1.5
    # All three binary development panels contain equal numbers of serious and playful replies.
    ordinary, history, crossed = (p["correct"] / p["rows"] for p in panels)
    pairs = b["switch_both"] / b["switch_pairs"]
    return (ordinary + 0.35 * (history + crossed) + 0.15 * (pairs + grid) - 0.15 * loss) / 2


def trial(directory, size, form, layers, loss, *, pilot=False, control=False):
    task = FIRST_FORMS[form]
    splits = TRAIN[task]
    if pilot and task == "intent":
        splits = ("pilot",)
    if control:
        # Separate the new supervision from the choice of representation.
        splits = ("train", "supplement", "crossed", "alternatives", "play") if task == "intent" else splits[:-1]
    train, rows = matrix(directory, size, form, layers, splits)
    dev, validation = matrix(directory, size, form, layers, DEV[task])
    relative = comparisons(directory, size, form, layers) if loss.get("ranking") else {}
    scores = []
    for seed in ([42] if pilot else [42, 43, 44]):
        _, temperature, probs = fit(task, train, rows, dev, validation, seed, relative=relative, **loss)
        result = development(task, probs, temperature)
        scores.append(dict(seed=seed, score=quality(task, result), **result))
    average = mean(x["score"] for x in scores)
    print(size, form, layers, len(rows), loss, round(average, 5), flush=True)
    return dict(spec=dict(form=form, layers=layers, loss=loss), training_rows=len(rows), fits=scores, mean=average)


def screen(directory):
    sizes = {}
    for size in REVISIONS:
        tasks = {}
        for task in DEV:
            trials = [trial(directory, size, form, [layer], dict(BASE, dropout=0), pilot=True)
                      for form in FIRST_FORMS if FIRST_FORMS[form] == task for layer in LAYERS]
            tasks[task] = sorted(trials, key=lambda t: -t["mean"])
        sizes[size] = {"mean": mean(r[0]["mean"] for r in tasks.values()), **tasks}
    # Prefer the smaller download unless the larger model gains more than one point.
    size = "9B" if sizes["9B"]["mean"] > sizes["4B"]["mean"] + 0.01 else "4B"
    selected = {"size": size}
    for task in DEV:
        ranked = sizes[size][task]
        form = ranked[0]["spec"]["form"]
        layers = [r["spec"]["layers"][0] for r in ranked if r["spec"]["form"] == form][:2]
        selected[task] = dict(form=form, layers=layers)
    return dict(sizes=sizes, selected=selected)


def tune(directory, selected):
    size = selected["size"]
    recipe = {"size": size}
    trials, controls = {}, {}
    for task in DEV:
        form = selected[task]["form"]
        layers = selected[task]["layers"]
        candidates = [trial(directory, size, form, choice, BASE) for choice in ([layers[0]], [layers[1]], layers)]
        chosen = max(candidates, key=lambda t: t["mean"])["spec"]["layers"]
        for change in (dict(regularization=0.06), dict(balance=0), dict(joint=0.3), dict(cross=0.3)):
            candidates.append(trial(directory, size, form, chosen, {**BASE, **change}))
        if task == "intent":
            loss = max(candidates, key=lambda t: t["mean"])["spec"]["loss"]
            candidates.append(trial(directory, size, form, chosen, dict(loss, ranking=0.15)))
        trials[task] = candidates
        recipe[task] = max(candidates, key=lambda t: t["mean"])["spec"]
        controls[task] = trial(directory, size, **recipe[task], control=True)
    return dict(trials=trials, controls=controls, recipe=recipe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "tune"))
    parser.add_argument("--states", type=Path, default=STATES)
    parser.add_argument("--out", type=Path, default=CACHE / "selection")
    args = parser.parse_args()
    torch.set_num_threads(2)
    sources = input_digests()
    if args.stage == "screen":
        result = screen(args.states)
    else:
        previous = json.loads((args.out / "screen.json").read_text())
        if previous["inputs_sha256"] != sources:
            raise ValueError("The input files changed since screening")
        result = tune(args.states, previous["selected"])
    if sources != input_digests():
        raise ValueError("The input files changed during selection")
    result["inputs_sha256"] = sources
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.stage}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if "recipe" in result:
        (args.out / "recipe.json").write_text(json.dumps(result["recipe"], indent=2) + "\n")
