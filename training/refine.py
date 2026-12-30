"""Choose a call classifier on development cases and a writer holdout, then refit five seeds."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from socialite.assets import CACHE, digest
from socialite.context import probabilities
from training.data import groups, load
from training.readout import development, fit, matrix, summarize
from training.replay import BENCH, FOLLOWUP, frozen, write
from training.represent import CALL_FORMS, DEV, STATES, TRAIN, grounding_digests, replication_digests
from training.select import LAYERS, quality


def trial(directory, spec, seeds):
    form, layers, loss = spec["form"], spec["layers"], spec["loss"]
    train, rows = matrix(directory, "9B", form, layers, TRAIN["call"])
    dev, validation = matrix(directory, "9B", form, layers, DEV["call"])
    omitted = load("contrast/conversations")
    cut = len(rows) - len(omitted)
    if rows[cut:] != omitted or (cut, len(omitted)) != (1067, 358):
        raise ValueError("The writer holdout must be the last 358 training calls")
    playful = sum(row.intent != "literal" for row in omitted)
    grids = [g for g in groups(validation) if len(g) == 4]
    fits = []
    for seed in seeds:
        _, temp, scores = fit("call", train, rows, dev, validation, seed, **loss)
        stats = development("call", scores, temp)
        dev_score = quality("call", stats)
        constant = int((np.ptp(scores.argmax(1)[grids], axis=1) == 0).sum())
        reduced, temp, _ = fit("call", train[:cut], rows[:cut], dev, validation, seed, **loss)
        unseen = summarize("call", omitted, probabilities(train[cut:].numpy(), reduced, "call"))
        balance = (unseen["jokes_caught"] / playful + unseen["serious_correct"] / (len(omitted) - playful)) / 2
        transfer = balance - 0.1 * unseen["log_loss"]
        fits.append(dict(seed=seed, score=0.65 * dev_score + 0.35 * transfer, development=stats, constant_grids=constant,
                         omitted=dict(**unseen, temperature=temp, balanced=balance)))
    average = mean(r["score"] for r in fits)
    print(form, layers, loss, round(average, 5), flush=True)
    return dict(spec=spec, fits=fits, mean=average)


def screen(directory, original):
    return [trial(directory, dict(form=name, layers=[n], loss=original["loss"]), [42])
            for name in ("match", "judge", *CALL_FORMS, "caption") for n in LAYERS]


def tune(directory, original, screened):
    # Preserve insertion order for exact ties, including the first 9B decision.
    trials = []

    def compare(spec):
        for run in trials:
            if run["spec"] == spec:
                return run
        run = trial(directory, spec, [42, 43, 44])
        trials.append(run)
        return run

    def best(runs):
        return max(runs, key=lambda r: r["mean"])

    def optimize(spec):
        changes = ({"regularization": 0.02}, {"regularization": 0.2}, {"regularization": 0.6},
                   {"cross": 0.3}, {"interaction": 0.3}, {"interaction": 1.0})
        return best([compare(spec), *(compare(dict(spec, loss={**spec["loss"], **change})) for change in changes)])

    ranked = {}
    for run in sorted(screened, key=lambda r: -r["mean"]):
        spec = run["spec"]
        ranked.setdefault(spec["form"], []).append(spec["layers"][0])
    compare(original)
    finalists = []
    for name in ("match", "judge", *CALL_FORMS):
        for layer in ranked[name][:2]:
            finalists.append(compare(dict(original, form=name, layers=[layer])))
    finalists.sort(key=lambda r: -r["mean"])
    first = finalists[0]["spec"]
    second = next(r["spec"] for r in finalists if r["spec"]["form"] != first["form"])
    for spec in (first, second):
        compare(dict(spec, layers=ranked[spec["form"]][:2]))
    chosen = optimize(best(trials)["spec"])
    pair = dict(original, form=[first["form"], second["form"]], layers=first["layers"] + second["layers"])
    paired = optimize(pair)
    if paired["mean"] >= chosen["mean"] + 0.01:
        chosen = paired
    a, b = ranked["caption"][:2]
    caption = best(compare(dict(original, form="caption", layers=layers)) for layers in ([a], [b], [a, b]))
    grounded = optimize(caption["spec"])
    mixed = optimize(dict(original, form=["caption", first["form"]], layers=[a, *first["layers"]]))
    if mixed["mean"] >= grounded["mean"] + 0.01:
        grounded = mixed
    if grounded["mean"] >= chosen["mean"] + 0.02:
        chosen = grounded
    return dict(trials=trials, selected=chosen["spec"], score=chosen["mean"])


def ground(directory):
    history = json.loads((FOLLOWUP / "tune.json").read_text())
    if history["inputs_sha256"] != replication_digests():
        raise ValueError("The caption comparison used different inputs")
    caption = max((t for t in history["trials"] if t["spec"]["form"] == "caption"), key=lambda t: t["mean"])

    def compare(layers, form="consequence"):
        return trial(directory, dict(form=form, layers=layers, loss=caption["spec"]["loss"]), [42, 43, 44])

    blocks = [compare([n]) for n in LAYERS]
    ranked = sorted(blocks, key=lambda t: -t["mean"])
    top = [t["spec"]["layers"][0] for t in ranked[:2]]
    single = [caption, *blocks, compare(top)]
    pairs = [compare([top[0], 27], ["consequence", name]) for name in ("examples", "evidence")]
    winner = max(single, key=lambda t: t["mean"])
    pair = max(pairs, key=lambda t: t["mean"])
    if pair["mean"] >= winner["mean"] + 0.01:
        winner = pair
    return dict(trials=single + pairs, selected=winner["spec"], score=winner["mean"])


def package(directory, out, selection, spec):
    # Only the call head changes. Copy the original intent weights for each matching seed.
    form, layers = spec["form"], spec["layers"]
    train, rows = matrix(directory, "9B", form, layers, TRAIN["call"])
    dev, validation = matrix(directory, "9B", form, layers, DEV["call"])
    hashes = {name: hashlib.sha256(x.numpy().astype("<f4", copy=False)).hexdigest()
              for name, x in (("train", train), ("dev", dev))}
    record = dict(selection, recipe=dict(selection["recipe"], call=spec), fits=[],
                  state_sha256=dict(selection["state_sha256"], call=hashes))
    for run, (seed, (_, weights)) in zip(selection["fits"], frozen().items(), strict=True):
        params, temp, scores = fit("call", train, rows, dev, validation, seed, **spec["loss"])
        weights.update(params, call_form=form, call_layers=layers)
        path = out / f"context-{seed}.npz"
        np.savez(path, **weights)
        record["fits"].append(dict(run, call=development("call", scores, temp), reader_sha256=digest(path)))
        print(seed, record["fits"][-1]["reader_sha256"], flush=True)
    return record


def judge_control(directory, out, loss):
    # Keep one fixed screen fit to compare with Qwen's native J/S decision.
    # It does not participate in choosing the release or in live inference.
    judge = dict(form="judge", layers=[32], loss=loss)
    train, rows = matrix(directory, "9B", judge["form"], judge["layers"], TRAIN["call"])
    dev, validation = matrix(directory, "9B", judge["form"], judge["layers"], DEV["call"])
    params, temp, scores = fit("call", train, rows, dev, validation, 42, **judge["loss"])
    path = out / "judge-42.npz"
    np.savez(path, **params)
    return dict(spec=judge, seed=42, development=development("call", scores, temp), sha256=digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "tune", "fit", "ground"))
    parser.add_argument("--states", type=Path, default=STATES)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = args.out or CACHE / ("grounded" if args.stage == "ground" else "refined")
    out.mkdir(parents=True, exist_ok=True)
    digests = grounding_digests if args.stage == "ground" else replication_digests
    sources = digests()
    selection = json.loads((BENCH / "selection.json").read_text())
    original = selection["recipe"]["call"]
    if args.stage == "screen":
        record = dict(trials=screen(args.states, original))
    elif args.stage == "ground":
        record = ground(args.states)
        record.update(package(args.states, out, selection, record["selected"]))
    else:
        previous = "screen" if args.stage == "tune" else "tune"
        history = json.loads((out / f"{previous}.json").read_text())
        if history["inputs_sha256"] != sources:
            raise ValueError("The replication inputs changed between stages")
        if args.stage == "tune":
            record = tune(args.states, original, history["trials"])
        else:
            record = package(args.states, out, selection, history["selected"])
            record["judge"] = judge_control(args.states, out, original["loss"])
    if sources != digests():
        raise ValueError("The replication inputs changed during fitting")
    write(out / f"{args.stage}.json", dict(record, inputs_sha256=sources))
