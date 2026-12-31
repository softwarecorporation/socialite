"""Select a signal adapter on new development writing and the original controls."""

import argparse
import json
from copy import copy
from pathlib import Path

from socialite import signals
from socialite.assets import CACHE, digest, verify
from socialite.context import ContextReader, REVISIONS
from training.replay import write
from training.signal_comparison import unmatched
from training.signals import cases, score
from training.tune_signals import DATA, OUTPUT, RECIPES, RETENTION

ORIGINAL = Path("data/signals/dev.tsv")
CHECKPOINTS = (2, 4)


def checkpoint(base, recipe, seed, epoch, *, source=DATA / "train.tsv", output=OUTPUT):
    import mlx.core as mx
    from socialite.signal_adapter import adapt, install

    folder = output / f"{recipe}-{seed}"
    log = json.loads((folder / "training.json").read_text())
    if (log["recipe"] != recipe or log["seed"] != seed or log["revision"] != REVISIONS["9B"]
            or log["train_sha256"] != digest(source)):
        raise ValueError("Training inputs changed")
    entry = log["epochs"][epoch - 1]
    path = verify(folder / f"{epoch}.safetensors", entry["sha256"])
    reader = copy(base)
    reader.encoder, adapter = adapt(base.encoder, wide=recipe == "wide")
    install(adapter, mx.load(str(path)))
    return reader, entry["sha256"]


def read_dev(reader, path, adapter_sha):
    rows = cases(path)
    answers = {}
    for key, (text, previous, _) in rows.items():
        answers[key] = reader.signals(text, previous)
        if len(answers) % 16 == 0:
            print(len(answers), "of", len(rows), flush=True)
    return dict(revision=REVISIONS["9B"], adapter_sha256=adapter_sha, split_sha256=digest(path),
                instructions=signals.INSTRUCTIONS, limit=signals.LIMIT, results=score(rows, answers), answers=answers)


def improves(base, trial):
    return (trial["correct"] >= base["correct"] + 8
            and trial["both_correct"] >= max(8, base["both_correct"] + 3)
            and trial["multiple_correct"] >= base["multiple_correct"] - 1
            and trial["empty_correct"] >= base["empty_correct"]
            and trial["items"]["implied"]["matched"] >= base["items"]["implied"]["matched"]
            and all(trial["items"][k]["matched"] >= base["items"][k]["matched"] - 1 for k in signals.KINDS)
            and unmatched(trial) <= unmatched(base)
            and len(trial["abstained"]) <= len(base["abstained"]) + 2)


def retains_controls(result):
    return (set(result["misses"]).isdisjoint({"note01", "note02", "note03", "note04"})
            and result["correct"] >= 24 and result["empty_correct"] >= 7
            and result["multiple_correct"] >= 8 and result["both_correct"] >= 2
            and result["items"]["implied"]["matched"] >= 4
            and all(result["items"][k]["matched"] >= 6 for k in signals.KINDS))


def choose(base, trials, controls):
    ranks = {}
    for name, trial in trials.items():
        if improves(base, trial) and retains_controls(controls[name]):
            ranks[name] = (trial["correct"], trial["both_correct"], -unmatched(trial), controls[name]["correct"])
    return max(ranks, key=ranks.get, default=None)


def replay(directory, recipes=RECIPES):
    def verified(tag, split, adapter_sha):
        record = json.loads((directory / split / f"{tag}.json").read_text())
        path = ORIGINAL if split == "controls" else DATA / "dev.tsv"
        if (record["split_sha256"] != digest(path) or record["adapter_sha256"] != adapter_sha
                or record["revision"] != REVISIONS["9B"] or record["instructions"] != signals.INSTRUCTIONS
                or record["limit"] != signals.LIMIT or score(cases(path), record["answers"]) != record["results"]):
            raise ValueError(f"Mismatched reading: {split}/{tag}")
        return record["results"]

    baseline = verified("original", "dev", None)
    trials, controls = {}, {}
    for recipe in recipes:
        training = json.loads((directory / f"{recipe}-42/training.json").read_text())
        if (training["recipe"] != recipe or training["seed"] != 42 or training["revision"] != REVISIONS["9B"]
                or training["train_sha256"] != digest(DATA / "train.tsv")):
            raise ValueError(f"Inconsistent {recipe} training record")
        for epoch in CHECKPOINTS:
            tag = f"{recipe}-42-{epoch}"
            sha = training["epochs"][epoch - 1]["sha256"]
            trials[tag] = verified(tag, "dev", sha)
            if improves(baseline, trials[tag]):
                controls[tag] = verified(tag, "controls", sha)
    return dict(original=baseline, trials=trials, controls=controls, selected=choose(baseline, trials, controls))


def evaluate(base, name, seed, epoch):
    if name == "original":
        reader, sha, tag = base, None, "original"
    else:
        reader, sha = checkpoint(base, name, seed, epoch)
        tag = f"{name}-{seed}-{epoch}"
    result = read_dev(reader, DATA / "dev.tsv", sha)
    write(OUTPUT / "dev" / f"{tag}.json", result)
    print(tag, result["results"], flush=True)
    if name != "original":
        original = json.loads((OUTPUT / "dev/original.json").read_text())
        if improves(original["results"], result["results"]):
            controls = read_dev(reader, ORIGINAL, sha)
            write(OUTPUT / "controls" / f"{tag}.json", controls)
            print(tag, "original controls", retains_controls(controls["results"]), controls["results"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("original", *RECIPES, *RETENTION, "select", "retention"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--epochs", type=int, choices=CHECKPOINTS, nargs="+", default=CHECKPOINTS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.name in ("select", "retention"):
        original = args.name == "select"
        result = replay(OUTPUT, RECIPES if original else RETENTION)
        write(OUTPUT / ("selection.json" if original else "retention.json"), result)
        print("Selected:", result["selected"])
    else:
        base = ContextReader(args.directory)
        for epoch in ([None] if args.name == "original" else args.epochs):
            evaluate(base, args.name, args.seed, epoch)
