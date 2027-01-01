"""Compare answer-token weighting with the same eight passes over the same writing."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from socialite import signals
from socialite.assets import CACHE, digest, verify
from socialite.context import ContextReader, Encoder, REVISIONS
from training import attribution, directness, projection, tune_signals as tune
from training.additional import load
from training.mean_update import PRIMARY, previous
from training.replay import write
from training.signal_comparison import unmatched
from training.signals import cases, person, score

ROOT = tune.OUTPUT / "fields"
ARMS = ("retain", "fields")
SPLITS = {"dev": projection.DEV, "control": attribution.ORIGINAL}
PASSES = directness.ROOT / "additional/passes"


def records(folder, recipe, seed):
    tag = f"{recipe}-{seed}"
    log = load(folder / tag / "training.json")
    old = load(directness.ROOT / f"directness/{seed}/training.json")
    if (log["recipe"] != recipe or log["seed"] != seed or log["revision"] != REVISIONS["9B"]
            or log["train_sha256"] != digest(tune.DATA / "train.tsv") or log["trainable"] != 139264
            or [r["epoch"] for r in log["epochs"]] != list(range(1, 9))):
        raise ValueError("Changed training recipe or duration")
    if recipe == "retain" and (log["epochs"][:4] != old["epochs"]
                               or (seed == 42 and log != load(PASSES / tag / "training.json"))):
        raise ValueError("The control didn't reproduce the earlier training run")
    return log


def train(encoder, seeds, arms=ARMS):
    rows, rivals = tune.supervision(encoder.tokenizer)
    if (len(rows), len(rivals), sum(len(v[1]) for v in rows.values()), tune.BATCH) != (320, 128, 9618, 8):
        raise ValueError("Changed number of examples, pairs, tokens or updates")
    states = tune.prefix(encoder, rows)
    for seed in seeds:
        for arm in arms:
            folder = ROOT / f"{arm}-{seed}"
            if not (folder / "8.safetensors").exists() or not (folder / "training.json").exists() or len(
                    load(folder / "training.json")["epochs"]) != 8:
                tune.fit(encoder, rows, rivals, states, arm, seed, epochs=8, output=ROOT)
            log = records(ROOT, arm, seed)
            for item in log["epochs"]:
                verify(folder / f"{item['epoch']}.safetensors", item["sha256"])
            print(arm, seed, "eight checked checkpoints", flush=True)


def evaluate(base, seeds, arms=ARMS):
    for seed in seeds:
        for arm in arms:
            records(ROOT, arm, seed)
            view, sha = attribution.checkpoint(base, arm, seed, 8, output=ROOT)
            reader = directness.DirectReader(view, sha)
            for split, path in SPLITS.items():
                target = ROOT / f"{arm}-{seed}/{split}.json"
                if not target.exists():
                    record = attribution.read_dev(reader, path, sha)
                    record.update(evidence_sha256=reader.digest, guard=reader.guard, seed=seed, arm=arm)
                    write(target, record)
                checked(ROOT, arm, seed, split)
                print(arm, seed, split, "checked", flush=True)


def checked(folder, arm, seed, split):
    path = SPLITS[split]
    rows = cases(path)
    record = load(folder / f"{arm}-{seed}/{split}.json")
    answers = record["answers"]
    result = score(rows, answers)
    if (record["adapter_sha256"] != records(folder, arm, seed)["epochs"][-1]["sha256"]
            or record["evidence_sha256"] != load(directness.ROOT / "directness/fit.json")["reader_sha256"]
            or record["guard"] != load(directness.ROOT / "directness/selection.json")["guard"]
            or record["instructions"] != signals.INSTRUCTIONS or record["limit"] != signals.LIMIT
            or record["revision"] != REVISIONS["9B"] or record["seed"] != seed or record["arm"] != arm
            or record["split_sha256"] != digest(path) or result != record["results"]):
        raise ValueError("Changed checkpoint, inputs, evidence or results")
    if arm == "retain" and seed == 42 and answers != load(PASSES / f"42/{split}.json")["answers"]:
        raise ValueError("Could not reproduce prior eight-pass answers")
    wrong_owner = 0
    for key, (_, _, refs) in rows.items():
        for item in answers[key]["signals"]:
            possible = {who for (kind, who), (_, cue) in refs.items()
                        if kind == item["kind"] and signals.mentions(item["evidence"], cue)}
            wrong_owner += int(bool(possible) and person(item["person"]) not in possible)
    return result | dict(wrong_owner=wrong_owner, stated_needs=directness.stated_needs(rows, answers),
                         unmatched=unmatched(result))


def gaps(results, arms=ARMS):
    groups = defaultdict(list)
    for key, (text, _, _) in cases(projection.DEV).items():
        groups[text].append(key)
    hits = {arm: {key: np.array([key not in run["misses"] for run in runs], dtype=int)
                  for keys in groups.values() for key in keys} for arm, runs in results.items()}
    rng = np.random.default_rng(1776)
    samples = np.zeros((10000, 2))
    for size in (1, 2):
        units = [keys for keys in groups.values() if len(keys) == size]
        delta = []
        for keys in units:
            choices = [np.stack([hits[arm][k] for k in keys]) for arm in arms]
            old, new = [(a.sum(axis=0).mean(), a.prod(axis=0).mean() if size == 2 else 0) for a in choices]
            delta.append(np.subtract(new, old))
        indices = rng.integers(len(units), size=(len(samples), len(units)))
        samples += np.asarray(delta)[indices].sum(axis=1)
    return np.quantile(samples / [96, 20], [.025, .975], axis=0).T.tolist()


def compare(folder):
    previous()
    original = load(directness.ROOT / "attribution/dev/original.json")
    base = score(cases(projection.DEV), original["answers"])
    data = {s: {a: [checked(folder, a, seed, s) for seed in PRIMARY] for a in ARMS} for s in SPLITS}
    dev = data["dev"]
    primary = dev["fields"][0]
    checks = dict(
        improves=all(attribution.improves(base, r) for r in dev["fields"]),
        retains=all(attribution.retains_controls(r) for r in data["control"]["fields"]),
        primary=(primary["correct"] >= 80 and primary["both_correct"] >= 17
                 and primary["stated_needs"] >= 17 and primary["unmatched"] <= 10),
    )
    totals = {a: dict(correct=sum(r["correct"] for r in dev[a]), pairs=sum(r["both_correct"] for r in dev[a]),
                      implied=sum(r["items"]["implied"]["matched"] for r in dev[a]),
                      wrong_owner=sum(r["wrong_owner"] for r in dev[a]),
                      abstained=sum(len(r["abstained"]) for r in dev[a])) for a in ARMS}
    after, before = totals["fields"], totals["retain"]
    checks.update(complete=after["correct"] > before["correct"], pairs=after["pairs"] >= before["pairs"],
                  implied=after["implied"] >= before["implied"], owners=after["wrong_owner"] <= before["wrong_owner"],
                  abstentions=after["abstained"] <= before["abstained"])
    intervals = dict(zip(("complete", "pairs"), gaps(dev), strict=True))
    return dict(seeds=list(PRIMARY), panels=data, totals=totals, intervals=intervals, checks=checks,
                qualified=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate", "compare"))
    parser.add_argument("--seeds", type=int, choices=PRIMARY, nargs="+", default=PRIMARY)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.action == "train":
        train(Encoder(args.directory, "9B"), args.seeds)
    elif args.action == "evaluate":
        evaluate(ContextReader(args.directory), args.seeds)
    else:
        report = compare(ROOT)
        write(ROOT / "comparison.json", report)
        print(report["totals"], report["intervals"], report["checks"], report["qualified"])
