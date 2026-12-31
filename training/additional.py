"""Compare new training dialogues with repeating the original data for as many updates."""

import argparse
import json
from pathlib import Path

from socialite.assets import CACHE, digest, verify
from socialite.context import ContextReader, Encoder, REVISIONS
from training import attribution, directness, projection
from training.replay import write
from training.signal_comparison import unmatched
from training.signals import cases, score
from training.tune_signals import BATCH, DATA, OUTPUT, fit, prefix, supervision

ROOT = OUTPUT / "additional"
EPOCHS = {"passes": 8, "writing": 4}


def load(path):
    return json.loads(path.read_bytes())


def corpus(arm):
    first = DATA / "train.tsv"
    if arm == "passes":
        return first
    header, extra = (DATA / "additional.tsv").read_bytes().split(b"\n", 1)
    prior = first.read_bytes()
    if not prior.startswith(header + b"\n"):
        raise ValueError("Different training columns")
    joined = ROOT / "train.tsv"
    content = prior.rstrip(b"\n") + b"\n" + extra
    if not joined.exists():
        joined.parent.mkdir(parents=True, exist_ok=True)
        joined.write_bytes(content)
    if joined.read_bytes() != content:
        raise ValueError("Changed training material")
    return joined


def train(encoder, arm, seeds):
    source = corpus(arm)
    rows, rivals = supervision(encoder.tokenizer, source)
    epochs = EPOCHS[arm]
    if (len(rows), len(rivals)) != ((320, 128) if arm == "passes" else (640, 384)):
        raise ValueError("Missing or extra training contrast")
    budget = dict(
        passages=epochs * len(rows), updates=epochs * len(rows) // BATCH,
        paired_terms=epochs * len(rivals), targets=epochs * sum(len(tokens) for _, tokens in rows.values()),
        contexts=epochs * sum(bool(line.split("\t")[1]) for line in source.read_text().splitlines()[1:]),
    )
    if budget["updates"] != 320 or budget["passages"] != 2560:
        raise ValueError("Changed training budget")
    print(arm, budget, flush=True)
    states = prefix(encoder, rows)
    for seed in seeds:
        out = ROOT / arm
        fit(encoder, rows, rivals, states, "retain", seed, epochs, source=source, output=out)
        run = out / f"retain-{seed}"
        log = load(run / "training.json")
        old = load(OUTPUT / f"retain-{seed}/training.json")
        if log | {"train_sha256": old["train_sha256"], "epochs": old["epochs"]} != old:
            raise ValueError("Unmatched training setup")
        if arm == "passes" and log["epochs"][:4] != old["epochs"]:
            raise ValueError("Control did not reproduce the first four epochs")
        if log["train_sha256"] != digest(source) or len(log["epochs"]) != epochs:
            raise ValueError("Wrong training source or duration")
        for n, entry in enumerate(log["epochs"], 1):
            verify(run / f"{n}.safetensors", entry["sha256"])
        write(run / "budget.json", budget)


def evaluate(base, arm, seed):
    out = ROOT / arm
    view, sha = attribution.checkpoint(base, "retain", seed, EPOCHS[arm], source=corpus(arm), output=out)
    reader = directness.DirectReader(view, sha)
    if (reader.guard != load(directness.DIRECT / "selection.json")["guard"]
            or reader.digest != load(directness.ROOT / "directness/fit.json")["reader_sha256"]):
        raise ValueError("Different evidence checks")
    for split, path in [("dev", projection.DEV), ("control", attribution.ORIGINAL)]:
        record = attribution.read_dev(reader, path, sha)
        record.update(arm=arm, seed=seed, evidence_sha256=reader.digest, guard=reader.guard)
        write(out / str(seed) / f"{split}.json", record)
        result = record["results"]
        print(arm, seed, split, result["correct"], result["both_correct"], result["items"]["implied"]["matched"])


def counts(arm, seed):
    earlier = arm == "earlier"
    out = directness.ROOT / "directness" if earlier else ROOT / arm
    if not earlier:
        log = load(out / f"retain-{seed}/training.json")
        if (log["seed"] != seed or log["recipe"] != "retain" or log["train_sha256"] != digest(corpus(arm))
                or log["revision"] != REVISIONS["9B"] or len(log["epochs"]) != EPOCHS[arm]):
            raise ValueError("Unexpected training log")
    for split, path in [("dev", projection.DEV), ("control", attribution.ORIGINAL)]:
        record = load(out / str(seed) / f"{split}.json")
        rows = cases(path)
        if (record["seed"] != seed or record["split_sha256"] != digest(path)
                or record["revision"] != REVISIONS["9B"] or record["results"] != score(rows, record["answers"])
                or record["evidence_sha256"] != load(directness.ROOT / "directness/fit.json")["reader_sha256"]
                or record["guard"] != load(directness.ROOT / "directness/selection.json")["guard"]):
            raise ValueError("Changed development records")
        if not earlier and (record["arm"] != arm or record["adapter_sha256"] != log["epochs"][-1]["sha256"]):
            raise ValueError("Wrong comparison reader")
        if split == "dev":
            r = record["results"]
            needs = directness.stated_needs(rows, record["answers"])
    control = record["results"]
    original = load(directness.ROOT / "attribution/dev/original.json")["results"]
    return dict(
        complete=r["correct"], pairs=r["both_correct"], multiple=r["multiple_correct"], empty=r["empty_correct"],
        implied=r["items"]["implied"]["matched"], stated_needs=needs, unmatched=unmatched(r),
        abstentions=len(r["abstained"]), items=r["items"], misses=r["misses"], controls=control["correct"],
        improves=attribution.improves(original, r), retains=attribution.retains_controls(control),
    )


def select(seeds):
    results = {}
    checks = {}
    axes = ("complete", "pairs", "implied")
    for seed in seeds:
        records = {name: counts(name, seed) for name in ("earlier", *EPOCHS)}
        new = records["writing"]
        old = records["passes"]
        for name in ("earlier", "passes"):
            misses = set(records[name]["misses"])
            records[name]["fixes"] = sorted(misses - set(new["misses"]))
            records[name]["losses"] = sorted(set(new["misses"]) - misses)
        checks[str(seed)] = new["improves"] and new["retains"] and new["implied"] >= 14
        if seed == 42:
            checks.update(
                primary=(new["complete"] >= 80 and new["pairs"] >= 17 and new["stated_needs"] >= 17
                         and new["unmatched"] <= 10),
                matched=all(new[x] >= old[x] for x in axes) and any(new[x] > old[x] for x in axes),
            )
        results[str(seed)] = records
    if len(seeds) == 3:
        for name in ("earlier", "passes"):
            for axis in axes:
                difference = sum(row["writing"][axis] - row[name][axis] for row in results.values())
                checks[f"{name}-{axis}"] = difference >= (0 if axis == "implied" else 1)
    print(checks, flush=True)
    result = dict(checks=checks, results=results, qualifies=all(checks.values()))
    write(ROOT / ("primary.json" if len(seeds)==1 else "selection.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate", "select"))
    parser.add_argument("--arm", choices=tuple(EPOCHS))
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.repeat and not select((42,))["qualifies"]:
        parser.error("Primary candidate did not qualify")
    seeds = (43, 44) if args.repeat else (42,)
    if args.action == "select":
        select((42,43,44) if args.repeat else (42,))
    elif not args.arm:
        parser.error("Choose --arm passes or writing")
    elif args.action == "train":
        train(Encoder(args.directory, "9B"), args.arm, seeds)
    else:
        reader = ContextReader(args.directory)
        for seed in seeds:
            evaluate(reader, args.arm, seed)
