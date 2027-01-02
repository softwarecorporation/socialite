"""Compare coupled answer margins with independent ones in the same minibatches."""

import argparse
from pathlib import Path

from socialite.assets import CACHE
from socialite.context import ContextReader, Encoder
from training import attribution, directness, fields, projection
from training.additional import load
from training.mean_update import PRIMARY
from training.replay import write
from training.signals import cases, score

ARMS = ("together", "hard")
CONTROLS = ("retain", "together")


def compare(folder):
    original = load(directness.ROOT / "attribution/dev/original.json")
    base = score(cases(projection.DEV), original["answers"])
    arms = ("retain", *ARMS)
    data = {s: {a: [fields.checked(folder, a, seed, s) for seed in PRIMARY] for a in arms} for s in fields.SPLITS}
    dev = data["dev"]
    primary = dev["hard"][0]
    checks = dict(
        improves=all(attribution.improves(base, r) for r in dev["hard"]),
        retains=all(attribution.retains_controls(r) for r in data["control"]["hard"]),
        primary=(primary["correct"] >= 80 and primary["both_correct"] >= 17
                 and primary["stated_needs"] >= 17 and primary["unmatched"] <= 10),
    )
    totals = {a: dict(correct=sum(r["correct"] for r in runs), pairs=sum(r["both_correct"] for r in runs),
                      implied=sum(r["items"]["implied"]["matched"] for r in runs),
                      stated_needs=sum(r["stated_needs"] for r in runs),
                      wrong_owner=sum(r["wrong_owner"] for r in runs),
                      abstained=sum(len(r["abstained"]) for r in runs)) for a, runs in dev.items()}
    after = totals["hard"]
    intervals, changes = {}, {}
    for control in CONTROLS:
        before = totals[control]
        checks[f"{control}/pairs"] = after["pairs"] > before["pairs"]
        for key in ("correct", "implied", "stated_needs"):
            checks[f"{control}/{key}"] = after[key] >= before[key]
        for key in ("wrong_owner", "abstained"):
            checks[f"{control}/{key}"] = after[key] <= before[key]
        limits = fields.gaps(dev, (control, "hard"))
        intervals[control] = dict(zip(("complete", "pairs"), limits, strict=True))
        changes[control] = []
        for a, b in zip(dev[control], dev["hard"], strict=True):
            lost_before, lost_after = set(a["misses"]), set(b["misses"])
            changes[control].append(dict(fixed=sorted(lost_before - lost_after), lost=sorted(lost_after - lost_before)))
    return dict(seeds=list(PRIMARY), panels=data, totals=totals, intervals=intervals, changes=changes,
                checks=checks, qualified=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate", "compare"))
    parser.add_argument("--seeds", type=int, choices=PRIMARY, nargs="+", default=PRIMARY)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    earlier = fields.compare(fields.ROOT)
    if earlier != load(fields.ROOT / "comparison.json") or earlier["qualified"]:
        raise ValueError("This comparison requires a reproduced failure of field weighting")
    if args.action == "train":
        fields.train(Encoder(args.directory, "9B"), args.seeds, ARMS)
    elif args.action == "evaluate":
        fields.evaluate(ContextReader(args.directory), args.seeds, ARMS)
    else:
        report = compare(fields.ROOT)
        write(fields.ROOT / "hard.json", report)
        print(report["totals"], report["intervals"], report["checks"], report["qualified"])
