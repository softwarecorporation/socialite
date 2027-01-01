"""Compare four ways to read five feelings from the same frozen label scores."""

import argparse
import json
from pathlib import Path

import numpy as np

from socialite.affect import GROUPS, LABELS
from socialite.assets import digest, verify
from training import affect, brighter, group_cutoffs
from training.compare_emotions import SCORES
from training.goemotions import ROOT, examples, fingerprint
from training.group_cutoffs import BENCH, LABELS as BROAD, balanced
from training.replay import write
from training.specialists import load

PLAN = Path(__file__).with_suffix(".md")
OUTPUT = ROOT / "within_group"
FIT = OUTPUT / "cutoffs.json"


def readings(scores):
    values = np.asarray(scores, dtype=np.float64)
    members = [values[:, [LABELS.index(label) for label in GROUPS[name]]] for name in BROAD]
    return dict(maximum=brighter.collapse(values, BROAD), direct=values[:, [LABELS.index(k) for k in BROAD]],
                mean=np.column_stack([v.mean(1) for v in members]),
                noisy_or=np.column_stack([1 - (1 - v).prod(1) for v in members]))


def fit():
    records, earlier = group_cutoffs.fit()
    texts, _, fine = examples("dev")
    targets = brighter.collapse(fine, BROAD)
    cutoffs = {}
    for name, record in records.items():
        path = verify(SCORES / name / "dev.npz", record["dev_sha256"])
        values = readings(load(path, texts, record["revision"]))
        cutoffs[name] = {rule: balanced(targets, scores).tolist() for rule, scores in values.items()}
        if cutoffs[name]["maximum"] != earlier[name]["balanced"]:
            raise ValueError(f"Different original cutoffs for {name}")
    return dict(plan=digest(PLAN), source=digest(BENCH / "calibration.json"), labels=list(BROAD), cutoffs=cutoffs)


def evaluate(split, fitted):
    records = json.loads((BENCH / "calibration.json").read_bytes())
    source = BENCH / f"{split}.json"
    prior = json.loads(source.read_bytes())["readers"]
    if split == "brighter":
        texts, keep = brighter.inputs()
        labels, gold = brighter.targets(keep)
        original = json.loads((BENCH / "group_cutoffs.json").read_bytes())["readers"]
        if tuple(labels) != BROAD or len(texts) != 5528:
            raise ValueError("Different BRIGHTER panel")
    else:
        texts, _, fine = examples("test")
        gold = brighter.collapse(fine, BROAD)
    readers, predictions, changes = {}, {}, {}
    for name, record in records.items():
        path = verify(SCORES / name / f"{split}.npz", prior[name]["sha256"])
        values = readings(load(path, texts, record["revision"]))
        readers[name] = {}
        selected = {}
        for rule, scores in values.items():
            pick = scores >= fitted["cutoffs"][name][rule]
            selected[rule] = pick
            result = affect.decisions(gold, pick)
            if split == "brighter" and rule == "maximum" and result != original[name]["balanced"]:
                raise ValueError(f"Changed original counts for {name}")
            readers[name][rule] = dict(**result, ap=affect.average_precision(gold, scores))
            key = name if rule == "noisy_or" else f"{name}/{rule}"
            predictions[key] = pick
        before, after = selected["maximum"], selected["noisy_or"]
        changes[name] = {key: (mask.sum(0)).tolist() for key, mask in {
            "gained": gold & after & ~before, "lost": gold & before & ~after,
            "added": ~gold & after & ~before, "removed": ~gold & before & ~after,
        }.items()}
    gaps = affect.comparison(texts, gold, predictions, draws=25000)
    return dict(source=digest(source), groups=len(set(map(fingerprint, texts))), readers=readers,
                changes=changes, gaps=gaps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "compare"))
    args = parser.parse_args()
    fitted = fit()
    if args.action == "fit":
        write(FIT, fitted)
    else:
        if json.loads(FIT.read_bytes()) != fitted:
            raise ValueError("Changed rules, scores or cutoffs")
        primary = evaluate("brighter", fitted)
        secondary = evaluate("test", fitted)
        change = primary["changes"]["socialite"]
        local = primary["readers"]["socialite"]
        checks = dict(lead=primary["gaps"]["socialite/maximum"]["simultaneous"][0] > 0,
                      exact=local["noisy_or"]["exact"] > local["maximum"]["exact"],
                      micro=local["noisy_or"]["micro"] >= local["maximum"]["micro"],
                      false_calls=sum(change["added"]) <= sum(change["removed"]),
                      secondary=secondary["gaps"]["socialite/maximum"]["delta"] >= 0)
        write(OUTPUT / "comparison.json", dict(fit=digest(FIT), previous=digest(BENCH / "group_cutoffs.json"),
                                               brighter=primary, goemotions=secondary, checks=checks))
        print(checks)
