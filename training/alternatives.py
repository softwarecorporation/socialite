"""Can contrasting two owners and three kinds in one exchange protect an exact claim?"""

import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from socialite import evidence, signals
from socialite.assets import CACHE, digest
from socialite.context import Encoder, REVISIONS
from training import ownership, presence
from training.replay import write
from training.signals import cases

ROOT = ownership.ROOT / "alternatives"
WIDTHS = {"support": (4096,), "scores": (3,), "single": (4096, 1), "relative": (4096, 3)}


def scores(values, item):
    cell = values.reshape(3, 2)
    kind = signals.KINDS.index(item["kind"])
    role = int(item["person"] != "speaker")
    chosen = cell[kind, role]
    rival = max(cell[i, role] for i in range(3) if i != kind)
    return chosen, chosen - cell[kind, 1 - role], chosen - rival


def features(view, state, comparisons):
    if view == "support":
        return state
    if view == "scores":
        return comparisons
    return np.column_stack((state, comparisons[:, :WIDTHS[view][-1]]))


def readings(panel, rows):
    x = presence.states(panel, rows)[:, -1].copy().reshape(len(rows), 6)
    return {(text, previous): values for (text, previous, _), values in zip(rows.values(), x, strict=True)}


def compare(encoder):
    control = ownership.ROOT / "fit.json"
    old = json.loads(control.read_bytes())
    if (old["sources"] != [digest(p) for p in ownership.FILES] or old["revision"] != REVISIONS["9B"]
            or old["layer"] != evidence.LAYER or old["instruction"] != ownership.SUPPORT):
        raise ValueError("The support check changed")
    rows = ownership.examples()
    training = readings("train", presence.training())

    @cache
    def encode(prompt):
        return encoder.encode([prompt], [evidence.LAYER])[0]

    states, contrasts = [], []
    for i, (_, text, previous, item, _) in enumerate(rows):
        states.append(encode(ownership.question(text, previous, item, "support")))
        contrasts.append(scores(training[text, previous], item))
        if i % 64 == 63:
            print(i + 1, "of", len(rows), flush=True)
    x, z = np.stack(states), np.stack(contrasts)
    studies, weights = {}, {}
    for view, widths in WIDTHS.items():
        data = features(view, x, z)
        (w, b), summary = ownership.fit(rows, data, groups=widths, penalty_width=4096)
        if view == "support" and summary != old["studies"][view]:
            raise ValueError("Different reference fit or held-out predictions")
        studies[view] = summary
        weights[view], weights[view + "_bias"] = w, b
        print(view, summary["total"], summary["groups"]["owner"], summary["fixed_accepted"], flush=True)
    joint = studies["relative"]
    a = joint["total"]
    turns = old["studies"]["turns"]["total"]
    checks = dict(rank=a["rank"] >= .8 and a["rank"] > turns["rank"],
                  owner=joint["groups"]["owner"]["rank"] > .5,
                  separated=a["separated"] > turns["separated"],
                  rejection=10 * a["false_accepts"] <= a["pairs"], coverage=2 * a["accepted"] >= a["pairs"],
                  scores=a["separated"] >= studies["scores"]["total"]["separated"])
    for name in ("support", "single"):
        b = studies[name]
        checks[name] = (a["separated"] > b["total"]["separated"] and a["false_accepts"] <= b["total"]["false_accepts"]
                        and joint["groups"]["owner"]["separated"] >= b["groups"]["owner"]["separated"]
                        and joint["fixed_accepted"] >= b["fixed_accepted"])
    ROOT.mkdir(exist_ok=True)
    np.savez(ROOT / "weights.npz", **weights)
    gaps = {k: ownership.intervals(rows, v, joint) for k, v in studies.items() if k != "relative"}
    record = dict(control=digest(control), weights=digest(ROOT / "weights.npz"), checks=checks,
                  features=sha256(x.tobytes() + z.tobytes()).hexdigest(), studies=studies,
                  differences=gaps, qualifies=all(checks.values()))
    write(ROOT / "fit.json", record)
    print("Training checks", checks, flush=True)
    panels = {}
    for name, (path, _) in presence.PANELS.items():
        panel = readings(name, cases(path))
        if panels.keys() & panel.keys():
            raise ValueError("Development and control passages overlap")
        panels.update(panel)

    def margin(text, previous, item, view):
        state = encode(ownership.question(text, previous, item, "support"))
        values = scores(panels[text, previous], item)
        row = features(view, state[None, :], np.array([values]))[0]
        return float(np.dot(row, weights[view]) + weights[view + "_bias"])

    ownership.evaluate(ROOT, record, tuple(WIDTHS), "relative", margin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    compare(Encoder(parser.parse_args().directory, "9B"))
