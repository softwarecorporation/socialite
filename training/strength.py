"""Fit a preference evidence check on one writing panel and apply it to the other."""

import json
from pathlib import Path

import numpy as np

from socialite.assets import digest
from training import basis, current, emobench_score, opinion, preferences, scene
from training.replay import write

ROOT = preferences.ROOT / "strength"
PLAN = Path(__file__).with_suffix(".md")
FILES = (opinion.ORIGINAL, basis.REMINDER, preferences.BENCH / "basis/answers.json", current.BENCH / "answers/local.json")
GROUPS = dict(margin=("margin",), evidence=("source",), source_direction=("source", "direction"),
              source_reminder=("source", "reminder"), direction_reminder=("direction", "reminder"),
              shuffle=("source", "direction", "reminder"), all=("source", "direction", "reminder"))
WITHOUT = dict(source="direction_reminder", direction="source_reminder", reminder="source_direction")
TARGET = dict(complete=76, correct=260, invented=12, opposite=2)


def readings(scores, evidence, hint):
    direct = np.asarray(scores["question"], dtype=float)
    combined = np.asarray(scores["combined"], dtype=float)
    if (direct.shape != (144, 3) or combined.shape != direct.shape or not np.isfinite(combined).all()
            or hint.shape != (144, 2, 6)):
        raise ValueError("Incomplete local preference scores")
    controls = dict(source=basis.readings(evidence, direct)["source"], question=direct.argmax(1),
                    combined=combined.argmax(1), hint_letters_first=opinion.readings(hint[:, :, :3])["first"],
                    hint_words_mean=opinion.readings(hint[:, :, 3:])["mean"])
    source = basis.pooled(evidence[:, :4])
    margin = source[:, :2].max(1) - source[:, 2:].max(1)
    centered = source - source.mean(1, keepdims=True)
    forward = evidence[:, 4, 0] - evidence[:, 4, 1]
    reverse = evidence[:, 5, 1] - evidence[:, 5, 0]
    sign = (forward + reverse) / 2
    direction = np.where(sign == 0, 2, (sign < 0).astype(int))
    reminder = []
    for offset in (0, 3):
        words = hint[:, :, offset:offset + 3]
        pooled = (words[:, 0] + words[:, 1, [1, 0, 2]]) / 2
        reminder.extend((pooled[:, :2].max(1) - pooled[:, 2], np.abs(pooled[:, 0] - pooled[:, 1])))
    features = dict(margin=margin[:, None], source=np.column_stack([centered, margin]),
                    direction=np.column_stack([np.abs(sign), np.abs(forward - reverse) / 2]),
                    reminder=np.column_stack(reminder))
    return features, direction, controls


def inputs():
    first, hint, evidence, last = (json.loads(p.read_bytes()) for p in FILES)
    a, b = preferences.writing(), preferences.writing(current.TEST)
    if len({" ".join(text.casefold().split()) for text, *_ in a + b}) != len(a) + len(b):
        raise ValueError("Repeated passage between writing panels")
    if (first["writing"] != digest(preferences.TEST) or hint["source"]["original"] != digest(FILES[0])
            or evidence["source"]["earlier"] != digest(FILES[1]) or last["source"] != current.source(b)):
        raise ValueError("Changed writing, questions or earlier readings")
    old = readings(first["scores"], np.asarray(evidence["values"], dtype=float),
                   np.asarray(hint["values"], dtype=float)[:, 1])
    new = last["scores"]
    return dict(preferences=old, current=readings(new, np.asarray(new["evidence"], dtype=float),
                                                 np.asarray(new["hint"], dtype=float)))


def transfer(train, test, seed):
    training = train[0]
    evaluation, direction, controls = test
    predictions = controls.copy()
    indices = np.r_[np.arange(144), np.arange(2, 144, 3)]
    labels = np.tile([1, 1, 0], 48)[indices]
    permutation = np.random.default_rng(seed).permutation(144)
    fits, weights = {}, {}
    for name, groups in GROUPS.items():
        parts = [training[g][permutation] if name == "shuffle" and g != "source" else training[g] for g in groups]
        x = np.column_stack(parts)[indices]
        widths = [part.shape[1] for part in parts]
        w, b, fits[name] = scene.fit(x, labels, widths, 1., classes=2)
        weights[name], weights[name + "_bias"] = w, b
        scores = np.column_stack([evaluation[g] for g in groups]) @ w + b
        predictions[name] = np.where(scores[:, 1] > scores[:, 0], direction, 2)
    return fits, weights, predictions


def compare(predictions):
    results, hits = {}, {}
    for name, choices in predictions.items():
        results[name], hits[name] = preferences.measure(choices)
    sessions = np.arange(48) // 6
    target = hits.pop("all")
    gaps = emobench_score.gaps(sessions, target, hits)
    for name, gap in gaps.items():
        delta = target - hits[name]
        gap["omit_one"] = [float(delta[sessions != i].mean()) for i in range(8)]
    return results, gaps


def no_worse(a, b):
    return (a["complete"] >= b["complete"] and a["correct"] >= b["correct"]
            and a["invented"] <= b["invented"] and a["opposite"] <= b["opposite"])


def summary(panels):
    totals = {name: {k: sum(p["results"][name][k] for p in panels.values()) for k in TARGET}
              for name in panels["preferences"]["results"]}
    checks = dict(target=no_worse(totals["all"], TARGET),
                  unmatched=not any(no_worse(v, totals["all"]) for k, v in totals.items() if k != "all"))
    for panel, record in panels.items():
        candidate, source = (record["results"][k] for k in ("all", "source"))
        checks[panel] = no_worse(candidate, source) and candidate["complete"] > source["complete"]
    helped = {group: all(p["gaps"][key]["simultaneous"][0] > 0 for p in panels.values())
              for group, key in WITHOUT.items()}
    return dict(totals=totals, checks=checks, qualified=all(checks.values()), helped=helped)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    data, panels = inputs(), {}
    for seed, (train, test) in enumerate((("preferences", "current"), ("current", "preferences")), 1776):
        fits, weights, predictions = transfer(data[train], data[test], seed)
        np.savez(ROOT / f"{test}.npz", **weights)
        results, gaps = compare(predictions)
        panels[test] = dict(training=train, fits=fits, results=results, gaps=gaps)
    report = summary(panels)
    write(ROOT / "comparison.json", dict(plan=digest(PLAN), inputs={str(p): digest(p) for p in FILES},
                                         panels=panels, **report))
    for name, counts in report["totals"].items():
        print(name, counts)
    print(report["checks"], report["helped"], report["qualified"])
