"""Test literal source projection and conservative directness on development writing only."""

import argparse
import json
from pathlib import Path

import numpy as np

from socialite import evidence, signals, source_quotes
from socialite.assets import CACHE, digest, verify
from socialite.context import ContextReader, REVISIONS
from training import attribution, components
from training.replay import write
from training.signals import cases, score
from training.tune_signals import DATA, OUTPUT

POLICIES = ("none", "passage", "both", "conservative")
DEV = DATA / "dev.tsv"
BASE = OUTPUT / "dev/original.json"


def protection(fit):
    if fit["train_sha256"] != digest(components.TRAIN) or fit["revision"] != REVISIONS["9B"]:
        raise ValueError("Changed evidence training inputs")
    panel = fit["panels"]["basis"]
    held = np.array(panel["held_out"])
    direct = np.array([value for _, _, value in components.questions()["basis"]])
    if components.boundary("basis", held, direct) != panel["cutoff"]:
        raise ValueError("Changed held-out calibration")
    return max(0.0, float(held[~direct].max()) - panel["cutoff"])


def collect(reader, weights, path, original):
    rows = cases(path)
    saved = json.loads(original.read_bytes())
    if (saved["split_sha256"] != digest(path) or saved["revision"] != REVISIONS["9B"]
            or saved["instructions"] != signals.INSTRUCTIONS or saved["limit"] != signals.LIMIT
            or saved["results"] != score(rows, saved["answers"])):
        raise ValueError("Changed baseline")
    changed, plain, projected = {}, {}, {}
    for key, (text, previous, _) in rows.items():
        old = saved["answers"][key]
        if old["signals"]:
            plain[key] = evidence.margins(reader.encoder, weights, text, previous, old["signals"])
        turns = (text.translate(source_quotes.STRAIGHT), previous.translate(source_quotes.STRAIGHT))
        if turns == (text, previous):
            continue
        changed[key] = reader.signals(*turns)
        new = source_quotes.restore(changed[key], text, previous)
        if new["signals"]:
            projected[key] = evidence.margins(reader.encoder, weights, text, previous, new["signals"])
    return dict(original_sha256=digest(original), changed=changed, plain=plain, projected=projected)


def evaluate(path, original, record, guard):
    rows = cases(path)
    baseline = json.loads(verify(original, record["original_sha256"]).read_bytes())
    answers = baseline["answers"]
    normalized = {k: (t.translate(source_quotes.STRAIGHT), h.translate(source_quotes.STRAIGHT))
                  for k, (t, h, _) in rows.items()}
    changed = record["changed"]
    if (baseline["split_sha256"] != digest(path) or baseline["results"] != score(rows, answers)
            or changed.keys() != {k for k, pair in normalized.items() if pair != rows[k][:2]}):
        raise ValueError("Missing normalized reading or changed development passages")
    projected = answers.copy()
    for key, result in changed.items():
        if result != {"status": "abstained", "signals": []}:
            raw = [[s[k] for k in ("kind", "person", "basis", "evidence", "reading")] for s in result["signals"]]
            if result != signals.parse(json.dumps(raw), *normalized[key]):
                raise ValueError(f"Invalid normalized evidence: {key}")
        projected[key] = source_quotes.restore(result, *rows[key][:2])
    original_margins = record["plain"]
    margins = {k: v for k, v in original_margins.items() if k not in changed} | record["projected"]
    results = {}
    for label, raw, panel in (("original", answers, original_margins), ("projected", projected, margins)):
        for policy in POLICIES:
            key = f"{label}-{policy}"
            if policy == "none":
                results[key] = score(rows, raw)
            elif policy == "conservative":
                adjusted = {k: evidence.protect(raw[k]["signals"], values, guard) for k, values in panel.items()}
                results[key] = components.revise(rows, raw, adjusted, "both")
            else:
                results[key] = components.revise(rows, raw, panel, policy)
    return results


def parameters():
    fit = json.loads((components.FOLDER / "fit.json").read_bytes())
    guard = protection(fit)
    path = verify(components.FOLDER / "evidence.npz", fit["reader_sha256"])
    with np.load(path, allow_pickle=False) as values:
        weights = dict(values)
    if (str(weights["revision"]) != fit["revision"] or str(weights["train_sha256"]) != fit["train_sha256"]
            or int(weights["layer"]) != evidence.LAYER):
        raise ValueError("The evidence weights do not match the training record")
    return weights, guard, fit["reader_sha256"]


class ProjectedReader:
    """Apply the selected policy to one new exchange without any stored readings."""

    def __init__(self, reader):
        self.reader = reader
        self.weights, self.guard, self.digest = parameters()

    def signals(self, text, previous=""):
        original = self.reader.signals(text.translate(source_quotes.STRAIGHT), previous.translate(source_quotes.STRAIGHT))
        answer = source_quotes.restore(original, text, previous)
        items = answer["signals"]
        if not items:
            return answer
        values = evidence.margins(self.reader.encoder, self.weights, text, previous, items)
        return evidence.apply(answer, evidence.protect(items, values, self.guard), "both")


def study(reader):
    weights, guard, sha = parameters()
    dev = collect(reader, weights, DEV, BASE)
    scores = evaluate(DEV, BASE, dev, guard)
    previous = json.loads((components.FOLDER / "selection.json").read_bytes())
    if dev["plain"] != previous["development"]["margins"]:
        raise ValueError("Different evidence margins on the same original readings")
    baseline = scores["original-none"]
    eligible = [name for name, counts in scores.items() if attribution.improves(baseline, counts)]
    control, checks = None, {}
    if eligible:
        control = collect(reader, weights, attribution.ORIGINAL, components.CONTROL)
        replay = evaluate(attribution.ORIGINAL, components.CONTROL, control, guard)
        checks = {name: replay[name] for name in eligible}
    selected = attribution.choose(baseline, scores, checks)
    write(OUTPUT / "projection.json", dict(reader_sha256=sha, guard=guard, dev=dev,
                                          control=control, results=scores, checks=checks, selected=selected))
    for name, counts in scores.items():
        print(name, counts["correct"], counts["both_correct"], counts["items"]["implied"], flush=True)
    print("Passed development:", eligible, "Selected:", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    study(ContextReader(parser.parse_args().directory))
