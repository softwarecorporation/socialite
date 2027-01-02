"""Compare the two-order writer question with frozen classifiers on English comments."""

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from socialite import query, writer
from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder, FILES, REVISIONS
from training import affect, brighter, focus, voices, within_group
from training.compare_emotions import SCORES
from training.goemotions import fingerprint
from training.group_cutoffs import BENCH
from training.replay import write
from training.specialists import load

PLAN = Path(__file__).with_suffix(".md")
SPLIT = "voice-comments"
OUTPUT = focus.OUTPUT / SPLIT


def classifiers(texts, indices, rules=("maximum", "noisy_or")):
    previous = json.loads((BENCH / "brighter.json").read_bytes())
    calibration = BENCH / "calibration.json"
    records = json.loads(calibration.read_bytes())
    fit = json.loads(voices.FIT.read_bytes())
    if (tuple(fit["labels"]) != writer.GROUPS or fit["labels"] != previous["labels"]
            or fit["source"] != digest(calibration) or fit["plan"] != digest(within_group.PLAN)
            or len(records) != 8 or records.keys() != previous["readers"].keys()):
        raise ValueError("The original readers, cutoffs or groups changed")
    predictions = {}
    for name, record in records.items():
        path = verify(SCORES / name / "brighter.npz", previous["readers"][name]["sha256"])
        values = within_group.readings(load(path, texts, record["revision"])[indices])
        for rule in rules:
            predictions[f"{name}/{rule}"] = values[rule] >= fit["cutoffs"][name][rule]
    return predictions


def picks(logits):
    return np.array([[name in feelings for name in writer.GROUPS]
                     for feelings in map(writer.multiple, logits)])


def measure(texts, gold, logits, controls):
    choices = picks(logits)
    first = logits[:, ::2, 0] > logits[:, ::2, 1]
    reverse = logits[:, 1::2, 1] > logits[:, 1::2, 0]
    others = dict(first=first, reverse=reverse, **controls)
    gaps = affect.comparison(texts, gold, dict(socialite=choices, **others), draws=25000)
    results = {}
    for name, values in dict(question=choices, **others).items():
        results[name] = dict(**affect.decisions(gold, values), extra=int((~gold & values).sum()),
                             missed=int((gold & ~values).sum()))
    return results, gaps


def compare(texts, gold, logits, controls):
    results, gaps = measure(texts, gold, logits, controls)
    a, b = results["question"], results["socialite/maximum"]
    checks = dict(lead=gaps["socialite/maximum"]["simultaneous"][0] > 0, exact=a["exact"] > b["exact"],
                  micro=a["micro"] >= b["micro"], extra=a["extra"] <= b["extra"], missed=a["missed"] <= b["missed"])
    source = dict(plan=digest(PLAN), decoder=REVISIONS["9B"], cutoffs=digest(voices.FIT),
                  panel=digest(BENCH / "brighter.json"), writer=digest(voices.BENCH / "comparison.json"))
    return dict(source=source, groups=len(set(map(fingerprint, texts))), results=results,
                gaps=gaps, checks=checks, qualified=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "read", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    panel, keep = brighter.inputs()
    if len(panel) != 5528:
        raise ValueError("Unexpected panel size after removing overlaps")
    indices = np.random.default_rng(1776).permutation(len(panel))[:256]
    texts = [panel[i] for i in indices]
    prompts = [q for text in texts for q in writer.questions(text)]
    if args.action != "compare":
        path = verify(args.directory / "tokenizer.json", FILES["9B"]["tokenizer.json"])
        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        sizes = [len(query.tokens(tokenizer, q, writer.BINARY)[0]) for q in prompts]
        print(len(sizes), "questions. Longest:", max(sizes))
        if args.action == "check":
            classifiers(panel, indices)
            raise SystemExit(0)
    encoder = Encoder(args.directory, "9B") if args.action == "read" else None
    blocks = focus.state_blocks(SPLIT, prompts, encoder, render=str, answers=writer.BINARY)
    logits = np.concatenate([block[:, -2:].copy() for block in blocks]).reshape(len(texts), 10, 2)
    if args.action == "compare":
        labels, gold = brighter.targets(keep)
        if tuple(labels) != writer.GROUPS:
            raise ValueError("The five annotated groups changed")
        report = compare(texts, gold[indices], logits, classifiers(panel, indices))
        write(OUTPUT / "comparison.json", report)
        print(report["checks"], report["qualified"])
