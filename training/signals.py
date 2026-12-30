"""Measure attributed signals and whole passages, including pairs with the same final words."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from socialite import signals
from socialite.assets import CACHE, digest
from socialite.context import FILES, REVISIONS, ContextReader
from training.replay import write


def person(name):
    return re.sub(r"^(?:a|an|the) ", "", name.casefold())


def cases(path):
    result = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            key, previous, text, labels = row["id"], row["previous"], row["text"], row["expected"]
            if key in result or not key.strip() or not text or not text.strip() or not labels or None in row:
                raise ValueError(f"Invalid row {key}")
            expected = {}
            for label in labels.split(";") if labels != "-" else []:
                kind, who, basis, cue = label.split(":")
                if (kind not in signals.KINDS or basis not in signals.BASES or not who.strip()
                        or (kind, person(who)) in expected
                        or (who != "speaker" and not (signals.mentions(text, who) or signals.mentions(previous, who)))
                        or not cue.strip() or len(signals.mentions(text, cue)) != 1):
                    raise ValueError(f"Invalid reference for {key}: {label}")
                expected[kind, person(who)] = basis, cue
            result[key] = (text, previous, expected)
    return result


def score(rows, answers):
    if not rows or answers.keys() != rows.keys():
        raise ValueError("Supply exactly one reading for every passage")
    items = {name: dict(matched=0, predicted=0, expected=0) for name in (*signals.KINDS, *signals.BASES)}
    correct, empty, multiple, abstained = set(), set(), set(), []
    by_text = defaultdict(list)
    for key, (text, previous, expected) in rows.items():
        by_text[text].append(key)
        if not expected:
            empty.add(key)
        if len(expected) > 1:
            multiple.add(key)
        for (kind, _), (basis, _) in expected.items():
            for name in (kind, basis):
                items[name]["expected"] += 1
        result = answers[key]
        if result == {"status": "abstained", "signals": []}:
            abstained.append(key)
            continue
        found = result["signals"]
        raw = [[s[k] for k in ("kind", "person", "basis", "evidence", "reading")] for s in found]
        if result != signals.parse(json.dumps(raw), text, previous):
            raise ValueError(f"Invalid or ungrounded reading for {key}")
        matched = set()
        for s in found:
            ref = s["kind"], person(s["person"])
            hit = (ref in expected and ref not in matched and s["basis"] == expected[ref][0]
                   and len(signals.mentions(s["evidence"], expected[ref][1])) == 1)
            if hit:
                matched.add(ref)
            for name in (s["kind"], s["basis"]):
                items[name]["predicted"] += 1
                items[name]["matched"] += int(hit)
        if len(matched) == len(found) == len(expected):
            correct.add(key)

    pairs = [pair for pair in by_text.values() if len(pair) > 1]
    for pair in pairs:
        if len(pair) != 2 or rows[pair[0]][1] == rows[pair[1]][1] or rows[pair[0]][2] == rows[pair[1]][2]:
            raise ValueError("Repeated text requires two different contexts and answers")
    return dict(passages=len(rows), correct=len(correct), empty=len(empty), empty_correct=len(empty & correct),
                multiple=len(multiple), multiple_correct=len(multiple & correct), pairs=len(pairs),
                both_correct=sum(set(pair) <= correct for pair in pairs), items=items,
                abstained=abstained, misses=sorted(rows.keys() - correct))


def compare(rows, full, alone):
    if alone.keys() != {key for key, (_, previous, _) in rows.items() if previous}:
        raise ValueError("Repeat every passage that had a previous turn")
    without = full | alone
    replies = {}
    for key, (text, _, _) in rows.items():
        if replies.setdefault(text, without[key]) != without[key]:
            raise ValueError("Identical replies without context must give identical results")
        for signal in without[key]["signals"]:
            if signal["person"] != "speaker" and not signals.mentions(text, signal["person"]):
                raise ValueError("A person in a reply-only reading is missing from the reply")
    return dict(results=score(rows, full), without_previous=score(rows, without))


def run(reader, path):
    rows = cases(path)
    full, alone = {}, {}
    for key, (text, previous, _) in rows.items():
        full[key] = reader.signals(text, previous)
        if previous:
            alone[key] = reader.signals(text)
        print(key, full[key]["status"], flush=True)
    return dict(revision=REVISIONS["9B"], upstream_sha256=FILES["9B"], split_sha256=digest(path),
                limit=signals.LIMIT, instructions=signals.INSTRUCTIONS,
                **compare(rows, full, alone), answers=full, repeated_without_previous=alone)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    record = run(ContextReader(args.directory), Path(f"data/signals/{args.split}.tsv"))
    write(CACHE / f"signals/{args.split}.json", record)
