"""Estimate how far exact quotation repair can get without changing a single claim."""

import argparse
from collections import Counter
import json
from pathlib import Path

from socialite import signals, source_quotes
from socialite.assets import CACHE, digest
from socialite.context import ContextReader, REVISIONS
from training import attribution, components, projection
from training.replay import write
from training.signal_comparison import unmatched
from training.signals import cases, score

SOURCE = Path("benchmarks/affect")
ORIGINAL = SOURCE / "attribution/dev/original.json"


def recover(answer, text, previous):
    original = signals.parse(answer, text, previous)
    if original["status"] == "ok":
        return original
    try:
        rows = json.loads(answer)
    except (ValueError, RecursionError):
        return original
    if not isinstance(rows, list):
        return original
    plain = text.translate(source_quotes.STRAIGHT)
    for row in rows:
        if not isinstance(row, list) or len(row) != 5 or not all(isinstance(s, str) and s.strip() for s in row):
            return original
        quote = row[3].translate(source_quotes.STRAIGHT)
        matches = signals.mentions(plain, quote)
        if len(matches) != 1:
            return original
        start, = matches
        row[3] = text[start:start + len(quote)]
    return signals.parse(json.dumps(rows), text, previous)


def rejected(rows, baseline, reader):
    answers = {}
    for key in baseline["results"]["abstained"]:
        text, previous, _ = rows[key]
        tokenizer = reader.encoder.tokenizer
        tokens = tokenizer.encode(signals.prompt(text, previous), add_special_tokens=False).ids
        offset = len(tokens)
        if offset > 512:
            raise ValueError("Development prompt exceeds the original limit")
        finished = reader.encoder.complete([tokens], signals.LIMIT)
        answers[key] = tokenizer.decode(tokens[offset:], skip_special_tokens=False) if finished else ""
    return answers


def ceiling(raw):
    rows = cases(projection.DEV)
    baseline = json.loads(ORIGINAL.read_bytes())
    old = baseline["answers"]
    if (baseline["revision"] != REVISIONS["9B"] or baseline["instructions"] != signals.INSTRUCTIONS
            or baseline["split_sha256"] != digest(projection.DEV) or baseline["limit"] != signals.LIMIT
            or baseline["results"] != score(rows, old) or set(raw) != set(baseline["results"]["abstained"])):
        raise ValueError("Different generator, development passages or set of rejections")
    record = SOURCE / "components/selection.json"
    panel = json.loads(record.read_bytes())["development"]["margins"]
    if set(panel) != {k for k, a in old.items() if a["signals"]}:
        raise ValueError("Missing original passage scores")
    veto = {k: {"status": "ok", "signals": []} if k in panel and panel[k][0] > 0 else a for k, a in old.items()}
    if score(rows, veto) != components.revise(rows, old, panel, "passage"):
        raise ValueError("Different suppression decisions")
    repaired = {}
    for k, answer in raw.items():
        text, previous, _ = rows[k]
        if signals.parse(answer, text, previous) != old[k]:
            raise ValueError("Unexpected valid response in the rejected set")
        item = recover(answer, text, previous)
        if item["status"] == "ok":
            repaired[k] = item
    results = {name: score(rows, output) for name, output in (
        ("original", old), ("passage", veto), ("restore", old | repaired), ("ceiling", veto | repaired))}
    # Rejecting a recovered reading is always a miss, even for an empty reference.
    top = results["ceiling"]
    base = results["original"]
    reachable = (top["correct"] >= base["correct"] + 8 and top["both_correct"] >= max(8, base["both_correct"] + 3))
    return dict(source=digest(ORIGINAL), check=digest(record), results=results, recovered=sorted(repaired),
                writers=dict(Counter(k[:-2] for k in repaired)), reachable=reachable)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--saved", type=Path, help="First responses from an earlier run on these rejected passages")
    args = parser.parse_args()
    if args.saved:
        raw = json.loads(args.saved.read_bytes())
    else:
        raw = rejected(cases(projection.DEV), json.loads(ORIGINAL.read_bytes()), ContextReader(args.directory))
    report = ceiling(raw)
    write(CACHE / "affect/recovery.json", report)
    for label, result in report["results"].items():
        print(label, result["correct"], result["both_correct"], result["items"]["implied"], unmatched(result))
    print("Recovered by writer", report["writers"], "Could reach both minimums:", report["reachable"])
