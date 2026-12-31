"""Contrast identical and different replies under two fixed questions, using the same local model."""

import argparse
import csv
import json
from pathlib import Path

from socialite import signals
from socialite.assets import CACHE, digest
from socialite.context import ContextReader
from training import attribution, directness, projection
from training.replay import write
from training.signal_comparison import unmatched
from training.signals import cases, score
from training.tune_signals import OUTPUT

ROOT = OUTPUT / "demonstration"
OBJECTS = {"A": "a lamp", "B": "a bell"}
QUESTIONS = (("want", "What would you like for your stall?"),
             ("need", "What can't you open your stall without?"))
PATTERNS = ("AA", "AB", "BB", "BA")
SPLITS = {"dev": projection.DEV, "control": attribution.ORIGINAL}


def instructions(pattern):
    rules, _ = signals.INSTRUCTIONS.split("\n\nText: ", 1)
    examples = []
    for (kind, question), letter in zip(QUESTIONS, pattern, strict=True):
        obj = OBJECTS[letter]
        reply = obj.capitalize()
        output = json.dumps([[kind, "speaker", "implied", reply, obj]], separators=(",", ":"))
        if signals.parse(output, reply + ".", question)["status"] != "ok":
            raise ValueError("Invalid demonstration")
        examples.append(f"Previous: {question}\nText: {reply}.\n{output}")
    return rules + "\n\n" + "\n".join(examples)


class Generator:
    def __init__(self, encoder, prompt):
        self.encoder = encoder
        self.instructions = prompt

    def tokens(self, text, previous):
        message = signals.prompt(text, previous).replace(signals.INSTRUCTIONS, self.instructions, 1)
        return self.encoder.tokenizer.encode(message, add_special_tokens=False).ids

    def signals(self, text, previous=""):
        tokens = self.tokens(text, previous)
        length = len(tokens)
        if length > 512:
            raise ValueError("Overlong demonstration prompt")
        finished = self.encoder.complete([tokens], signals.LIMIT)
        answer = self.encoder.tokenizer.decode(tokens[length:], skip_special_tokens=False) if finished else ""
        return signals.parse(answer, text, previous)


def check(encoder):
    targets = {q.casefold() for _, q in QUESTIONS} | {obj + "." for obj in OBJECTS.values()}
    for source in Path("data").rglob("*.tsv"):
        with source.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
                for field in ("text", "previous"):
                    if " ".join((row.get(field) or "").casefold().split()) in targets:
                        raise ValueError(f"Repeated turn in {source}")
    readers = [Generator(encoder, instructions(p)) for p in PATTERNS]
    lengths = []
    for path in SPLITS.values():
        for text, history, _ in cases(path).values():
            size = {len(reader.tokens(text, history)) for reader in readers}
            if len(size) != 1 or max(size) > 512:
                raise ValueError("Unequal or overlong inputs")
            lengths.append(size.pop())
    print(len(lengths), "passages, all prompts matched; length range:", min(lengths), max(lengths))


def evaluate(encoder, pattern):
    header = instructions(pattern)
    reader = directness.DirectReader(Generator(encoder, header), None)
    for split, path in SPLITS.items():
        record = attribution.read_dev(reader, path, None)
        record.update(instructions=header, evidence_sha256=reader.digest, guard=reader.guard)
        write(ROOT / pattern / f"{split}.json", record)
        result = record["results"]
        print(pattern, split, result["correct"], result["both_correct"], result["items"]["implied"]["matched"])


def compare():
    old = directness.ROOT
    base = json.loads((old / "attribution/dev/original.json").read_bytes())["results"]
    prior = json.loads((old / "directness/selection.json").read_bytes())
    comparison = prior["results"]["original"]["dev"]
    evidence = json.loads((old / "directness/fit.json").read_bytes())["reader_sha256"]
    outputs = {}
    flags = {}
    for pattern in PATTERNS:
        results = {}
        for split, path in SPLITS.items():
            record = json.loads((ROOT / pattern / f"{split}.json").read_bytes())
            rows = cases(path)
            results[split] = score(rows, record["answers"])
            if (results[split] != record["results"] or record["instructions"] != instructions(pattern)
                    or record["adapter_sha256"] is not None or record["split_sha256"] != digest(path)
                    or record["evidence_sha256"] != evidence or record["guard"] != prior["guard"]):
                raise ValueError("Mismatched demonstration record")
            if split == "dev":
                needs = directness.stated_needs(rows, record["answers"])
        dev = results["dev"]
        outputs[pattern] = dict(complete=dev["correct"], pairs=dev["both_correct"],
                                implied=dev["items"]["implied"]["matched"], stated_needs=needs,
                                extra=unmatched(dev), multiple=dev["multiple_correct"], empty=dev["empty_correct"],
                                abstentions=len(dev["abstained"]), controls=results["control"]["correct"])
        if pattern in ("AA", "BB"):
            flags[pattern] = (attribution.improves(base, dev) and attribution.retains_controls(results["control"])
                              and needs >= comparison["stated_needs"] and outputs[pattern]["implied"] >= 14
                              and unmatched(dev) <= unmatched(comparison["results"]))
    flags["original"] = (outputs["AA"]["complete"] > comparison["results"]["correct"]
                         and outputs["AA"]["pairs"] > comparison["results"]["both_correct"])
    for metric in ("complete", "pairs", "implied"):
        paired = outputs["AA"][metric] + outputs["BB"][metric]
        different = outputs["AB"][metric] + outputs["BA"][metric]
        flags[metric] = paired >= different if metric == "implied" else paired > different
    write(ROOT / "selection.json", dict(results=outputs, checks=flags, qualifies=all(flags.values())))
    print(outputs, flags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*PATTERNS, "check", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.action == "compare":
        compare()
    else:
        encoder = ContextReader(args.directory).encoder
        check(encoder)
        if args.action != "check":
            evaluate(encoder, args.action)
