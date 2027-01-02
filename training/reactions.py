"""Give the event-first reader an account of what each feeling would mean."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from socialite import query
from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder, FILES, REVISIONS
from training import emobench, emobench_score, focus, stakes, stakes_reader
from training.replay import write

ROOT = stakes.ROOT / "reactions"
BASE = stakes.BENCH / "answers/local.jsonl"
PLAN = Path(__file__).with_suffix(".md")
ORIGINAL = ("free", "reverse_greedy", "combined")
CONTROLS = ("names", "descriptions", "first", "no_hint", "ending")
CHANGES = {
    "relief": "A problem they feared has passed or a burden has been lifted.",
    "gratitude": "Someone chose to help them or did something kind for them.",
    "pride": "Something they worked for has gone well and they can take credit for it.",
    "worry": "They now face a risk or an uncertain outcome that could harm them.",
    "disappointment": "Something they hoped for has fallen through or fallen short.",
    "anger": "Someone treated them unfairly, broke a commitment or violated a boundary.",
}


def questions(text, name, emotions, event, form):
    choices = [e if form == "names" else CHANGES[e] if form == "descriptions" else f"{e}: {CHANGES[e]}"
               for e in emotions]
    for i in range(6):
        content = stakes.question(text, name, choices[i:] + choices[:i], reverse=form != "no_hint", event=event)
        yield (f"<|im_start|>system\n{stakes.SYSTEM}<|im_end|>\n<|im_start|>user\n{content}"
               "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def inputs(rows):
    with BASE.open(encoding="utf-8") as f:
        for i, (item, line) in enumerate(zip(stakes_reader.inputs(rows), f, strict=True)):
            _, field, orders, batches, key = item
            record = json.loads(line)
            if record["inputs"] != key or record["digest"] != emobench.checksum(record["answers"]):
                raise ValueError("Original input or reading changed")
            first, *given_event = record["answers"][0]["reverse"]
            pick = int(np.argmax(first))
            row = rows[i // 3]
            names, events = orders[0]
            text = row["ending"] if field == "ending" else row[field] + " " + row["ending"]
            forms = ("ending",) if field == "ending" else ("names", "descriptions", "both", "no_hint")
            for form in forms:
                prompts = list(questions(text, row["name"], names, events[pick], form))
                if form == "names" and prompts[0] != batches[0][1][pick + 1][0]:
                    raise ValueError("Unmatched event-first question")
                yield form, pick, prompts, given_event[pick]


def compare(rows, tasks, scores):
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (len(tasks), 6, 6) or not np.isfinite(values).all():
        raise ValueError("Expected six finite scores in all six orders")
    earlier = stakes_reader.replay(rows, BASE)
    choices = defaultdict(list, {k: earlier[k] for k in ORIGINAL})
    for (form, event, _, reference), ballot in zip(tasks, values, strict=True):
        if form == "names" and not np.array_equal(ballot[0], reference):
            raise ValueError("Original letter scores did not replay")
        aligned = [np.roll(v, i) for i, v in enumerate(ballot)]
        reaction = int(np.argmax(np.mean(aligned, axis=0)))
        choices[form].extend([(reaction, event)] * (2 if form == "ending" else 1))
        if form == "both":
            choices["first"].append((int(np.argmax(ballot[0])), event))
    expected = []
    for row in rows:
        names, events = stakes.orders(row)[0]
        for side in "ab":
            expected.append((names.index(row["emotion_" + side]), events.index(row[row["cause_" + side]])))
    results, hits = {}, {}
    for name, answers in choices.items():
        results[name], hits[name] = stakes.measure(np.array(expected), answers)
        results[name]["decisions"] = [list(map(int, pair)) for pair in answers]
    if results["ending"]["pairs"] or choices["ending"][::2] != choices["ending"][1::2]:
        raise ValueError("The ending alone distinguished two versions")
    groups = np.array([r["id"][0] for r in rows])
    gaps = {}
    for family in (ORIGINAL, CONTROLS):
        gaps.update(emobench_score.gaps(groups, hits["both"], {k: hits[k] for k in family}))
    for name, gap in gaps.items():
        delta = hits["both"] - hits[name]
        gap["omit_one"] = [float(delta[groups != g].mean()) for g in np.unique(groups)]
    r = results["both"]
    checks = dict(pairs=r["pairs"] >= 36, stories=r["stories"] >= 82,
                  stable=all(a <= b for a, b in zip(r["changed_fixed_field"],
                                                   results["reverse_greedy"]["changed_fixed_field"], strict=True)))
    for name in (*ORIGINAL, "names"):
        checks[name] = (r["pairs"] > results[name]["pairs"] and r["stories"] > results[name]["stories"]
                        and min(gaps[name]["omit_one"]) > 0)
    return dict(results=results, gaps=gaps, checks=checks, qualified=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "read", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--answers", type=Path, default=stakes.BENCH / "reactions/answers.json")
    args = parser.parse_args()
    rows = stakes.writing()
    tasks = list(inputs(rows))
    prompts = [s for _, _, group, _ in tasks for s in group]
    letters = emobench.LETTERS[:6]
    source = dict(plan=digest(PLAN), writing=digest(stakes.WRITING), original=digest(BASE), revision=REVISIONS["9B"],
                  prompts=emobench.checksum([letters, prompts]))
    if args.action == "check":
        tokenizer = Tokenizer.from_file(str(verify(args.directory / "tokenizer.json", FILES["9B"]["tokenizer.json"])))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        longest = max(len(query.tokens(tokenizer, p, letters)[0]) for p in prompts)
        print(len(prompts), "questions. Longest:", longest, source)
    elif args.action == "read":
        blocks = focus.state_blocks("reactions", prompts, Encoder(args.directory, "9B"), render=str, answers=letters)
        values = np.concatenate([x[:, -6:].copy() for x in blocks]).reshape(len(tasks), 6, 6)
        write(ROOT / "answers.json", dict(source=source, scores=values.tolist()))
    else:
        record = json.loads(args.answers.read_bytes())
        if record["source"] != source:
            raise ValueError("Different questions or decoder")
        report = compare(rows, tasks, record["scores"])
        write(ROOT / "comparison.json", dict(source=source, answers=digest(args.answers), **report))
        print({k: [v["pairs"], v["stories"], v["emotion"], v["cause"]] for k, v in report["results"].items()})
        print(report["checks"], "qualified:", report["qualified"])
