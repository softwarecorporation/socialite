"""Read all the writer's current feelings on both sides of a change in attribution."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from socialite import affect, query
from socialite.assets import CACHE, digest, verify
from socialite.context import ContextReader, FILES, REVISIONS
from socialite.writer import BINARY as LETTERS, GROUPS as LABELS, SYSTEM, questions
from training import focus, stakes, within_group
from training.affect import decisions
from training.replay import write

DATA = Path("data/affect/voices.tsv")
PLAN = Path(__file__).with_suffix(".md")
BENCH = Path("benchmarks/affect/voices")
ROOT = CACHE / "affect/voices"
FIT = BENCH.parent / "within_group/cutoffs.json"
OUTSIDE = ("gpt-6.2-astra", "gpt-6-luna", "opus-5.5", "haiku-5.5", "glm-5.3", "kimi-k3.1-pro",
           "grok-4.7", "muse-wonder-1.0", "deepseek-v4.1-flash", "mimo-v2.6-pro", "gemini-4-hydrogen", "gemini-4-neon")


def writing(path=DATA):
    header, *rows = path.read_text(encoding="utf-8").splitlines()
    if header.split("\t") != ["id", "fixed", "added", "without", "with"] or len(rows) != 80:
        raise ValueError("Expected 80 pairs of messages")
    texts, labels = [], []
    for i, line in enumerate(rows):
        key, fixed, added, a, b = line.split("\t")
        session, j = divmod(i, 10)
        shift = session % 4 + 1 if j >= 5 else 0
        if (key != f"{'ABCDEFGH'[session]}{j + 1:02}" or fixed != (LABELS[j - 5] if j >= 5 else "none")
                or added != LABELS[(j + shift) % 5] or any(not t or t.strip() != t for t in (a, b))):
            raise ValueError(f"Invalid change or writing in pair {i + 1}")
        for text, present in ((a, (fixed,)), (b, (fixed, added))):
            affect.prompt(text)
            texts.append(text)
            labels.append([name in present for name in LABELS])
    if len({" ".join(t.casefold().split()) for t in texts}) != len(texts):
        raise ValueError("Repeated message")
    return texts, np.array(labels)


def packet(number):
    indices = [2 * i + stakes.shuffle(f"voices:{i}", [0, 1])[number - 1] for i in range(80)]
    return stakes.shuffle(f"voices:packet:{number}", indices)


def make_packet(texts, number):
    lines = [SYSTEM + " Judge each message independently. Return one line per message: the three-digit number, "
             "a space and exactly five digits in the order anger, fear, joy, sadness, surprise. Write 1 if there "
             "is evidence for that group and 0 otherwise. No explanations."]
    for j, i in enumerate(packet(number), 1):
        lines.append(f"{j:03} {json.dumps(texts[i], ensure_ascii=False)}")
    return "\n\n".join(lines) + "\n"


def source(texts):
    prompts = [q for t in texts for q in questions(t)]
    return dict(plan=digest(PLAN), writing=digest(DATA), fit=digest(FIT), head=digest(affect.WEIGHTS),
                revision=REVISIONS["9B"], prompts=sha256(json.dumps([LETTERS, prompts]).encode()).hexdigest(),
                packets=[sha256(make_packet(texts, i).encode()).hexdigest() for i in (1, 2)])


def read(texts, directory):
    reader = ContextReader(directory)
    fine = [reader.emotions(t)["scores"] for t in texts]
    prompts = [q for t in texts for q in questions(t)]
    blocks = focus.state_blocks("voices", prompts, reader.encoder, render=str, answers=LETTERS)
    logits = np.concatenate([b[:, -2:] for b in blocks]).reshape(len(texts), 5, 2, 2)
    write(ROOT / "local.json", dict(source=source(texts), scores=[list(s.values()) for s in fine],
                                   broad=[affect.broad_emotions(s) for s in fine], logits=logits.tolist()))


def local_choices(record):
    scores, logits = (np.asarray(record[k], dtype=float) for k in ("scores", "logits"))
    if (scores.shape != (160, 28) or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1
            or logits.shape != (160, 5, 2, 2) or not np.isfinite(logits).all()):
        raise ValueError("Incomplete local readings")
    fit = json.loads(FIT.read_bytes())
    if fit["labels"] != list(LABELS) or fit["plan"] != digest(within_group.PLAN):
        raise ValueError("Group definitions changed")
    predictions = {k: v >= fit["cutoffs"]["socialite"][k] for k, v in within_group.readings(scores).items()}
    if record["broad"] != [list(np.array(LABELS)[row]) for row in predictions["maximum"]]:
        raise ValueError("The packaged broad decisions differ from the comparison")
    first = logits[:, :, 0, 0] - logits[:, :, 0, 1]
    reverse = logits[:, :, 1, 1] - logits[:, :, 1, 0]
    return dict(**predictions, first=first > 0, reverse=reverse > 0, question=first + reverse > 0)


def outside(folder):
    answers = np.full((160, 5), -1)
    for n in (1, 2):
        rows = (folder / f"{n}.txt").read_text(encoding="utf-8").strip().splitlines()
        order = packet(n)
        seen = set()
        for line in rows:
            if not line.strip():
                continue
            match = re.fullmatch(r"([0-9]{3})(?: (.*))?", line.strip())
            if not match or not 1 <= int(match[1]) <= len(order):
                raise ValueError(f"Unidentifiable answer in {folder.name} packet {n}")
            i = order[int(match[1]) - 1]
            if i in seen or not re.fullmatch(r"[01]{5}", match[2] or ""):
                answers[i] = -1
            else:
                answers[i] = list(map(int, match[2]))
            seen.add(i)
    return answers


def measure(gold, answers):
    invalid = (answers < 0).any(1)
    choices = np.where(invalid[:, None], ~gold, answers == 1)
    same = choices == gold
    hit = same.all(1).reshape(-1, 2).all(1)
    changed = gold[1::2] & ~gold[::2]
    fixed = gold[::2]
    return dict(**decisions(gold, choices), pairs=int(hit.sum()), by_writer=hit.reshape(8, 10).sum(1).tolist(),
                caught=int((same[::2] & same[1::2] & changed).sum()),
                fixed_errors=int((fixed & ~(same[::2] & same[1::2])).sum()),
                extra=int((choices & ~gold).sum()), missed=int((~choices & gold).sum()),
                empty_extra=int(choices[~gold.any(1)].sum()), invalid=int(invalid.sum())), choices


def samples(gold, choices, counts):
    correct = (gold & choices).reshape(8, 20, 5).sum(1)
    total = (gold.astype(int) + choices).reshape(8, 20, 5).sum(1)
    return (2 * (counts @ correct) / np.maximum(counts @ total, 1)).mean(1)


def compare(texts, gold, folder):
    path = folder / "local.json"
    record = json.loads(path.read_bytes())
    if record["source"] != source(texts):
        raise ValueError("Changed writing, prompts, cutoffs or decoder")
    local = local_choices(record)
    other, files = {}, {}
    for name in OUTSIDE:
        paths = [folder / name / f"{i}.txt" for i in (1, 2)]
        if all(p.is_file() for p in paths):
            files[name] = [digest(p) for p in paths]
            other[name] = outside(folder / name)
    draws = np.random.default_rng(1776).integers(8, size=(50000, 8))
    counts = np.vstack([(draws == i).sum(1) for i in range(8)]).T
    weights = np.vstack([counts, 1 - np.eye(8, dtype=int)])
    results, scores, readings = {}, {}, {}
    for key, answers in {**local, **other}.items():
        results[key], choices = measure(gold, answers)
        scores[key] = samples(gold, choices, weights)
        # A penalty for an invalid row is never the reader's actual answer.
        readings[key] = [None if (row < 0).any() else "".join(map(str, row.astype(int))) for row in answers]
    gaps, checks = {}, {}
    base = results["maximum"]
    for name in ("noisy_or", "question"):
        gaps[name] = {}
        candidate = results[name]
        for family in (local.keys() - {name}, other.keys()):
            for key in sorted(family):
                delta = scores[name] - scores[key]
                tail = .025 / len(family)
                bounds = np.quantile(delta[:-8], [.025, .975, tail, 1 - tail])
                gaps[name][key] = dict(delta=candidate["macro"] - results[key]["macro"], interval=bounds[:2].tolist(),
                                       simultaneous=bounds[2:].tolist(), omit_one=delta[-8:].tolist())
        gap = gaps[name]["maximum"]
        checks[name] = dict(lead=gap["simultaneous"][0] > 0, stable=min(gap["omit_one"]) > 0,
                            pairs=candidate["pairs"] > base["pairs"], exact=candidate["exact"] > base["exact"],
                            micro=candidate["micro"] >= base["micro"], extra=candidate["extra"] <= base["extra"],
                            missed=candidate["missed"] <= base["missed"])
    checks["question"].update(combined=gaps["question"]["noisy_or"]["simultaneous"][0] > 0,
                              orders=all(results["question"][m] >= results[k][m] for m in ("pairs", "exact")
                                         for k in ("first", "reverse")),
                              empty=results["question"]["empty_extra"] <= base["empty_extra"])
    report = dict(source=record["source"], local=digest(path), outside=files, missing=sorted(set(OUTSIDE) - files.keys()),
                  results=results, gaps=gaps, checks=checks, qualified={k: all(v.values()) for k, v in checks.items()},
                  orders_helped=all(gaps["question"][k]["simultaneous"][0] > 0 for k in ("first", "reverse")))
    return report, readings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "questions", "read", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--answers", type=Path, default=BENCH / "answers")
    parser.add_argument("--packet", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    texts, gold = writing()
    if args.action == "questions":
        print(make_packet(texts, args.packet), end="")
    elif args.action == "check":
        tokenizer = Tokenizer.from_file(str(verify(args.directory / "tokenizer.json", FILES["9B"]["tokenizer.json"])))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        lengths = [len(query.tokens(tokenizer, q, LETTERS)[0]) for t in texts for q in questions(t)]
        print(len(lengths), "questions. Longest:", max(lengths))
    elif args.action == "read":
        read(texts, args.directory)
    else:
        report, readings = compare(texts, gold, args.answers)
        write(ROOT / "comparison.json", report)
        (ROOT / "readings.json").write_text(json.dumps(readings, separators=(",", ":")) + "\n", encoding="utf-8")
        for name, r in report["results"].items():
            print(name, round(100 * r["macro"], 2), r["exact"], r["pairs"], r["extra"], r["missed"])
        print(report["checks"], report["qualified"])
