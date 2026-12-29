"""Ask the same binary question about each call and score complete, paired responses."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from socialite import INTENTS, session
from socialite.assets import CACHE, digest
from training.data import load
from training.evaluate import predict

QUESTION = """Did speaker A mean the last line as said? Read each conversation independently.
J = not meant as said (joking, teasing, sarcasm, a pretend plan or playful exaggeration).
S = meant seriously (including an unusual but genuine plan, request or assertion).
Only the preceding turns and the target are available. Judge the target, not the mood of the conversation.
For each case, return its three-digit number, a space and one letter, J or S. Give one answer per line."""


def ordered(split):
    rows = load(split)
    if len({r.group for r in rows}) != len(rows) or {r.intent for r in rows} != {"literal", "joke", "sarcasm"}:
        raise ValueError("Expected one target per call, either serious, joking or sarcastic")
    return sorted(rows, key=lambda r: hashlib.sha256(f"call:{r.group}".encode()).digest())


def questions(rows):
    return "".join(f"{i:03}  {r.previous}  =>  A: {r.text}\n" for i, r in enumerate(rows, 1))


def answers(text, size):
    labels = {}
    for line in text.splitlines():
        key, label = line.split()
        if key in labels or label not in ("J", "S"):
            raise ValueError(f"Duplicate case or invalid response: {line}")
        labels[key] = label == "J"
    keys = [f"{i:03}" for i in range(1, size + 1)]
    if labels.keys() != set(keys):
        raise ValueError(f"Missing or unexpected cases: {sorted(labels.keys() ^ set(keys))}")
    return np.array([labels[k] for k in keys])


def binary(probabilities):
    playful = probabilities[:, INTENTS.index("joke")] + probabilities[:, INTENTS.index("sarcasm")]
    return playful > probabilities[:, INTENTS.index("literal")]


def metrics(gold, calls, reference=None):
    if calls.shape != gold.shape or not gold.any() or gold.all():
        raise ValueError("Both classes and one decision per call are required")
    correct = gold == calls
    jokes = int(correct[gold].sum())
    serious = int(correct[~gold].sum())
    score = (jokes / int(gold.sum()) + serious / int((~gold).sum())) / 2
    result = {"jokes_caught": jokes, "serious_correct": serious, "balanced": score}
    if reference is not None:
        delta = correct.astype(int) - (gold == reference).astype(int)
        rng = np.random.default_rng(907)
        draws = np.zeros(10_000)
        for subset in (delta[gold], delta[~gold]):
            draws += 50 * rng.choice(subset, size=(len(draws), len(subset))).mean(1)
        result.update(difference_pp=round(float(50 * (delta[gold].mean() + delta[~gold].mean())), 2),
                      paired_95_pp=np.quantile(draws, [0.025, 0.975]).round(2).tolist(),
                      gained=int((delta > 0).sum()), lost=int((delta < 0).sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("calls", "call_dev"), default="calls")
    parser.add_argument("--questions", action="store_true", help="Print unlabelled examples in the comparison order")
    parser.add_argument("--reader", type=Path, default=CACHE / "reader.onnx")
    parser.add_argument("--reference", type=Path, nargs="*", default=[], help="Other local ONNX readers")
    parser.add_argument("--responses", type=Path, nargs="*", default=[], help="One plain text file per model")
    args = parser.parse_args()
    split = f"contrast/{args.split}"
    rows = ordered(split)
    if args.questions:
        print(QUESTION, "\n", questions(rows), sep="\n", end="")
        return
    gold = np.array([r.intent != "literal" for r in rows])
    tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    results = {}
    selected = None
    for path in (args.reader, *args.reference):
        model = session(path)
        for mode in ("full", "last", "alone"):
            turns = [(r.text, {"full": r.previous, "last": r.previous.rsplit(" | B: ", 1)[-1], "alone": ""}[mode])
                     for r in rows]
            _, probs, _ = predict(model, tokenizer, turns)
            calls = binary(probs)
            name = f"{path.stem}/{mode}"
            if name in results:
                raise ValueError("Use different filenames for each model")
            if selected is None:
                selected = calls
            results[name] = {"sha256": digest(path), "decisions": calls}
    for path in args.responses:
        if path.stem in results:
            raise ValueError(f"Duplicate model: {path.stem}")
        results[path.stem] = {"sha256": digest(path), "decisions": answers(path.read_text(), len(rows))}
    for run in results.values():
        calls = run["decisions"]
        run.update(metrics(gold, calls), decisions="".join(np.where(calls, "J", "S")))
        if calls is not selected:
            run["reader_minus_model"] = metrics(gold, selected, calls)
    print(json.dumps({"split": split, "split_sha256": digest(Path(f"data/{split}.tsv")),
                      "question": QUESTION, "jokes": int(gold.sum()), "serious": int((~gold).sum()),
                      "order": [r.group for r in rows], "models": results}, indent=2))


if __name__ == "__main__":
    main()
