"""Ask the same binary question about each call and score complete, paired responses."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from socialite import INTENTS, session
from socialite.assets import CACHE, digest
from training.data import REPLICATION, groups, load
from training.evaluate import predict

QUESTION = """Did speaker A mean the last line as said? Read each conversation independently.
J = not meant as said (joking, teasing, sarcasm, a pretend plan or playful exaggeration).
S = meant seriously (including an unusual but genuine plan, request or assertion).
Only the preceding turns and the target are available. Judge the target, not the mood of the conversation.
For each case, return its three-digit number, a space and one letter, J or S. Give one answer per line."""


def ordered(split):
    rows = load(split)
    if split == "replication/crossed":
        return rows  # Each group has two replies in the same two histories.
    if Path(split).name in ("history", "history_dev"):
        # Each blind session gets just one of the two possible histories per reply.
        halves = [[], []]
        for i, j in groups(rows):
            side = hashlib.sha256(rows[i].group.encode()).digest()[0] % 2
            halves[side].append(rows[i])
            halves[1 - side].append(rows[j])
        return [r for half in halves for r in sorted(half, key=lambda r: hashlib.sha256(r.previous.encode()).digest())]
    if len({r.group for r in rows}) != len(rows) or {r.intent for r in rows} != {"literal", "joke", "sarcasm"}:
        raise ValueError("Expected one target per call, either serious, joking or sarcastic")
    return sorted(rows, key=lambda r: hashlib.sha256(f"call:{r.group}".encode()).digest())


def questions(rows, start=1):
    return "".join(f"{i:03}  {r.previous}  =>  A: {r.text}\n" for i, r in enumerate(rows, start))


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


def conditions(rows):
    yield "full", [(r.text, r.previous) for r in rows]
    yield "last", [(r.text, r.previous.rsplit(" | B: ", 1)[-1]) for r in rows]
    yield "alone", [(r.text, "") for r in rows]


def metrics(gold, calls, reference=None, units=None):
    if gold.ndim != 1 or gold.dtype != bool or not gold.any() or gold.all():
        raise ValueError("Both classes and one decision per call are required")
    for run in (calls, reference):
        if run is not None and (run.shape != gold.shape or run.dtype != bool):
            raise ValueError("Expected one binary decision per call")
    correct = gold == calls
    jokes = int(correct[gold].sum())
    serious = int(correct[~gold].sum())
    score = (jokes / int(gold.sum()) + serious / int((~gold).sum())) / 2
    result = {"jokes_caught": jokes, "serious_correct": serious, "balanced": score}
    if units is not None:
        if (units.ndim != 2 or units.shape[1] not in (2, 4)
                or not np.array_equal(np.sort(units.ravel()), np.arange(len(gold)))):
            raise ValueError("Every call must belong to exactly one pair or four-way scenario")
        pairs = units.reshape(-1, 2)
        if not (gold[pairs].sum(1) == 1).all():
            raise ValueError("Each pair must contain one playful and one serious reading")
        result.update(pairs=len(pairs), both_correct=int(correct[pairs].all(1).sum()))
        if units.shape[1] == 4:
            if (gold[units[:, 0]] == gold[units[:, 2]]).any():
                raise ValueError("The two replies must have opposite readings in each history")
            result.update(crossed_scenarios=len(units), crossed_all_four=int(correct[units].all(1).sum()),
                          constant_grids=int((calls[units] == calls[units[:, :1]]).all(1).sum()))
    if reference is not None:
        delta = correct.astype(int) - (gold == reference).astype(int)
        rng = np.random.default_rng(907)
        if units is not None:
            # Both replies in a four-way scenario depend on the same two histories.
            draws = 100 * rng.choice(delta[units].mean(1), size=(10_000, len(units))).mean(1)
        else:
            draws = np.zeros(10_000)
            for subset in (delta[gold], delta[~gold]):
                draws += 50 * rng.choice(subset, size=(len(draws), len(subset))).mean(1)
        result.update(difference_pp=round(float(50 * (delta[gold].mean() + delta[~gold].mean())), 2),
                      paired_95_pp=np.quantile(draws, [0.025, 0.975]).round(2).tolist(),
                      gained=int((delta > 0).sum()), lost=int((delta < 0).sum()))
    return result


def score(split, rows, results, responses):
    gold = np.array([r.intent != "literal" for r in rows])
    primary = next(iter(results))
    selected = results[primary]["decisions"]
    units = None
    if Path(split).name in ("history", "history_dev") or split == "replication/crossed":
        positions = {}
        for i, row in enumerate(rows):
            positions.setdefault(row.group, []).append(i)
        units = np.array(list(positions.values()))
    for path in responses:
        if path.stem in results:
            raise ValueError(f"Duplicate model: {path.stem}")
        results[path.stem] = {"sha256": digest(path), "decisions": answers(path.read_text(), len(rows))}
    if "judge/native" in results:
        native, fitted = results["judge/native"], results["judge/fitted"]
        margins = np.asarray(native["j_minus_s"])
        if not np.isfinite(margins).all() or not np.array_equal(margins > 0, native["decisions"]):
            raise ValueError("Qwen's next-letter scores disagree with its decisions")
        fitted["fitted_minus_native"] = metrics(gold, fitted["decisions"], native["decisions"], units)
    grounded = results["grounded/full"]["decisions"] if "grounded/full" in results else None
    for name, run in results.items():
        calls = run["decisions"]
        run.update(metrics(gold, calls, units=units), decisions="".join(np.where(calls, "J", "S")))
        if units is not None and name.endswith(("/last", "/alone")):
            pairs = units.reshape(-1, 2)
            if (calls[pairs[:, 0]] != calls[pairs[:, 1]]).any():
                raise ValueError(f"{name} gave different answers to the same ending")
        # Only the dedicated classifier returns probabilities over these two choices.
        if "playful_probability" in run:
            p = np.asarray(run["playful_probability"])
            if not ((0 <= p) & (p <= 1)).all() or not np.array_equal(p > 0.5, calls):
                raise ValueError(f"{name} probabilities disagree with the call decisions")
            confident = np.maximum(p, 1 - p) >= 0.9
            run.update(brier=float(np.square(p - gold).mean()), at_least_90=int(confident.sum()),
                       correct_at_least_90=int((confident & (calls == gold)).sum()))
        if name != primary:
            run["reader_minus_model"] = metrics(gold, selected, calls, units)
        if grounded is not None and not name.startswith("grounded/"):
            run["grounded_minus_model"] = metrics(gold, grounded, calls, units)
    return {"split": split, "split_sha256": digest(Path(f"data/{split}.tsv")),
            "question": QUESTION, "jokes": int(gold.sum()), "serious": int((~gold).sum()),
            "cases": [vars(r) for r in rows], "primary": primary, "models": results}


def compact(rows, paths):
    tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    results = {}
    for path in paths:
        model = session(path)
        sha256 = digest(path)
        for mode, turns in conditions(rows):
            _, probs, _ = predict(model, tokenizer, turns)
            name = f"{path.stem}/{mode}"
            if name in results:
                raise ValueError("Use different filenames for each model")
            results[name] = {"sha256": sha256, "decisions": binary(probs)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("calls", "call_dev", "history", "history_dev", *REPLICATION), default="calls")
    parser.add_argument("--questions", action="store_true", help="Print unlabelled examples in the comparison order")
    parser.add_argument("--half", type=int, choices=(1, 2), help="Print one blind session of the history test")
    parser.add_argument("--reader", type=Path, default=CACHE / "reader.onnx")
    parser.add_argument("--reference", type=Path, nargs="*", default=[], help="Other local ONNX readers")
    parser.add_argument("--responses", type=Path, nargs="*", default=[], help="One plain text file per model")
    args = parser.parse_args()
    split = args.split if "/" in args.split else f"contrast/{args.split}"
    rows = ordered(split)
    if args.half and not (args.questions and Path(split).name.startswith("history")):
        parser.error("Use --half with --questions on a history split")
    if args.questions:
        size = len(rows) // 2 if args.half else len(rows)
        start = size if args.half == 2 else 0
        print(QUESTION, "\n", questions(rows[start:start + size], start + 1), sep="\n", end="")
        return
    results = compact(rows, (args.reader, *args.reference))
    print(json.dumps(score(split, rows, results, args.responses), indent=2))


if __name__ == "__main__":
    main()
