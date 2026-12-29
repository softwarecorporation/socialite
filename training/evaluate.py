"""Score complete exchanges, their paired alternatives and replies with context removed."""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from socialite import INTENTS, SARCASM_THRESHOLD, decisions, encode, sarcasm_scores, session
from socialite.assets import CACHE, digest
from training.data import EVALUATION, groups, load, switches


def predict(model, tokenizer, turns):
    chunks = []
    for start in range(0, len(turns), 48):
        inputs = encode(tokenizer, turns[start:start + 48])
        probs, raw = model.run(["intent_probabilities", "sarcasm"], inputs)
        if (not np.isfinite(raw).all() or not np.isfinite(probs).all() or (probs < 0).any()
                or (probs > 1).any() or not np.allclose(probs.sum(1), 1, rtol=0, atol=1e-5)):
            raise ValueError("Invalid model output")
        chunks.append((decisions(probs, raw), probs, raw))
    return tuple(np.concatenate(parts) for parts in zip(*chunks))


def counts(labels, predicted):
    return {
        "rows": len(labels),
        "correct": int((predicted == labels).sum()),
        "wrong": int(((predicted != labels) & (predicted >= 0)).sum()),
        "unknown": int((predicted < 0).sum()),
        "false_literal": int(((predicted == 0) & (labels != 0)).sum()),
    }


def summarize(rows, predicted, without):
    labels = np.array([r.label for r in rows])
    right = labels == predicted
    pairs = switches(rows)
    fixed = [g for g in groups(rows) if len(g) == 2 and rows[g[0]].previous
             and rows[g[0]].previous == rows[g[1]].previous]
    result = counts(labels, predicted)
    result["switch_pairs"] = len(pairs)
    result["switch_both"] = int(right[pairs].all(1).sum())
    result["reply_pairs"] = len(fixed)
    result["reply_both"] = sum(int(right[i] and right[j]) for i, j in fixed)
    result["ambiguous_unknown"] = int((without < 0).sum())
    return result


def utility(m):
    # A wrong literal interpretation has an extra cost. Reward solving the whole contrast.
    return (m["correct"] - 0.5 * m["wrong"] - m["false_literal"] + 1.5 * m["switch_both"]
            + 0.5 * m["reply_both"] + 0.5 * m["ambiguous_unknown"])


def compare(rows, new, old):
    labels = np.array([r.label for r in rows])
    change = (new == labels).astype(int) - (old == labels).astype(int)
    false_literal = ((new == 0).astype(int) - (old == 0).astype(int)) * (labels != 0)
    pairs = switches(rows)
    complete = (new == labels)[pairs].all(1).astype(int) - (old == labels)[pairs].all(1).astype(int)
    # A switch contributes once, even in four-row scenarios with two switches.
    solved = np.zeros(len(rows), dtype=int)
    np.add.at(solved, pairs[:, 0], complete)
    # Resample the same scenarios for both models, preserving the mix of scenario types.
    strata = {}
    for unit in groups(rows):
        source = rows[unit[0]].group.split("-")[0]
        strata.setdefault(source, []).append((change[unit].sum(), false_literal[unit].sum(), solved[unit].sum()))
    rng = np.random.default_rng(932)
    totals = np.zeros((10000, 3))
    for values in strata.values():
        indices = rng.integers(len(values), size=(len(totals), len(values)))
        totals += np.asarray(values)[indices].sum(1)
    intervals = np.quantile(totals, [0.025, 0.975], axis=0)
    return {
        "gained": int((change > 0).sum()), "lost": int((change < 0).sum()),
        "difference_pp": round(100 * float(change.mean()), 2),
        "paired_95_pp": (100 * intervals[:, 0] / len(rows)).round(2).tolist(),
        "false_literal_change": int(false_literal.sum()), "false_literal_95_counts": intervals[:, 1].round(2).tolist(),
        "switch_both_change": int(complete.sum()), "switch_both_95_counts": intervals[:, 2].round(2).tolist(),
    }


def evaluate(path, rows, teacher=None):
    model = session(path)
    tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    return measure(rows, partial(predict, model, tokenizer), digest(path), teacher)


def measure(rows, classify, sha256, teacher=None):
    predicted, probs, raw = classify([(r.text, r.previous) for r in rows])
    without, _, _ = classify([(r.text, "") for r in rows])
    labels = np.array([r.label for r in rows])
    pairs = switches(rows)
    stats = summarize(rows, predicted, without[pairs[:, 0]])
    stats["sha256"] = sha256
    top = probs.argmax(1)
    stats["head_top1"] = int((top == labels).sum())
    stats["head_switch_both"] = int((top == labels)[pairs].all(1).sum())
    stats["head_false_literal"] = int(((top == 0) & (labels != 0)).sum())
    stats["head_log_loss"] = float(-np.log(probs[np.arange(len(rows)), labels]).mean())
    confidence = probs.max(1)
    confident = confidence >= 0.9
    stats["head_at_least_90"] = counts(labels[confident], top[confident])
    # Include abstentions when checking calibration of the head, before overrides.
    bins = np.minimum((confidence * 10).astype(int), 9)
    gaps = np.bincount(bins, weights=(top == labels) - confidence.astype(float))
    stats["head_ece_10"] = float(np.abs(gaps).sum() / len(labels))
    is_sarcasm = labels == INTENTS.index("sarcasm")
    detectors = {}
    if raw is not None:
        detectors["tone_sarcasm"] = sarcasm_scores(raw) >= SARCASM_THRESHOLD
    detectors["served_sarcasm"] = predicted == INTENTS.index("sarcasm")
    for name, calls in detectors.items():
        stats[name] = {"positives": int(is_sarcasm.sum()), "true_positive": int((is_sarcasm & calls).sum()),
                       "false_positive": int((~is_sarcasm & calls).sum())}
    if teacher is not None:
        # Compare forced choices separately from the reader's selective answers.
        override = detectors["tone_sarcasm"]
        for name, scores in (("qwen", teacher), ("head", probs)):
            top = scores.argmax(1)
            for key, forced in ((name, top), (f"{name}_with_tone", np.where(override, INTENTS.index("sarcasm"), top))):
                stats[key + "_top1"] = int((forced == labels).sum())
                stats[key + "_switch_both"] = int((forced == labels)[pairs].all(1).sum())
    stats["without_context"] = counts(labels, without)
    stats["context_effect"] = compare(rows, predicted, without)
    stats["switch_rows"] = counts(labels[pairs.ravel()], predicted[pairs.ravel()])
    if len(pairs):
        if np.any(without[pairs[:, 0]] != without[pairs[:, 1]]):
            raise ValueError("Identical replies produced different choices without context")
        # Some setups alone can suggest the intended label, even with no reply.
        masked, _, _ = classify([("[MASK]", rows[i].previous) for i in pairs.ravel()])
        masked_both = (masked == labels[pairs.ravel()]).reshape(-1, 2).all(1)
        stats["masked_reply_switch_both"] = int(masked_both.sum())
        stats["solved_only_with_reply"] = int(((predicted == labels)[pairs].all(1) & ~masked_both).sum())
        # Keep the mix of setups but take each one from a different scenario.
        # The original labels need not be valid for the resulting conversations.
        indices = pairs.ravel()
        rng = np.random.default_rng(791)
        for _ in range(1000):
            shifted = rng.permutation(indices)
            if all(rows[i].group != rows[j].group for i, j in zip(indices, shifted)):
                break
        else:
            raise ValueError("Cannot shuffle setups between independent scenarios")
        swapped, _, _ = classify([(rows[i].text, rows[j].previous) for i, j in zip(indices, shifted)])
        stats["unrelated_context_label_matches"] = int((swapped == labels[indices]).sum())
        stats["unrelated_context_switch_both"] = int((swapped == labels[indices]).reshape(-1, 2).all(1).sum())
    invariant = [g for g in groups(rows) if len(g) == 2 and labels[g[0]] == labels[g[1]]]
    if invariant:
        stats["invariant_pairs"] = len(invariant)
        stats["invariant_both"] = int((labels == predicted)[invariant].all(1).sum())
    crossed = [g for g in groups(rows) if len(g) == 4]
    if crossed:
        # Neither the situation nor the reply alone can solve all four combinations.
        stats["crossed_scenarios"] = len(crossed)
        stats["crossed_all_four"] = int((labels == predicted)[crossed].all(1).sum())
    source = np.array([r.group.split("-")[0] for r in rows])
    stats["by_source"] = {}
    for name in np.unique(source):
        selected = source == name
        units = [g for g in groups(rows) if selected[g[0]]]
        stats["by_source"][name] = {
            **counts(labels[selected], predicted[selected]), "scenarios": len(units),
            "complete": sum(int((predicted[g] == labels[g]).all()) for g in units),
        }
    notes = np.array([not r.previous for r in rows])
    stats["notes"] = counts(labels[notes], predicted[notes])
    stats["dialogue"] = counts(labels[~notes], predicted[~notes])
    stats["dialogue_without_context"] = counts(labels[~notes], without[~notes])
    if np.any(predicted[notes] != without[notes]):
        raise ValueError("Removing context changed a standalone note")
    stats["by_label"] = {name: counts(labels[labels == i], predicted[labels == i])
                         for i, name in enumerate(INTENTS)}
    stats["macro_recall"] = float(np.mean([c["correct"] / c["rows"] for c in stats["by_label"].values() if c["rows"]]))
    return stats, predicted, without


def consensus(split, rows, predicted):
    # Require agreement with the writer on every member. Keep all rows in the main score.
    with Path("data/annotations.tsv").open(encoding="utf-8", newline="") as f:
        votes = {}
        for r in csv.DictReader(f, delimiter="\t"):
            if r["split"] != split:
                continue
            key = r["group"], int(r["member"])
            if key in votes or r["first"] not in INTENTS or r["second"] not in INTENTS:
                raise ValueError(f"Invalid annotations for {split} {key}")
            votes[key] = r["first"], r["second"]
    checked = len(votes)
    unanimous = []
    for unit in groups(rows):
        key = rows[unit[0]].group
        if (key, 1) in votes:
            checks = [votes.pop((key, n)) == (rows[i].intent,) * 2 for n, i in enumerate(unit, 1)]
            if all(checks):
                unanimous.append(unit)
    if votes:
        raise ValueError(f"Unmatched annotations in {split}")
    gold = np.array([r.label for r in rows])
    selected = [i for unit in unanimous for i in unit]
    return {"annotated_rows": checked, "unanimous_scenarios": len(unanimous),
            "complete": sum(int((predicted[g] == gold[g]).all()) for g in unanimous),
            **counts(gold[selected], predicted[selected])}


def report(split, rows, run, reference=None, readings=None, original=None):
    stats, predicted, without = run
    result = {"split": split, "split_sha256": digest(Path(f"data/{split}.tsv")), "reader": stats}
    if split in ("spoken", "stress", "test", "casual"):
        stats["consensus"] = consensus(split, rows, predicted)
    for name, key, control in (("reference", "comparison", reference), ("original", "vs_original", original)):
        if control is None:
            continue
        baseline, old, _ = control
        if "consensus" in stats:
            baseline["consensus"] = consensus(split, rows, old)
        result[name] = baseline
        result[key] = compare(rows, predicted, old)
    if readings:
        baseline, old, _ = reference
        names = (*INTENTS, "unknown")  # -1 is the abstention index
        cases = [dict(vars(row), prediction=names[p], alone=names[a], reference=names[b])
                 for row, p, a, b in zip(rows, predicted, without, old, strict=True)]
        detail = {"split_sha256": result["split_sha256"], "reader_sha256": stats["sha256"],
                  "reference_sha256": baseline["sha256"], "cases": cases}
        if original is not None:
            prior, choices, _ = original
            detail["original_sha256"] = prior["sha256"]
            for case, choice in zip(cases, choices, strict=True):
                case["original"] = names[choice]
        readings.write_text(json.dumps(detail, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=EVALUATION, default="test")
    parser.add_argument("--reader", type=Path, default=CACHE / "reader.onnx")
    parser.add_argument("--reference", type=Path, help="Another compatible six-output graph")
    parser.add_argument("--readings", type=Path, help="Write the public per-turn comparison as JSON (requires --reference)")
    parser.add_argument("--qwen", action="store_true", help="Also compare cached Qwen forced choices")
    args = parser.parse_args()
    if args.readings and not args.reference:
        parser.error("--readings requires --reference")
    rows = load(args.split)
    teacher = None
    if args.qwen:
        from training.teacher import load_scores
        teacher = load_scores(args.split)
    run = evaluate(args.reader, rows, teacher)
    reference = evaluate(args.reference, rows) if args.reference else None
    result = report(args.split, rows, run, reference, args.readings)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
