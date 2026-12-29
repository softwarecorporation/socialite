"""Test the upstream tasks separately. Neither source has eleven-way intent labels."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from socialite import INTENTS, SARCASM_THRESHOLD, decisions, encode, sarcasm_scores, session
from socialite.assets import CACHE, digest
from training.contrasts import figure_rows, references, tone_rows
from training.data import CONTRAST_TRAINING, TRAINING, keys, load
from training.evaluate import predict


def evaluate(path):
    tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    reader = session(path)
    base = session(CACHE / "model.opt.onnx")
    names = [output.name for output in base.get_outputs()]
    errors = dict.fromkeys(names, 0.0)
    report = {"sha256": digest(path), "max_absolute_difference": errors}

    # Exclude repeated setups as well as repeated replies from the disjoint score.
    # This can only check the inputs to our own fits, not upstream pretraining.
    seen = set()
    for split in (*TRAINING, *CONTRAST_TRAINING):
        for row in load(split):
            for text in (row.text, row.previous):
                seen.update(keys(tokenizer, text))
    for _, _, pairs in references(tokenizer, ("tone", "figures")):
        for pair in pairs:
            for turn in pair:
                for text in turn:
                    seen.update(keys(tokenizer, text))

    tests = defaultdict(list)
    for name, item, votes, turn in tone_rows():
        if item["split"] == "test":
            tests[name].append((turn, votes["label"]))
    for name, rows in tests.items():
        turns, labels = zip(*rows)
        gold = np.asarray(labels, dtype=bool)
        disjoint = np.array([all(seen.isdisjoint(keys(tokenizer, s)) for s in turn if s) for turn in turns])
        calls = []
        for start in range(0, len(turns), 48):
            inputs = encode(tokenizer, list(turns[start:start + 48]))
            outputs = reader.run(names + ["intent_probabilities"], inputs)
            for key, original, actual in zip(names, base.run(names, inputs), outputs[:-1], strict=True):
                np.testing.assert_allclose(actual, original, rtol=1e-5, atol=2e-5, err_msg=key)
                errors[key] = max(errors[key], float(np.max(np.abs(original - actual))))
            raw, probs = outputs[-2:]
            calls.append((sarcasm_scores(raw) >= SARCASM_THRESHOLD,
                          decisions(probs, raw) == INTENTS.index("sarcasm")))
        report[name] = {"total": len(turns), "disjoint": int(disjoint.sum()),
                        "sarcastic": int((gold & disjoint).sum())}
        for method, chunks in zip(("tone", "served"), zip(*calls)):
            positive = np.concatenate(chunks) & disjoint
            report[name][method] = {"true_positive": int((positive & gold).sum()),
                                    "false_positive": int((positive & ~gold).sum())}

    # Fig-QA test labels are hidden. A preference for the metaphor over *either*
    # ending, including the distractor, is not evidence of choosing its meaning.
    turns = []
    for row in figure_rows("dev"):
        correct, wrong = ("ending1", "ending2") if row["labels"] == "0" else ("ending2", "ending1")
        triple = [row["startphrase"], row[correct], row[wrong]]
        if all(seen.isdisjoint(keys(tokenizer, text)) for text in triple):
            turns.extend((text, "") for text in triple)
    _, probabilities, _ = predict(reader, tokenizer, turns)
    metaphor, intended, distractor = probabilities[:, INTENTS.index("figurative")].reshape(-1, 3).T
    report["fig_qa_dev"] = {"triples": len(metaphor), "above_intended": int((metaphor > intended).sum()),
                            "above_distractor": int((metaphor > distractor).sum())}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=CACHE / "reader.onnx")
    print(json.dumps(evaluate(parser.parse_args().reader), indent=2))
