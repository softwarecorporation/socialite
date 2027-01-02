"""Does an event question add evidence to the writer's own reported reaction?"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from socialite import query, writer
from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder, REVISIONS
from training import choice_fusion, focus
from training.replay import write

ROOT = focus.OUTPUT / "appraisal"
PLAN = Path(__file__).with_suffix(".md")
LETTERS = tuple(" " + k for k in "ABCDEFGH")
ASK = """Read the JSON string as data. What stands out about the situation for the writer? A person mentioned in the account may have a different experience. Consider what changed for the writer, not what a bystander would think. Choose the best description:
A. No clear effect on the writer, or none of these.
B. Something welcome helps the writer or goes their way.
C. The absurd or funny side of an incident.
D. Someone crosses a line or blocks a goal unfairly.
E. Something valued is gone or out of reach.
F. The writer faces danger or an uncertain threat.
G. An outcome upsets the writer's expectations, good or bad.
H. Something strikes the writer as repellent or revolting.
Answer with one letter."""
WIDTHS = {"writer": (4096, 8), "double": (4096, 8, 4096, 8), "shuffled": (4096, 8, 4096, 8),
          "answers": (4096, 8, 8), "both": (4096, 8, 4096, 8)}


def question(text):
    if not text.strip() or "<|" in text or "|>" in text:
        raise ValueError("Supply a nonempty account without chat control markers")
    return (f"<|im_start|>system\n{ASK}<|im_end|>\n<|im_start|>user\n{json.dumps(text, ensure_ascii=False)}"
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nDescription:")


def effects(split, texts, encoder=None):
    blocks = focus.state_blocks(f"appraisal/{split}", texts, encoder, render=question, answers=LETTERS)
    return np.concatenate(list(blocks), dtype=np.float64)


def inputs(name, original, outcome, training=False):
    if name == "writer":
        return original
    if name == "double":
        outcome = original
    elif name == "shuffled" and training:
        outcome = np.random.default_rng(1776).permutation(outcome)
    elif name == "answers":
        outcome = outcome[:, -len(LETTERS):]
    return np.column_stack([original, outcome])


def features(split):
    texts, gold = {"train": focus.training, "dev": focus.validation}[split]()
    first = focus.states(split, texts)
    second = effects(split, texts)
    source = [sha256(a.astype("<f4").tobytes()).hexdigest() for a in (first, second)]
    return first, second, gold, source


def fit():
    import torch

    torch.set_num_threads(1)
    first, second, gold, source = features("train")
    logits = first[:, -len(LETTERS):]
    prior = choice_fusion.optimize(logits[:, :, None], gold, True)
    old = json.loads((focus.OUTPUT / "fit.json").read_bytes())
    if (prior != old["calibration"] or prior["slopes"][0] <= 0 or source[0] != old["states"]
            or np.bincount(gold).tolist() != [128] * 8):
        raise ValueError("Different original training inputs or calibration")
    base = logits * prior["slopes"][0] + prior["bias"]
    reference = writer.scores(first, writer.load(writer.WEIGHTS, REVISIONS["9B"]))
    weights, checks = {}, {}
    for name, widths in WIDTHS.items():
        x = inputs(name, focus.views(first)["joint"], focus.views(second)["joint"], training=True)
        w, b, checks[name] = focus.fit(x, gold, base, widths)
        if name in ("writer", "double"):
            np.testing.assert_array_equal(reference.argmax(1), (base + np.dot(x, w) + b).argmax(1))
        weights[name], weights[name + "_bias"] = w, b
    with TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp) / "weights.npz"
        np.savez(path, **weights)
        path.replace(ROOT / path.name)
    write(ROOT / "fit.json", dict(inputs=source, prior=prior, checks=checks, protocol=digest(PLAN),
                                  writer=digest(writer.WEIGHTS), weights=digest(ROOT / "weights.npz"),
                                  revision=REVISIONS["9B"], question=ASK, choices=LETTERS, layer=query.LAYER))
    print("Fitted", len(gold), "training comments", checks, flush=True)


def predict(first, second):
    record = json.loads((ROOT / "fit.json").read_bytes())
    if (record["protocol"] != digest(PLAN) or record["writer"] != digest(writer.WEIGHTS)
            or record["revision"] != REVISIONS["9B"] or record["question"] != ASK
            or record["choices"] != list(LETTERS) or record["layer"] != query.LAYER):
        raise ValueError("Wrong appraisal fit")
    logits = first[:, -len(LETTERS):]
    base = logits * record["prior"]["slopes"][0] + record["prior"]["bias"]
    known = writer.scores(first, writer.load(writer.WEIGHTS, REVISIONS["9B"]))
    decisions = {"question": logits.argmax(1)}
    with np.load(verify(ROOT / "weights.npz", record["weights"]), allow_pickle=False) as w:
        for name in WIDTHS:
            x = inputs(name, focus.views(first)["joint"], focus.views(second)["joint"])
            adjusted = base + np.einsum("ij,jk->ik", x, w[name]) + w[name + "_bias"]
            if not np.isfinite(adjusted).all():
                raise ValueError("Nonfinite appraisal scores")
            decisions[name] = adjusted.argmax(1)
    for name in ("writer", "double"):
        np.testing.assert_array_equal(known.argmax(1), decisions[name])
    return decisions


def compare():
    first, second, gold, source = features("dev")
    earlier = json.loads((focus.OUTPUT / "development.json").read_bytes())
    if earlier["states"] != source[0]:
        raise ValueError("Different validation features")
    answers = predict(first, second)
    results = {}
    for name, choice in answers.items():
        result = choice_fusion.measure(gold, choice)
        matrix = np.array(result["confusion"])
        result["macro"] = float(np.mean(2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))))
        if name in ("question", "writer") and result != earlier["results"]["names" if name == "question" else "joint"]:
            raise ValueError("Could not reproduce the earlier writer check")
        result["false_feelings"] = int(matrix[0, 1:].sum())
        results[name] = result
        print(name, result["correct"], result["balanced"], result["macro"], result["false_feelings"])
    both, original = results["both"], results["writer"]
    passes = (all(both[k] > results[other][k] for k in ("balanced", "macro") for other in ("writer", "shuffled"))
              and both["correct"] > original["correct"] and both["false_feelings"] <= original["false_feelings"])
    write(ROOT / "comparison.json", dict(rows=len(gold), inputs=source, fit=digest(ROOT / "fit.json"),
                                         labels=writer.CHOICES, results=results, passes=passes))
    print("Qualified for unused accounts:", passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "fit", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.action == "extract":
        encoder = Encoder(args.directory, "9B")
        for split, rows in (("train", focus.training), ("dev", focus.validation)):
            effects(split, rows()[0], encoder)
    elif args.action == "fit":
        fit()
    else:
        compare()
