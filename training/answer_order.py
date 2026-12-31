"""Measure how often one frozen decoder changes its mind under an option reversal."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from socialite.assets import CACHE, verify
from socialite.context import REVISIONS
from training import eight
from training.choice_fusion import OUTPUT, panel
from training.neutral import FROZEN
from training.replay import write

RESULTS = OUTPUT / "answer-order"
ARMS = ("original", "position", "letter", "both")
LIMIT = 512


def question(arm):
    if arm not in ARMS:
        raise ValueError("Unknown order")
    first, choices, last = eight.QUESTION.splitlines()
    names = [part.split(" = ")[1] for part in choices.removesuffix(".").split(", ")]
    if tuple(name.split()[0] for name in names) != eight.CHOICES:
        raise ValueError("Changed answer descriptions")
    indices = list(range(len(names)))
    if arm in ("letter", "both"):
        indices.reverse()
    entries = [f"{eight.LETTERS[i]} = {name}" for i, name in zip(indices, names, strict=True)]
    if arm in ("position", "both"):
        entries.reverse()
    return "\n".join((first, ", ".join(entries) + ".", last)), indices


def validation():
    texts, keep, gold, groups, _ = panel("dev")
    texts = [t for t, ok in zip(texts, keep, strict=True) if ok]
    source = json.loads(verify(OUTPUT / "selection.json", FROZEN).read_bytes())["sha256"]
    path = verify(OUTPUT / "baselines-dev.npz", source["baselines"])
    with np.load(path, allow_pickle=False) as data:
        if (len(gold) != 2312 or data["labels"].tolist() != list(eight.CHOICES)
                or str(data["qwen_revision"]) != REVISIONS["9B"] or str(data["questions"]) != source["questions"]
                or sha256(eight.questions(texts).encode()).hexdigest() != source["questions"]):
            raise ValueError("Changed validation set or reader")
        original = data["qwen"]
    return texts, gold, groups, original


def sample():
    texts, gold, groups, original = validation()
    first = {}
    for i, key in enumerate(groups):
        first.setdefault(key, i)
    keys = sorted(first, key=lambda k: sha256(b"socialite-order:" + k).digest())[:LIMIT]
    if len(keys) != LIMIT:
        raise ValueError("Missing distinct validation rows")
    indices = [first[k] for k in keys]
    return [texts[i] for i in indices], gold[indices], original[indices], sha256(b"".join(keys)).hexdigest()


def run(arm, directory):
    texts, _, original, key = sample()
    prompt, _ = question(arm)
    if arm == "original":
        if prompt != eight.QUESTION:
            raise ValueError("Original question changed")
        rows = [0, LIMIT // 2, LIMIT - 1]
        np.testing.assert_array_equal(eight.qwen([texts[i] for i in rows], directory, prompt), original[rows])
        return
    values = eight.qwen(texts, directory, prompt)
    RESULTS.mkdir(exist_ok=True, parents=True)
    np.savez(RESULTS / f"{arm}.npz", sample=key, prompt=prompt, revision=REVISIONS["9B"], values=values)


def compare(truth, logits):
    if (set(logits) != set(ARMS) or not np.isin(truth, range(8)).all()
            or any(v.shape != (len(truth), 8) or not np.isfinite(v).all() for v in logits.values())):
        raise ValueError("Incomplete answers")
    tied, choices, cells, pairs = {}, {}, {}, {}
    for name in ARMS:
        prompt, order = question(name)
        scores = logits[name][:, order]
        choices[name] = scores.argmax(1)
        tied[name] = (scores == scores.max(1, keepdims=True)).sum(1) > 1
        cells[name] = dict(correct=int(sum(choices[name] == truth)), ties=int(sum(tied[name])),
                           counts=np.bincount(choices[name], minlength=8).tolist(),
                           prompt_sha256=sha256(prompt.encode()).hexdigest())
    for a, b in combinations(ARMS, 2):
        ok = ~(tied[a] | tied[b])
        changed = choices[a] != choices[b]
        pairs[f"{a}:{b}"] = dict(changed=int(changed.sum()), untied=int(ok.sum()),
                                changed_untied=int(sum(changed & ok)),
                                gained=int(sum(changed & (choices[b] == truth))),
                                lost=int(sum(changed & (choices[a] == truth))))
    distinct = np.array([len(set(r)) for r in zip(*choices.values(), strict=True)])
    return dict(rows=len(truth), labels=list(eight.CHOICES), cells=cells, pairs=pairs,
                distinct=np.bincount(distinct, minlength=5)[1:].tolist(),
                stable_wrong=int(sum((distinct == 1) & (choices["original"] != truth))))


def report():
    _, truth, original, key = sample()
    logits = {"original": original}
    for name in ARMS[1:]:
        with np.load(RESULTS / f"{name}.npz", allow_pickle=False) as data:
            if (str(data["sample"]) != key or str(data["revision"]) != REVISIONS["9B"]
                    or str(data["prompt"]) != question(name)[0]):
                raise ValueError("Sample, prompt or decoder changed")
            logits[name] = data["values"]
    return dict(sample=key, revision=REVISIONS["9B"], **compare(truth, logits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*ARMS, "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.action == "compare":
        result = report()
        write(RESULTS / "comparison.json", result)
        print(result["distinct"], result["pairs"])
    else:
        run(args.action, args.directory)
