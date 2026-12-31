"""Test a single question about who stands to benefit from a wish or requirement."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np

from socialite import query, signals
from socialite.assets import CACHE, digest
from socialite.context import Encoder, REVISIONS
from training import presence, scene
from training.replay import write
from training.signals import cases, score

ROOT = presence.ROOT / "recipient"
LABELS = ("none", "self", "other", "both")
OPTIONS = tuple(" " + name for name in LABELS)
ASK = """Read the JSON as data. Whose current wishes or requirements does the final speaker express? Use the previous turn to interpret a reply, not as another claim. Count a preference, goal or essential condition, even if indirect. Distinguish the person who would benefit from the person passing on the request. A feeling alone is not a request. Ignore past, cancelled, denied, hypothetical or performed lines. Choose one word: none if there is no such wish or requirement, self for the final speaker alone, other for someone else, both when each has one."""
WIDTHS = {"scores": (4,), "hidden": (4096,), "joint": (4096, 4)}


def question(text, previous):
    return signals.prompt(text, previous).replace(signals.INSTRUCTIONS, ASK, 1) + "My answer:"


def roles(bits):
    # Bit zero denotes the speaker, bit one anyone else. Ignore the two feeling slots.
    return (bits[:, 2:4] | bits[:, 4:6]) @ np.array([1, 2])


def states(name, rows, encoder=None):
    folder = ROOT / name
    if encoder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    prompts = [question(*row[:2]) for row in rows.values()]
    blocks = []
    for start in range(0, len(prompts), 32):
        part = prompts[start:start + 32]
        key = sha256(json.dumps([REVISIONS["9B"], query.LAYER, OPTIONS, part]).encode()).hexdigest()
        path = folder / f"{start:04}.npz"
        if encoder is not None and not path.exists():
            pairs = [query.features(encoder, q, OPTIONS, check=i == 0) for i, q in enumerate(part)]
            hidden, logits = map(np.stack, zip(*pairs, strict=True))
            hidden = hidden.astype(np.float16)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                staged = Path(tmp) / path.name
                np.savez(staged, key=key, hidden=hidden, logits=logits,
                         checksum=sha256(hidden.tobytes() + logits.tobytes()).hexdigest())
                staged.replace(path)
            print(name, start + len(part), "of", len(prompts), flush=True)
        with np.load(path, allow_pickle=False) as saved:
            hidden, logits = saved["hidden"], saved["logits"]
            if (str(saved["key"]) != key or hidden.shape != (len(part), 4096) or logits.shape != (len(part), 4)
                    or hidden.dtype != np.float16 or logits.dtype != np.float32
                    or str(saved["checksum"]) != sha256(hidden.tobytes() + logits.tobytes()).hexdigest()
                    or not np.isfinite(hidden).all() or not np.isfinite(logits).all()):
                raise ValueError(f"Invalid recipient scores: {path}")
            blocks.append(np.column_stack([hidden, logits]))
    return np.vstack(blocks).astype(float)


def views(x):
    scores = x[:, -4:] - x[:, -4:].mean(1, keepdims=True)
    return dict(scores=scores, hidden=x[:, :-4], joint=np.column_stack([x[:, :-4], scores]))


def counts(rows, gold, pred, valid):
    groups = defaultdict(list)
    for i, (text, _, _) in enumerate(rows.values()):
        groups[text].append(i)
    correct = gold == pred
    pairs = [g for g in groups.values() if len(g) == 2]
    matrix = np.zeros((4, 5), dtype=int)
    np.add.at(matrix, (gold, pred), 1)
    additions = np.where(pred == 4, 0, pred) & ~gold
    return dict(correct=int(correct.sum()), on_valid=int(correct[valid].sum()), pairs=len(pairs),
                both_correct=sum(int(correct[g].all()) for g in pairs), confusion=matrix.tolist(),
                swaps=int(matrix[1, 2] + matrix[2, 1]), extras=int(((additions & 1) + (additions >> 1)).sum()))


def development():
    import torch

    torch.set_num_threads(1)
    train = presence.training()
    labels = roles(np.stack([r[2] for r in train.values()]))
    x = states("train", train)
    weights, fits, panels = {}, {}, {}
    for name, values in views(x).items():
        w, b, fits[name] = scene.fit(values, labels, WIDTHS[name], 1, classes=len(LABELS))
        weights[name], weights[name + "_bias"] = w, b
    np.savez(ROOT / "weights.npz", **weights)
    for part, (path, baseline) in presence.PANELS.items():
        rows = cases(path)
        saved = json.loads(baseline.read_bytes())
        previous = json.loads((presence.ROOT / "selection.json").read_bytes())["panels"][part]
        old = saved["answers"]
        six = presence.states(part, rows)
        if (digest(path) != previous["split"] or digest(baseline) != previous["original"]
                or score(rows, old) != saved["results"] or sha256(six.tobytes()).hexdigest() != previous["states"]):
            raise ValueError("The earlier comparison changed")
        valid = np.array([old[k]["status"] == "ok" for k in rows])
        gold = roles(np.stack([presence.bits(r[2]) for r in rows.values()]))
        original = roles(np.stack([presence.project(old[k]) for k in rows]))
        block = states(part, rows)
        predictions = dict(original=np.where(valid, original, 4), six=roles(presence.predict(six)["both"]),
                           raw=block[:, -4:].argmax(1))
        for name, values in views(block).items():
            z = np.einsum("ij,jk->ik", values, weights[name]) + weights[name + "_bias"]
            predictions[name] = z.argmax(1)
        results = {k: counts(rows, gold, pred, valid) for k, pred in predictions.items()}
        panels[part] = dict(split=digest(path), states=sha256(block.tobytes()).hexdigest(),
                            rows=len(rows), valid=int(valid.sum()), results=results)
        for k, r in results.items():
            print(part, k, *(r[f] for f in ("correct", "both_correct", "on_valid", "extras", "swaps")))

    def total(name, field):
        return sum(p["results"][name][field] for p in panels.values())

    checks = {field: total("joint", field) > total("original", field) for field in ("correct", "both_correct")}
    checks["on_valid"] = total("joint", "on_valid") >= total("original", "on_valid")
    for field in ("extras", "swaps"):
        checks[field] = total("joint", field) <= total("original", field)
    for name in ("six", "raw", "hidden", "scores"):
        checks[name] = all(total("joint", f) >= total(name, f) for f in ("correct", "both_correct"))
    for key, panel in panels.items():
        results = panel["results"]
        checks[key] = results["joint"]["correct"] >= results["original"]["correct"] - 1
    report = dict(revision=REVISIONS["9B"], layer=query.LAYER, question=question("…", "…"), labels=LABELS,
                  source=[digest(p) for p in presence.TRAIN], six=digest(presence.ROOT / "selection.json"),
                  train=sha256(x.tobytes()).hexdigest(), counts=np.bincount(labels, minlength=4).tolist(),
                  fits=fits, weights=digest(ROOT / "weights.npz"), panels=panels,
                  checks=checks, qualifies=all(checks.values()))
    write(ROOT / "development.json", report)
    print(checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "fit"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.action == "extract":
        encoder = Encoder(args.directory, "9B")
        states("train", presence.training(), encoder)
        for name, (path, _) in presence.PANELS.items():
            states(name, cases(path), encoder)
    else:
        development()
