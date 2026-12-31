"""Does removing the usual score of each answer help on new questions?"""

from hashlib import sha256
from pathlib import Path

import numpy as np

from socialite.assets import CACHE, digest
from socialite.context import REVISIONS
from socialite.writer import CHOICES
from training import cei, cei_score, focus, scene, scene_score
from training.goemotions import fingerprint
from training.replay import write

OUTPUT = CACHE / "affect/priors.json"


def panels():
    rows, template = cei.corpus()
    train, dev = [cei.states(s, rows[s], template, "full")[:, -cei_score.N:] for s in ("train", "validation")]
    gold = cei_score.targets(rows["validation"])[0]
    yield "speaker", cei_score.LABELS, train, dev, gold, np.arange(len(dev))

    train, dev = [scene.states(s, scene.scenes(s))[:, -scene_score.N:] for s in ("train", "val")]
    gold = scene_score.targets(scene.scenes("val"))
    yield "role", scene_score.LABELS, train, dev, gold, np.arange(len(dev)) // 2

    texts, gold = focus.validation()
    train = focus.states("train", focus.training()[0])[:, -len(CHOICES):]
    dev = focus.states("dev", texts)[:, -len(CHOICES):]
    units = np.unique([fingerprint(t).hex() for t in texts], return_inverse=True)[1]
    yield "writer", CHOICES, train, dev, gold, units


def differences(units, right):
    rng = np.random.default_rng(1776)
    counts = np.bincount(units)
    delta = np.column_stack([np.bincount(units, weights=right["centered"] - right[k])
                             for k in ("original", "cycled")])
    draws = []
    for _ in range(100):
        draw = rng.integers(len(counts), size=(100, len(counts)))
        draws.append(delta[draw].sum(1) / counts[draw].sum(1)[:, None])
    tail = .025 / 6
    bounds = np.quantile(np.concatenate(draws), [.025, .975, tail, 1 - tail], axis=0)
    comparisons = {}
    for i, name in enumerate(("original", "cycled")):
        change = right["centered"] - right[name]
        comparisons[name] = dict(wins=int((change > 0).sum()), losses=int((change < 0).sum()),
                                 gap=float(change.mean()), interval=bounds[:2, i].tolist(),
                                 simultaneous=bounds[2:, i].tolist())
    return comparisons


def compare():
    panels_report = {}
    for name, labels, train, dev, gold, units in panels():
        size = len(labels)
        expected = {"speaker": (211, 48), "role": (1600, 200), "writer": (1024, 2312)}[name]
        if (train.shape != (expected[0], size) or dev.shape != (expected[1], size)
                or not np.isfinite(train).all() or not np.isfinite(dev).all()):
            raise ValueError(f"Unexpected {name} logits")
        center = train.mean(0)
        scores = dict(original=dev, cycled=dev - np.roll(center, 1), temperature=dev / 2, centered=dev - center)
        right, results = {}, {}
        for rule, values in scores.items():
            choice = values.argmax(1)
            right[rule] = (choice == gold).astype(int)
            matrix = np.bincount(gold * size + choice, minlength=size * size).reshape(size, size)
            macro = (2 * matrix.diagonal() / np.maximum(matrix.sum(1) + matrix.sum(0), 1)).mean()
            result = dict(correct=int(right[rule].sum()), accuracy=float(right[rule].mean()),
                          counts=matrix.sum(0).tolist(), macro=float(macro), confusion=matrix.tolist())
            if name == "role":
                result["pairs"] = int(right[rule].reshape(-1, 2).all(1).sum())
            if name == "writer":
                result["false_feelings"] = int(matrix[0, 1:].sum())
            results[rule] = result
            print(name, rule, result["correct"], round(100 * macro, 3), result.get("pairs"), result.get("false_feelings"))
        np.testing.assert_array_equal(scores["original"].argmax(1), scores["temperature"].argmax(1))
        new, old = results["centered"], results["original"]
        passed = (new["macro"] > max(old["macro"], results["cycled"]["macro"]) and new["correct"] >= old["correct"]
                  and new.get("pairs", 0) >= old.get("pairs", 0)
                  and new.get("false_feelings", 0) <= old.get("false_feelings", 0))
        panels_report[name] = dict(labels=labels, train=len(train), rows=len(gold), units=len(np.unique(units)),
                                   hashes=[sha256(v.astype("<f8").tobytes()).hexdigest() for v in (train, dev)],
                                   center=center.tolist(), results=results, passes=passed, gaps=differences(units, right))
    eligible = all(v["passes"] for v in panels_report.values())
    write(OUTPUT, dict(protocol=digest(Path(__file__).with_suffix(".md")), revision=REVISIONS["9B"],
                       panels=panels_report, eligible=eligible))
    print("Eligible for test replays:", eligible)


if __name__ == "__main__":
    compare()
