"""Vary which comments appear together without changing their labels, positions or counts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from socialite import affect
from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder
from training import goemotions, scene, scene_score as score, together
from training.replay import write

ROOT = scene.ROOT / "writers"
FIT = ROOT / "fit.json"
WEIGHTS = ROOT / "weights.npz"
ARMS = ("opposite", "mixed")
SIGNS = np.array([label in score.POSITIVE for label in score.LABELS])


def messages():
    texts, _, labels = goemotions.examples("train")
    keys = [goemotions.fingerprint(s) for s in texts]
    counts = Counter(keys)
    eligible = (labels.sum(1) == 1)
    groups = {}
    for label in score.LABELS:
        indices = np.flatnonzero(eligible & labels[:, affect.LABELS.index(label)])
        kept = [i for i in indices if counts[keys[i]] == 1 and texts[i].strip()
                and "<|" not in texts[i] and "|>" not in texts[i]]
        kept.sort(key=lambda i: sha256(b"paired-writers:" + keys[i]).digest())
        if len(kept) < 40:
            raise ValueError(f"Only {len(kept)} eligible comments for {label}")
        groups[label] = [texts[i] for i in kept[:40]]
    return groups


def pairs(groups, arm):
    if arm not in (*ARMS, "held"):
        raise ValueError("Unknown partner assignment")
    rows = []
    signs = (sorted(score.NEGATIVE), sorted(score.POSITIVE))
    for r in (range(12, 20) if arm == "held" else range(12)):
        same = (arm == "mixed" and r >= 6) or r >= 16
        for side, labels in enumerate(signs):
            for i, a in enumerate(labels):
                b = labels[(i + 1 + r % 4) % 5] if same else signs[1 - side][(i + r) % 5]
                left, right = groups[a][2 * r], groups[b][2 * r + 1]
                text = f"The first writer posts: {json.dumps(left, ensure_ascii=False)}. " \
                       f"In an unrelated message the second writer posts: {json.dumps(right, ensure_ascii=False)}."
                rows.append(dict(sentence=text, agent_a_role="the first writer", agent_b_role="the second writer",
                                 human_gold_a=a, human_gold_b=b))
    return rows


def fit(groups, record):
    import torch

    torch.set_num_threads(1)
    rows = scene.scenes("train")
    x, y = scene.states("train", rows), score.targets(rows)
    if sha256(x.tobytes()).hexdigest() != record["train"]:
        raise ValueError("Different CHIARO training features")
    penalty = record["penalties"]["paired"]
    weights, fits = {}, {}
    for arm in ARMS:
        extra = pairs(groups, arm)
        z = scene.states(f"writers/{arm}", extra)
        train = np.concatenate([x] + [z] * 4)
        targets = np.concatenate([y] + [score.targets(extra)] * 4)
        w, bias, details = scene.fit(scene.view("paired", train), targets, scene.WIDTHS["paired"], penalty)
        weights[arm], weights[arm + "_bias"] = w, bias
        fits[arm] = dict(**details, features=sha256(z.tobytes()).hexdigest(), labels=sha256(targets.tobytes()).hexdigest())
        print(arm, train.shape, details, flush=True)
    np.savez(WEIGHTS, **weights)
    write(FIT, dict(selection=digest(scene.FIT), comments=goemotions.FILES["train.tsv"], fits=fits,
                    penalty=penalty, copies=4, weights=digest(WEIGHTS)))
    print("Frozen training record", digest(FIT))


def predict(x):
    answers = {"direct": x[:, -score.N:].argmax(1)}
    for path, names in ((scene.WEIGHTS, ("paired", "one")), (WEIGHTS, ARMS)):
        with np.load(path, allow_pickle=False) as params:
            for name in names:
                z = scene.view("one" if name == "one" else "paired", x)
                output = np.einsum("ij,jk->ik", z, params[name]) + params[name + "_bias"]
                if not np.isfinite(output).all():
                    raise ValueError("Invalid role scores")
                answers[name] = output.argmax(1)
    return answers


def measure(rows, decisions):
    gold = score.targets(rows)
    same = np.equal(*SIGNS[gold].reshape(-1, 2).T)
    results, hits = {}, {}
    for name, prediction in decisions.items():
        complete = (prediction == gold).reshape(-1, 2).all(1)
        opposite = np.not_equal(*SIGNS[prediction].reshape(-1, 2).T)
        results[name] = dict(**score.measure(gold, prediction), same=int(complete[same].sum()),
                             opposite=int(complete[~same].sum()), forced_opposites=int(opposite[same].sum()))
        hits[name] = complete.astype(int)
    return results, hits


def compare(groups, checksum, record, encoder):
    fit_record = json.loads(verify(FIT, checksum).read_bytes())
    verify(WEIGHTS, fit_record["weights"])
    if fit_record["selection"] != digest(scene.FIT) or fit_record["comments"] != goemotions.FILES["train.tsv"]:
        raise ValueError("Different training sources")
    held, val = pairs(groups, "held"), scene.scenes("val")
    dev = scene.states("val", val)
    if sha256(dev.tobytes()).hexdigest() != record["validation"]:
        raise ValueError("Different validation features")
    panel = scene.states("writers/held", held, encoder)
    valid, _ = measure(val, predict(dev))
    results, hits = measure(held, predict(panel))
    stories = together.writing()
    regression = together.compare(stories, predict(scene.states("together", stories)), "mixed")
    rng = np.random.default_rng(1776)
    draws = np.column_stack([rng.integers(i, i + 40, size=(50_000, 40)) for i in (0, 40)])
    gaps, checks = {}, {}
    candidate = results["mixed"]
    for name in ("paired", "opposite", "one", "direct"):
        delta = hits["mixed"] - hits[name]
        bounds = np.quantile(delta[draws].mean(1), [.025, .975]).tolist()
        gaps[name] = dict(delta=float(delta.mean()), interval=bounds,
                          wins=int((delta == 1).sum()), losses=int((delta == -1).sum()))
        if name in ("paired", "opposite"):
            baseline = results[name]
            checks[name] = (bounds[0] > 0 and candidate["forced_opposites"] < baseline["forced_opposites"]
                            and candidate["opposite"] >= baseline["opposite"] and candidate["macro"] > baseline["macro"])
    checks["validation"] = (valid["mixed"]["complete"] >= valid["paired"]["complete"] - 2
                            and valid["mixed"]["macro"] >= valid["paired"]["macro"] - .02)
    write(ROOT / "comparison.json", dict(fit=checksum, features=sha256(panel.tobytes()).hexdigest(),
                                         held=results, validation=valid, gaps=gaps, stories=regression,
                                         checks=checks, qualifies=all(checks.values())))
    for name, r in results.items():
        print(name, r["correct"], r["same"], r["opposite"], r["forced_opposites"], r["macro"],
              valid[name]["complete"], regression["readers"][name]["pairs"])
    print(checks, gaps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "fit", "compare", "replay"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--selection", required=True, help="Frozen CHIARO selection digest")
    parser.add_argument("--fit", help="Digest of both new fits, required for scoring")
    args = parser.parse_args()
    original = scene.frozen(args.selection)
    source = messages()
    if args.action == "extract":
        reader = Encoder(args.directory, "9B")
        for setting in ARMS:
            scene.states(f"writers/{setting}", pairs(source, setting), reader)
    elif args.action == "fit":
        fit(source, original)
    elif args.fit:
        compare(source, args.fit, original, Encoder(args.directory, "9B") if args.action == "compare" else None)
    else:
        parser.error("Freeze both fits before scoring")
