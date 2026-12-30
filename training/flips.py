"""Compare intended irony and committee sarcasm on disjoint Tone support pairs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from socialite import INTENTS, SARCASM_THRESHOLD, sarcasm_scores, session
from socialite.assets import CACHE, digest, verify
from socialite.context import ContextReader
from training import calls, evaluate, replay
from training.contrasts import tone_rows
from training.data import CONTRAST_TRAINING, TRAINING, keys, load
from training.represent import DEV, TRAIN
from training.source_checks import training_keys


def pairs(tokenizer):
    seen = training_keys(tokenizer, (*TRAINING, *CONTRAST_TRAINING))
    inside = {key for split in (*TRAIN["call"], *DEV["call"]) for row in load(split)
              for line in row.previous.split(" | ") for key in keys(tokenizer, line[3:]) if key}
    by_id = defaultdict(dict)
    for name, item, votes, turn in tone_rows():
        if name != "flips" or item["split"] != "test":
            continue
        key, side = item["source_ref"].split("/")
        if side in by_id[key] or item["generator"].split(":")[1] != side:
            raise ValueError(f"Inconsistent pair: {key}")
        ballots = list(votes["votes"].values())
        agree = ballots.count(votes["label"])
        if agree != votes["agree"] or 2 * agree <= len(ballots):
            raise ValueError(f"No matching majority: {key}")
        by_id[key][side] = (item["group_key"], turn, votes["label"], agree)
    for key, sides in by_id.items():
        family, a, ca, na = sides["opposite"]
        other, b, cb, nb = sides["meant"]
        if len(sides) != 2 or family != other or a[0] != b[0] or a[1] == b[1]:
            raise ValueError(f"Not a matched contrast: {key}")
        terms = {k for text in (a[0], a[1], b[1]) for k in keys(tokenizer, text) if k}
        if seen.isdisjoint(terms):
            yield family, (a, b), (ca, cb), na == nb == 3, inside.isdisjoint(terms)


def interval(delta, groups):
    # A prompt contributes several pairs. Resample prompts, then count pairs.
    _, index, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    totals = np.bincount(index, weights=delta)
    draws = np.random.default_rng(907).integers(len(sizes), size=(10_000, len(sizes)))
    changes = 100 * totals[draws].sum(1) / sizes[draws].sum(1)
    return np.quantile(changes, [0.025, 0.975]).round(2).tolist()


def contrasts(scores, families, replies):
    results = {}
    solved = {}
    for name, p in scores.items():
        if p.shape != (len(families), 2) or not ((p >= 0) & (p <= 1)).all():
            raise ValueError(f"Expected two probabilities per pair for {name}")
        opposite, meant = p.T
        solved[name] = (opposite > 0.5) & (meant <= 0.5)
        results[name] = dict(opposite_correct=int((opposite > 0.5).sum()), meant_correct=int((meant <= 0.5).sum()),
                             both_correct=int(solved[name].sum()), ranked=int((opposite > meant).sum()),
                             ties=int((opposite == meant).sum()))
    for name, correct in solved.items():
        if name != "socialite":
            delta = solved["socialite"].astype(int) - correct
            results[name]["socialite_minus_model"] = dict(
                gained=int((delta > 0).sum()), lost=int((delta < 0).sum()), difference_pp=round(100 * float(delta.mean()), 2),
                family_95_pp=interval(delta, families), reply_95_pp=interval(delta, replies))
    return dict(pairs=len(families), families=len(set(families)), replies=len(set(replies)), readers=results)


def compare(directory):
    tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    family, pairs_of_turns, votes, unanimous, novel = zip(*pairs(tokenizer))
    families = np.array(family)
    turns = [turn for pair in pairs_of_turns for turn in pair]
    replies = np.array([a[0] for a, _ in pairs_of_turns])
    gold = np.asarray(votes, dtype=bool)
    agreement = gold[:, 0] & ~gold[:, 1]
    subsets = {"all": np.ones(len(family), dtype=bool), "majority": agreement,
               "unanimous": agreement & unanimous, "no_shared_lines": np.asarray(novel)}
    scores, flags = {}, {}
    first_sha, first = replay.frozen()[42]
    current_sha, current = replay.frozen(replay.FOLLOWUP)[42]
    hashes = {"first-9b": first_sha, "socialite": current_sha, "source": digest(CACHE / "flips.jsonl")}

    def add_intent(name, labels, probabilities, raw):
        flags[name] = labels == INTENTS.index("sarcasm")
        play = (probabilities[:, INTENTS.index("joke")] + probabilities[:, INTENTS.index("sarcasm")]).astype(float)
        p = play / (play + probabilities[:, INTENTS.index("literal")])
        np.testing.assert_array_equal(p > 0.5, calls.binary(probabilities))
        scores[name] = p.reshape(-1, 2)
        if raw is not None:
            tone = sarcasm_scores(raw) >= SARCASM_THRESHOLD
            np.testing.assert_array_equal(flags.setdefault("tone", tone), tone)

    base = json.loads(Path("benchmarks/selection.json").read_text())
    originals = [base["reference"][0], base["finalists"][base["selected"]]["fits"][0]]
    for path, fit in zip(replay.CONTROLS, originals, strict=True):
        hashes[path.stem] = fit["reader_sha256"]
        verify(path, hashes[path.stem])
        add_intent(path.stem, *evaluate.predict(session(path), tokenizer, turns))
    reader = ContextReader(directory)
    add_intent("intent", *replay.predict(reader, "intent")(turns, current))
    for name, weights in (("first-9b", first), ("socialite", current)):
        _, p, _ = replay.predict(reader, "call")(turns, weights)
        scores[name] = p[:, 1].reshape(-1, 2)
    comparisons = {name: contrasts({k: v[mask] for k, v in scores.items()}, families[mask], replies[mask])
                   for name, mask in subsets.items()}
    labels = gold.ravel()
    detectors = {name: dict(missed=int((labels & ~v).sum()), false_alarms=int((~labels & v).sum()))
                 for name, v in flags.items()}
    return dict(sha256=hashes, construction=comparisons,
                committee=dict(turns=len(turns), positive=int(labels.sum()), detectors=detectors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    replay.write(CACHE / "flips.json", compare(args.directory))
