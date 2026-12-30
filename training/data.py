"""A scenario, not an individual row, is the unit of splitting and resampling."""

import argparse
import csv
import itertools
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from socialite import INTENTS, encode
from socialite.assets import CACHE, digest, fetch

TRAINING = ("train", "supplement", "crossed", "alternatives", "standalone", "dry", "play")
CONTRAST_TRAINING = ("contrast/sessions", "contrast/voices", "contrast/shifts", "contrast/distance",
                     "contrast/frames", "contrast/crosscalls", "contrast/conversations")
REPLICATION = ("replication/calls", "replication/history", "replication/crossed")
FUSION_TESTS = ("fusion/calls", "fusion/history", "fusion/crossed")
EVALUATION = ("dev", "test", "stress", "spoken", "dictated", "casual",
              "contrast/panel_dev", "contrast/panel", "contrast/call_dev", "contrast/calls",
              "contrast/history_dev", "contrast/history", "contrast/grid_dev", "contrast/call_grid_dev",
              "contrast/confirmation_dev", *REPLICATION)


@dataclass(frozen=True)
class Turn:
    group: str
    previous: str
    text: str
    intent: str

    @property
    def label(self):
        return INTENTS.index(self.intent)


def load(split: str) -> list[Turn]:
    with Path(f"data/{split}.tsv").open(encoding="utf-8", newline="") as f:
        return [Turn(**row) for row in csv.DictReader(f, delimiter="\t")]


def groups(rows: list[Turn]) -> list[list[int]]:
    return [list(indices) for _, indices in itertools.groupby(range(len(rows)), lambda i: rows[i].group)]


def contrasts(rows: list[Turn]) -> np.ndarray:
    # Each adjacent pair shares a reply or a setup. Keep those rows in the same batch.
    return np.array([(i, j) for unit in groups(rows) for i, j in zip(unit[::2], unit[1::2])
                     if rows[i].intent != rows[j].intent], dtype=int).reshape(-1, 2)


def switches(rows: list[Turn]) -> np.ndarray:
    # In the alternatives set the shared reply sits in two different training pairs.
    return np.array([(i, j) for unit in groups(rows) for i, j in itertools.combinations(unit, 2)
                     if rows[i].text == rows[j].text and rows[i].intent != rows[j].intent], dtype=int).reshape(-1, 2)


def keys(tokenizer: Tokenizer, text: str):
    normalized = unicodedata.normalize("NFKD", text).casefold()
    return "".join(c for c in normalized if c.isalnum()), tuple(tokenizer.encode(text, add_special_tokens=False).ids)


def mirror_sources(rows: list[Turn], mirrors: list[Turn]) -> list[int]:
    """Link each new history to its one original training call, in mirror file order."""
    singles = {rows[i].group: i for unit in groups(rows) if len(unit) == 1 for i in unit}
    source = []
    for other in mirrors:
        if other.group not in singles:
            raise ValueError(f"Missing original single call: {other.group}")
        i = singles[other.group]
        old = rows[i]
        if (old.text != other.text or old.previous == other.previous
                or old.previous.count(" | ") != other.previous.count(" | ")
                or (old.intent == "literal") == (other.intent == "literal")):
            raise ValueError(f"Expected the same reply with the opposite reading: {other.group}")
        source.append(i)
    if len(set(source)) != 198 or len(source) != 198:
        raise ValueError("Expected 198 different original training calls")
    return source


def check(include_references=False):
    fetch(CACHE)
    tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    seen = {}
    meanings = {"literal", "joke", "sarcasm", "indirect", "figurative"}
    history = {"contrast/distance", "contrast/history_dev", "contrast/history", "replication/history", "fusion/history"}
    crossed_calls = {"contrast/crosscalls", "contrast/call_grid_dev", "replication/crossed", "fusion/crossed"}
    singles = {"contrast/conversations", "contrast/call_dev", "contrast/calls", "replication/calls",
               "matched/dev", "matched/mirrors", "fusion/calls"}
    calls = {"contrast/sessions", "matched/endings", *singles, *crossed_calls, *history}
    subsets = {
        "alternatives": meanings,
        "dry": meanings,
        "play": {"literal", "joke"},
        "dictated": meanings,
        "stress": {"literal", "joke", "sarcasm"},
        "spoken": {"literal", "joke", "indirect"},
        "casual": {"literal", "joke", "sarcasm", "indirect"},
        "contrast/voices": set(INTENTS) - {"joke", "sarcasm"},
        **{name: {"literal", "joke", "sarcasm"} for name in (*calls, "contrast/grid_dev")},
    }
    for split in (*TRAINING, *CONTRAST_TRAINING, *EVALUATION, "matched/endings", "matched/dev", "matched/mirrors", *FUSION_TESTS):
        rows = load(split)
        units = groups(rows)
        labels = subsets.get(split, set(INTENTS))
        if len({row.group for row in rows}) != len(units) or {row.intent for row in rows} != labels:
            raise ValueError(f"Noncontiguous groups or incomplete labels in {split}")
        if split == "matched/mirrors":
            mirror_sources(load("contrast/sessions") + load("contrast/conversations"), rows)
        if split in calls:
            for row in rows:
                turns = row.previous.split(" | ")
                lengths = range(2, 13, 2) if split in ("contrast/sessions", "matched/mirrors") else (12,)
                if len(turns) not in lengths or any(not text.startswith("AB"[i % 2] + ": ") or not text[3:].strip()
                                                    for i, text in enumerate(turns)):
                    raise ValueError(f"Malformed conversation: {row.group}")
        if split in FUSION_TESTS:
            count = {"fusion/calls": 60, "fusion/history": 32, "fusion/crossed": 40}[split]
            if [sum(r.intent == label for r in rows) for label in ("literal", "joke", "sarcasm")] != [2 * count, count, count]:
                raise ValueError(f"Unexpected class counts in {split}")
        elif split.endswith("/calls") and (len(rows) != 274 or sum(r.intent == "literal" for r in rows) != 133):
            raise ValueError("Expected 141 playful and 133 serious calls")
        elif split.endswith("/history") and len(units) != 80:
            raise ValueError("Expected 80 pairs of calls")
        if split == "replication/crossed" and (len(units) != 48 or sum(r.intent == "joke" for r in rows) != 48):
            raise ValueError("Expected 24 joke and 24 sarcasm scenarios")
        if split in ("matched/endings", "matched/dev"):
            count = 96 if split == "matched/endings" else 40
            if [sum(r.intent == label for r in rows) for label in ("literal", "joke", "sarcasm")] != [2 * count, count, count]:
                raise ValueError(f"Unexpected class counts in {split}")
        for unit in units:
            a, b = rows[unit[0]], rows[unit[-1]]
            if split in singles and len(unit) != 1:
                raise ValueError(f"Expected a single target per call: {a.group}")
            if split == "matched/endings" and (len(unit) != 2 or a.previous != b.previous or a.text == b.text
                                                or a.intent != "literal" or b.intent == "literal"):
                raise ValueError(f"Expected a sincere reply followed by a playful alternative: {a.group}")
            if split == "contrast/grid_dev" and (len(unit) != 4 or any(not rows[i].previous for i in unit)
                                                  or not any(rows[i].intent == "literal" for i in unit)):
                raise ValueError(f"Invalid short exchange grid: {a.group}")
            if split in history or split in crossed_calls:
                if len(unit) != (2 if split in history else 4):
                    raise ValueError(f"Unexpected number of call readings: {a.group}")
                other = rows[unit[1]]
                if (a.text != other.text or a.previous == other.previous
                        or a.previous.split(" | ")[-4:] != other.previous.split(" | ")[-4:]
                        or (a.intent == "literal") == (other.intent == "literal")):
                    raise ValueError(f"Invalid history contrast: {a.group}")
            confirmation = split == "contrast/confirmation_dev"
            if split in ("contrast/shifts", "contrast/voices", "contrast/frames") or (confirmation and a.previous):
                if len(unit) != 2 or a.text != b.text or not b.previous or a.previous == b.previous or a.intent == b.intent:
                    raise ValueError(f"Invalid change of meaning: {a.group}")
            elif split in ("standalone", "dictated") or confirmation:
                if len(unit) != 2 or a.previous or b.previous or a.text == b.text or a.intent == b.intent:
                    raise ValueError(f"Invalid note contrast: {a.group}")
            elif split == "alternatives":
                a, b, c, d = (rows[i] for i in unit)
                if not (a.previous == b.previous != c.previous == d.previous and a.text == c.text
                        and len({a.text, b.text, d.text}) == 3 and a.intent == d.intent != b.intent == c.intent):
                    raise ValueError(f"Invalid alternative replies: {a.group}")
            elif len(unit) == 4:
                a, b, c, d = (rows[i] for i in unit)
                if not (a.text == b.text != c.text == d.text and a.previous == c.previous != b.previous == d.previous
                        and a.intent == d.intent != b.intent == c.intent):
                    raise ValueError(f"Invalid two-by-two contrast: {a.group}")
            elif len(unit) != 1 and (len(unit) != 2 or ((a.text == b.text) == (a.previous == b.previous))):
                raise ValueError(f"Invalid scenario: {a.group}")
        encode(tokenizer, [(r.text, r.previous) for r in rows])
        for row in rows:
            # Mirror replies already have an exact match in the original training group.
            for turn in ((row.previous,) if split == "matched/mirrors" else (row.text, row.previous)):
                if not turn:
                    continue
                for key in keys(tokenizer, turn):
                    if key and seen.setdefault(key, (split, row.group)) != (split, row.group):
                        raise ValueError(f"Utterance shared between {seen[key]} and {(split, row.group)}")
        print(split, len(rows), "rows;", len(units), "groups;", len(switches(rows)), "switches;",
              digest(Path(f"data/{split}.tsv")))

    if include_references:
        from training.contrasts import references
        from training.transfer import materials

        def pair_keys(pairs):
            texts = itertools.chain.from_iterable(itertools.chain.from_iterable(pairs))
            return {key for text in texts if text for key in keys(tokenizer, text) if key}

        held_out = {k for k, (split, _) in seen.items() if split in (*EVALUATION, "matched/dev", *FUSION_TESTS)}
        for name, _, pairs in materials():
            external = pair_keys(pairs)
            if shared := external.intersection(seen):
                raise ValueError(f"Utterance in {name} also present in {seen[shared.pop()]}")
            held_out.update(external)
            print(name, len(pairs), "evaluation pairs")
        for name, _, pairs in references(tokenizer, ("tone", "figures")):
            if not held_out.isdisjoint(pair_keys(pairs)):
                raise ValueError(f"Evaluation utterance in {name} training pairs")
            print(name, len(pairs), "training pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", action="store_true", help="Download and check optional research sources")
    check(parser.parse_args().references)
