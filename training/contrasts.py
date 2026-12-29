"""Training-only relative labels from the original Tone and Fig-QA releases."""

import csv
import hashlib
import itertools
import json
from collections import defaultdict

from socialite.assets import BASE, CACHE, download
from training.data import keys

TONE = f"{BASE}/data/reader/runs/tonetext/labels"
FIG_QA = "https://raw.githubusercontent.com/nightingal3/Fig-QA/fb638f847fb6ef0f336c6f6fd71a3a5311d0b48b/data/filtered"


def tone_rows():
    for name, kind, sha256 in (
        ("flips", "support-contrast", "091b178f4c9ce2cd25cd924e569644f72d91d2bfb8b81714ff3ac91720bb5062"),
        ("support", "support", "03877773e405c75046039d939cd5bca2bb52a76ddac42cdb9d2eaa9c18b2b742"),
        ("voice", "voice", "294827f163ef42a7e08cf645c91a481e53e7fa08449c22ca1b87709ee87fb6d1"),
    ):
        url = f"{TONE}/tonetext-{kind}-0.1-sarcasm/labelled.jsonl"
        with download(url, CACHE / f"{name}.jsonl", sha256).open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                item, votes = row["line"], row["sarcasm"]
                previous = (item["input"]["previous"] or "").partition(": ")[2]
                yield name, item, votes, (item["input"]["text"], previous)


def tone(tokenizer):
    # A contrast group can include many matched replies, while a support call
    # can include an unrelated third line. Their pair identifiers differ.
    held_out = set()
    flips, support = defaultdict(list), defaultdict(list)
    for name, item, votes, turn in tone_rows():
        if item["split"] != "train":
            for text in turn:
                if text:
                    held_out.update(keys(tokenizer, text))
            continue
        if votes["agree"] != 3 or item["generator"] == "support:ordinary":
            continue
        entry = (votes["label"], turn)
        if name == "flips":
            flips[item["source_ref"].partition("/")[0]].append(entry)
        else:
            support[item["group_key"]].append(entry)

    for source, shared in ((flips, 0), (support, 1)):
        for key in sorted(source, key=lambda k: hashlib.sha256(k.encode()).digest()):
            pair = source[key]
            if len(pair) != 2 or pair[0][0] == pair[1][0]:
                continue
            if any(k in held_out for _, turn in pair for text in turn for k in keys(tokenizer, text)):
                continue
            readings = dict(pair)
            positive, negative = readings[True], readings[False]
            if positive[shared] != negative[shared]:
                raise ValueError(f"Unmatched Tone example: {key}")
            yield positive, negative


def figure_rows(name):
    sha256 = {
        "dev": "1de37acbec7f79bf75b2ee1c1e1194636cfd5501e6408aa236e9f08f2a574188",
        "test": "b026afbd52e1922a32a521ce1ecfd3dc56d8418736662a30fcf46f7d004be617",
        "train_xl": "22e8b2dcc639680ba203196dfa16e9765932801c5f996fa665473742f9edfbe0",
    }
    path = download(f"{FIG_QA}/{name}.csv", CACHE / f"{name}.csv", sha256[name])
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def figures(tokenizer):
    held_out = set()
    for row in itertools.chain(figure_rows("dev"), figure_rows("test")):
        for field in ("startphrase", "ending1", "ending2"):
            held_out.update(keys(tokenizer, row[field]))
    groups = defaultdict(list)
    for row in figure_rows("train_xl"):
        groups[row["qid"]].append(row)
    for key in sorted(groups, key=lambda k: hashlib.sha256(k.encode()).digest()):
        rows = groups[key]
        if any(k in held_out for r in rows for field in ("startphrase", "ending1", "ending2")
               for k in keys(tokenizer, r[field])):
            continue
        for row in rows:
            ending = row["ending1"] if row["labels"] == "0" else row["ending2"]
            yield (row["startphrase"], ""), (ending, "")


def references(tokenizer, sources):
    for source, intent in ((tone, "sarcasm"), (figures, "figurative")):
        if source.__name__ in sources:
            yield source.__name__, intent, list(dict.fromkeys(source(tokenizer)))
