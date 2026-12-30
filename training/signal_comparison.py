"""Select new signal instructions using the original development passages only."""

from itertools import combinations

from socialite.signals import KINDS
from training.signals import compare, person

PRIMARY = ("ledger", "scopecheck", "grounds")
EXPLORATORY = ("scene", "lens", "portrait")


def agree(left, right):
    if left["status"] != "ok" or right["status"] != "ok":
        return False

    def spans(answer):
        return {(person(item["person"]), item["kind"], item["basis"]): (item["start"], item["end"])
                for item in answer["signals"]}

    a, b = spans(left), spans(right)
    if len(a) != len(left["signals"]) or len(b) != len(right["signals"]) or a.keys() != b.keys():
        return False
    for key, (start, end) in a.items():
        other_start, other_end = b[key]
        if not (start <= other_start and end >= other_end or other_start <= start and other_end >= end):
            return False
    return True


def combine(rows, original, left, right):
    def choose(field):
        return {key: left[field][key] if agree(left[field][key], right[field][key]) else fallback
                for key, fallback in original[field].items()}

    full, alone = choose("answers"), choose("repeated_without_previous")
    return dict(answers=full, repeated_without_previous=alone, **compare(rows, full, alone))


def unmatched(result):
    return sum(result["items"][kind]["predicted"] - result["items"][kind]["matched"] for kind in KINDS)


def select(rows, original, versions, excluded):
    candidates = {name: versions[name] for name in PRIMARY}
    for a, b in combinations(PRIMARY, 2):
        candidates[f"{a}+{b}"] = combine(rows, original, versions[a], versions[b])

    ranks = {}
    for name, record in candidates.items():
        r = record["results"]
        missed = set(r["misses"])
        if (name not in excluded and set(original["results"]["misses"]) - missed
                and missed.isdisjoint({"note01", "note02", "note03", "note04"})
                and r["correct"] >= 24 and r["empty_correct"] >= 7 and r["multiple_correct"] >= 8
                and r["both_correct"] >= 2 and r["items"]["implied"]["matched"] >= 4
                and all(r["items"][kind]["matched"] >= 6 for kind in KINDS)):
            ranks[name] = (r["correct"], -unmatched(r), r["both_correct"])
    return max(ranks, key=ranks.get, default=None), candidates
