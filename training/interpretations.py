"""Anonymous review packets and matching decisions. No reference labels or model identifiers in the packets."""

import hashlib
import json
from collections import Counter, defaultdict

FIELDS = ("kind", "person", "basis", "evidence", "reading")
CODES = "SPRKTBY"


def packets(rows, readings, size=48):
    claims = defaultdict(list)
    for name, answers in readings.items():
        if answers.keys() != rows.keys():
            raise ValueError("Incomplete set of readings")
        for key, result in answers.items():
            text, previous, _ = rows[key]
            for index, item in enumerate(result["signals"]):
                if text[item["start"] : item["end"]] != item["evidence"]:
                    raise ValueError("Unverified source")
                raw = json.dumps(
                    dict(previous=previous, text=text, claim=[item[k] for k in FIELDS]), ensure_ascii=False
                )
                claims[raw].append((name, key, index))

    def order(s):
        return hashlib.sha256(("review:1:" + s).encode()).digest()

    groups = defaultdict(list)
    for raw in sorted(claims, key=order):
        groups[json.loads(raw)["text"]].append(raw)
    count = max((len(claims) + size - 1) // size, max(map(len, groups.values()), default=0))
    bins = [[] for _ in range(count)]
    for text, group in groups.items():
        slots = sorted(range(count), key=lambda j: (len(bins[j]), order(str(j) + text)))
        for j, claim in zip(slots, group):
            bins[j].append(claim)
    i = 0
    for entries in bins:
        batch = {f"{j:04}": raw for j, raw in enumerate(sorted(entries, key=order), i + 1)}
        i += len(batch)
        yield (
            {k: claims[raw] for k, raw in batch.items()},
            "".join(
                json.dumps(dict(id=k, **json.loads(raw)), ensure_ascii=False) + "\n" for k, raw in batch.items()
            ),
        )


def parse(packet, content):
    answers = {}
    for line in content.splitlines():
        key, code, reason = line.split("\t")
        if key in answers or key not in packet or len(code) != 1 or code not in CODES or not reason.strip():
            raise ValueError("Malformed interpretation review")
        answers[key] = (code, reason)
    if packet.keys() != answers.keys():
        raise ValueError("Missing reviews")
    return answers


def summarize(packet, left, right, resolved):
    ambiguous = {k for k in packet if left[k][0] != right[k][0]}
    if ambiguous != resolved.keys():
        raise ValueError("Resolve only the disputed judgments")
    claims = defaultdict(Counter)
    cases = defaultdict(set)
    concerns = defaultdict(set)
    for k, entries in packet.items():
        code, reason = resolved.get(k, left[k])
        for name, key, index in entries:
            claims[name][code] += 1
            if code not in ("Y", "B"):
                cases[name].add(key)
                concerns[name].add(k)
    return dict(
        unique=len(packet),
        agreed=len(packet) - len(ambiguous),
        claims=dict(claims),
        flagged={name: sorted(cases[name]) for name in claims},
        added=sorted(concerns["socialite"] - concerns["original"]),
        removed=sorted(concerns["original"] - concerns["socialite"]),
        both=sorted(concerns["original"] & concerns["socialite"]),
    )
