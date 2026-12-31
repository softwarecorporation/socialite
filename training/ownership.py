"""Check whether attributing an otherwise explicit quote is supported by the earlier turn."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from socialite import evidence, signals
from socialite.assets import CACHE, digest
from socialite.context import Encoder, REVISIONS
from training import attribution, components, directness, interactions, projection
from training.replay import write
from training.signal_comparison import unmatched
from training.signals import cases, person, score
from training.tune_signals import DATA, OUTPUT

ROOT = OUTPUT / "ownership"
FILES = (DATA / "train.tsv", DATA / "additional.tsv")
SUPPORT = """Does the final text in this context express a current signal of the proposed kind for the proposed person, supported by the quote? A person's name can occur without the person making the claim. Distinguish whose words are being reported from who reports them. Exclude denied, hypothetical and performed claims. A short answer can express a preference or a requirement through the question it answers."""


def question(text, previous, item, view):
    if view == "turns":
        return evidence.question(text, previous)
    return evidence.question(text, previous, item).replace(evidence.BASIS, SUPPORT, 1)


def representation(encode, text, previous, item, view):
    full = encode(question(text, previous, item, view))
    if view == "difference":
        return full - encode(question(text, "", item, view))
    return full


def examples():
    replies = defaultdict(list)
    for path in FILES:
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
                text, previous = row["text"], row["previous"]
                answer = signals.parse(row["answer"], text, previous)
                claims = {(s["kind"], person(s["person"])): s for s in answer["signals"]}
                if answer["status"] != "ok" or len(claims) != len(answer["signals"]):
                    raise ValueError("Invalid reference claim")
                replies[text].append((row["id"], previous, claims))
    if Counter(map(len, replies.values())) != {1: 256, 2: 192}:
        raise ValueError("Expected 192 context pairs and 256 singletons")
    contrasts, fixed = [], []
    excluded = 0
    for text, pair in replies.items():
        if len(pair) == 1:
            continue
        for (key, previous, ours), (other, alternate, theirs) in (pair, pair[::-1]):
            if key[:-2] != other[:-2] or previous == alternate:
                raise ValueError("Writer or context mismatch")
            for identity, claim in ours.items():
                who = claim["person"]
                if identity in theirs:
                    if claim["evidence"] != theirs[identity]["evidence"]:
                        raise ValueError("Ambiguous reference span")
                    fixed.append((key, text, previous, claim, "fixed"))
                elif who != "speaker" and not (signals.mentions(text, who) or signals.mentions(alternate, who)):
                    excluded += 1
                else:
                    group = ("empty" if not theirs else "owner" if any(k == identity[0] for k, _ in theirs)
                             else "kind" if any(w == identity[1] for _, w in theirs) else "other")
                    contrasts.extend(((key, text, previous, claim, group), (other, text, alternate, claim, group)))
    if (len(contrasts), len(fixed), excluded) != (444, 70, 88):
        raise ValueError("Unexpected number of eligible contrasts")
    return contrasts + fixed


def cut(scores):
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("No calibration scores or nonfinite score")
    return max(0.0, float(np.sort(scores)[-(len(scores) // 20 + 1)]))


def counts(pairs, positive):
    a, b = pairs.T
    good, bad = positive.T
    return dict(pairs=len(a), higher=int((a > b).sum()), tied=int((a == b).sum()),
                rank=float(np.mean((a > b) + 0.5 * (a == b))), accepted=int(good.sum()),
                false_accepts=int(bad.sum()), separated=int((good & ~bad).sum()))


def fit(rows, x, *, groups=None, penalty_width=None):
    authors = np.array([key[:-2] for key, *_ in rows])
    names = np.unique(authors)
    kinds = np.array([row[-1] for row in rows])
    used = kinds != "fixed"
    n = int(used.sum())
    if (len(names) != 16 or len(x) != len(rows) or not np.isfinite(x).all()
            or not np.array_equal(used, np.arange(len(rows)) < n)):
        raise ValueError("Unexpected training rows")
    y = np.arange(len(rows)) % 2 == 0
    width = x.shape[1]
    widths = groups if groups is not None else (width,)
    if min(widths) <= 0 or sum(widths) != width:
        raise ValueError("Each feature must belong to one nonempty group")
    parts = np.split(x, np.cumsum(widths)[:-1], axis=1)
    penalty = width if penalty_width is None else penalty_width

    def excluding(skip):
        train = used & ~np.isin(authors, skip)
        kernel = sum(interactions.gram(part, train) for part in parts) / len(parts)
        alpha, bias, _ = interactions.fit(kernel[train], y[train].astype(int), penalty)
        return np.dot(kernel, alpha) + bias, alpha, bias

    held = np.full(len(x), np.nan)
    inner = {w: np.full(n, np.nan) for w in names}
    for a, b in combinations(names, 2):
        values, _, _ = excluding((a, b))
        for omit, calibrate in ((a, b), (b, a)):
            mask = authors[:n] == calibrate
            inner[omit][mask] = values[:n][mask]
    boundaries = {}
    for w in names:
        away = authors == w
        held[away] = excluding([w])[0][away]
        boundaries[str(w)] = cut(inner[w][(~away & ~y)[:n]])
    threshold = cut(held[used & ~y])
    accepted = held > np.array([boundaries[w] for w in authors])
    pairs, decisions = held[:n].reshape(-1, 2), accepted[:n].reshape(-1, 2)
    by_kind = {}
    for kind in np.unique(kinds[used]):
        take = kinds[:n:2] == kind
        by_kind[str(kind)] = counts(pairs[take], decisions[take])
    values, alpha, bias = excluding([])
    train = x[used].astype(np.float64)
    mean = train.mean(0)
    scale = np.maximum(train.std(0, ddof=1), 1e-7) * np.sqrt(np.repeat(widths, widths) * len(parts))
    weight = np.dot(((train - mean) / scale).T, alpha) / scale
    offset = bias - np.dot(mean, weight) - threshold
    exported = np.einsum("ij,j->i", x, weight, dtype=np.float64) + offset
    np.testing.assert_allclose(exported, values - threshold, atol=1e-8, rtol=0, equal_nan=False)
    summary = dict(total=counts(pairs, decisions), groups=by_kind, fixed_accepted=int(accepted[~used].sum()),
                   fixed=int((~used).sum()), held=held.tolist(), boundaries=boundaries, threshold=threshold)
    return (weight, offset), summary


def intervals(rows, original, candidate):
    writers = np.array([k[:-2] for k, *_, kind in rows if kind != "fixed"])
    names, units = np.unique(writers[::2], return_inverse=True)

    def decisions(study):
        boundary = [study["boundaries"][w] for w in writers]
        return (np.array(study["held"][:len(writers)]) > boundary).astype(int).reshape(-1, 2)

    delta = decisions(candidate) - decisions(original)
    counts = np.zeros((len(names), 2), dtype=int)
    np.add.at(counts, units, delta)
    draw = np.random.default_rng(1776).integers(len(names), size=(10_000, len(names)))
    size = np.bincount(units)[draw].sum(axis=1)
    samples = counts[draw].sum(axis=1) / size[:, None]
    return {key: dict(change=float(delta[:, i].mean()), interval=np.quantile(samples[:, i], [.025, .975]).tolist())
            for i, key in enumerate(("accepted", "false_accepts"))}


def train(encode, target):
    rows = examples()
    root = ROOT if target == "support" else ROOT / target
    root.mkdir(parents=True, exist_ok=True)
    studies = {}
    coefficients = {}
    for view in ("turns", target):
        states = [representation(encode, text, previous, claim, view) for _, text, previous, claim, _ in rows]
        (weight, bias), report = fit(rows, np.stack(states))
        studies[view] = report
        coefficients[view] = weight
        coefficients[view + "_bias"] = bias
        print(view, report["total"], report["groups"], report["fixed_accepted"], flush=True)
    weights = root / "weights.npz"
    np.savez(weights, **coefficients)
    a, b = studies[target]["total"], studies["turns"]["total"]
    checks = dict(rank=a["rank"] >= 0.8 and a["rank"] > b["rank"],
                  owner=studies[target]["groups"]["owner"]["rank"] > 0.5,
                  separated=a["separated"] > b["separated"],
                  rejection=10 * a["false_accepts"] <= a["pairs"], coverage=2 * a["accepted"] >= a["pairs"])
    record = dict(revision=REVISIONS["9B"], layer=evidence.LAYER, instruction=SUPPORT,
                  sources=[digest(p) for p in FILES], weights=digest(weights), studies=studies)
    if target == "difference":
        control = json.loads((ROOT / "fit.json").read_bytes())
        if control["studies"]["turns"] != studies["turns"] or control["sources"] != record["sources"]:
            raise ValueError("Changed writer split or training material")
        original = control["studies"]["support"]
        full = original["total"]
        checks.update(accepts_more=a["accepted"] > full["accepted"],
                      separates_more=a["separated"] > full["separated"],
                      no_more_false=a["false_accepts"] <= full["false_accepts"],
                      unchanged=studies[target]["fixed_accepted"] >= original["fixed_accepted"])
        record.update(control=digest(ROOT / "fit.json"), differences=intervals(rows, original, studies[target]))
    write(root / "fit.json", dict(**record, checks=checks, qualifies=all(checks.values())))
    print("Training checks", checks)


def promotions(proposals, checked):
    for key, reading in checked.items():
        for index, item in enumerate(reading["signals"]):
            before = proposals[key]["signals"][index]
            if item | {"basis": before["basis"]} != before:
                raise ValueError("The directness check changed a claim")
            if item["basis"] == "stated" and before["basis"] == "implied":
                yield key, index, item


def compare(encode, target_view):
    root = ROOT if target_view == "support" else ROOT / target_view
    report = json.loads((root / "fit.json").read_bytes())
    if (report["sources"] != [digest(p) for p in FILES] or report["revision"] != REVISIONS["9B"]
            or report["layer"] != evidence.LAYER or report["instruction"] != SUPPORT
            or report["weights"] != digest(root / "weights.npz")
            or target_view == "difference" and report["control"] != digest(ROOT / "fit.json")):
        raise ValueError("Unexpected support reader")
    with np.load(root / "weights.npz", allow_pickle=False) as data:
        weights = dict(data)

    def margin(text, previous, item, view):
        state = representation(encode, text, previous, item, view)
        return float(np.dot(state, weights[view]) + weights[view + "_bias"])

    evaluate(root, report, ("turns", target_view), target_view, margin)


def evaluate(root, report, views, target_view, margin):
    study = json.loads((directness.ROOT / "projection.json").read_bytes())
    direct = json.loads((directness.ROOT / "directness/selection.json").read_bytes())
    results = {}
    for split, path, source in [("dev", projection.DEV, directness.ROOT / "attribution/dev/original.json"),
                                ("control", attribution.ORIGINAL, components.CONTROL)]:
        rows = cases(path)
        proposals, _ = directness.proposed(rows, source, study[split])
        saved = direct["results"]["original"][split]
        checked = directness.apply(proposals, saved["margins"], direct["guard"])
        if score(rows, checked) != saved["results"]:
            raise ValueError("Changed initial readings")
        results[split] = {}
        for view in ("all", "none", *views):
            answers = {k: a | {"signals": list(a["signals"])} for k, a in checked.items()}
            outcomes, seen = [], set()
            for key, i, item in promotions(proposals, checked):
                text, previous, expected = rows[key]
                value = None
                if previous and view in views:
                    value = margin(text, previous, item, view)
                    if not np.isfinite(value):
                        raise ValueError("Nonfinite support score")
                keep = not previous or view == "all" or (value is not None and value > 0)
                if not keep:
                    answers[key]["signals"][i] = proposals[key]["signals"][i]
                ref = item["kind"], person(item["person"])
                target = expected.get(ref)
                hit = bool(target and target[0] == "stated" and signals.mentions(item["evidence"], target[1]))
                if (key, ref) in seen:
                    raise ValueError("Repeated upgrade for one person and kind")
                seen.add((key, ref))
                outcomes.append(dict(id=key, index=i, context=bool(previous), accepted=keep, matched=hit, margin=value))
            result = score(rows, answers)
            accepted = [p for p in outcomes if p["accepted"] and p["context"]]
            results[split][view] = dict(results=result, upgrades=outcomes, stated_needs=directness.stated_needs(rows, answers),
                                        matched=sum(p["matched"] for p in accepted), wrong=sum(not p["matched"] for p in accepted))
            print(split, view, result["correct"], result["both_correct"], "of", len(accepted), "promoted with context:",
                  sum(p["matched"] for p in accepted), "matched")
    chosen = results["dev"][target_view]
    dev = chosen["results"]
    checks = dict(training=report["qualifies"], improves=attribution.improves(study["results"]["original-none"], dev),
                  retains=attribution.retains_controls(results["control"][target_view]["results"]),
                  complete=dev["correct"] >= 72, pairs=dev["both_correct"] >= 12,
                  implied=dev["items"]["implied"]["matched"] >= 14, requirements=chosen["stated_needs"] >= 17,
                  extras=unmatched(dev) <= 19, fewer=chosen["wrong"] < results["dev"]["all"]["wrong"],
                  supported=chosen["wrong"] == results["control"][target_view]["wrong"] == 0,
                  coverage=chosen["matched"] > results["dev"]["none"]["matched"])
    print("Development checks", checks)
    write(root / "selection.json", dict(fit=digest(root / "fit.json"), results=results, checks=checks,
                                        qualifies=all(checks.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--difference", action="store_true")
    args = parser.parse_args()
    encoder = Encoder(args.directory, "9B")

    @cache
    def encode(prompt):
        return encoder.encode([prompt], [evidence.LAYER])[0]

    (train if args.stage == "train" else compare)(encode, "difference" if args.difference else "support")
