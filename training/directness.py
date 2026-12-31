"""Evaluate whether the final turn states a claim, withholding the earlier turn for this decision alone."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from socialite import evidence, signals, source_quotes
from socialite.assets import CACHE, digest, verify
from socialite.context import ContextReader, Encoder, REVISIONS
from training import attribution, components, composition, exam, projection
from training.replay import write
from training.signal_comparison import unmatched
from training.signals import cases, person, score
from training.tune_signals import OUTPUT

ROOT = composition.STUDY.parent
DIRECT = OUTPUT / "directness"
POLICY = "projected-conservative"


def fit(encoder):
    frozen, old_guard, old_digest = projection.parameters()
    old_report = json.loads((ROOT / "components/fit.json").read_bytes())
    if old_digest != old_report["reader_sha256"]:
        raise ValueError("Unexpected evidence model")
    writers, full, labels = zip(*components.questions()["basis"])
    prompts, context = [], []
    with components.TRAIN.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            text, previous = row["text"], row["previous"]
            for item in signals.parse(row["answer"], text, previous)["signals"]:
                if evidence.question(text, previous, item) != full[len(prompts)]:
                    raise ValueError("Changed training order")
                prompts.append(evidence.question(text, "", item))
                context.append(bool(previous))
    if len(prompts) != len(full):
        raise ValueError("Missing training prompt")
    states = np.stack([encoder.encode([p], [evidence.LAYER])[0] for p in full])
    authors = np.array(writers)
    positive = np.array(labels)
    weight, bias, report = components.train("basis", authors, states, positive)
    np.testing.assert_array_equal(frozen["basis"], weight)
    if report != old_report["panels"]["basis"] or bias != frozen["basis_bias"]:
        raise ValueError("Cannot reproduce the original basis decisions")
    print("Reproduced all original margins and coefficients:", len(full), "changed prompts:", sum(context))
    for i, changed in enumerate(context):
        if changed:
            states[i] = encoder.encode([prompts[i]], [evidence.LAYER])[0]
    weight, bias, panel = components.train("basis", authors, states, positive)
    frozen.update(basis=weight, basis_bias=bias)
    DIRECT.mkdir(exist_ok=True, parents=True)
    path = DIRECT / "weights.npz"
    np.savez(path, **frozen)
    record = dict(
        revision=REVISIONS["9B"],
        train_sha256=digest(components.TRAIN),
        layer=evidence.LAYER,
        reader_sha256=digest(path),
        control_sha256=old_digest,
        panels={"passage": old_report["panels"]["passage"], "basis": panel},
    )
    guard = projection.protection(record)
    write(DIRECT / "fit.json", record)
    print("Training guards:", old_guard, guard)
    for title, mask in [
        ("context", np.array(context)),
        ("no context", ~np.array(context)),
        *((author, authors == author) for author in sorted(set(writers))),
    ]:
        print(
            title,
            int(mask.sum()),
            "earlier/retrained errors",
            [int(np.sum(((np.array(r["held_out"]) > r["cutoff"]) ^ positive) & mask)) for r in (report, panel)],
        )
    return frozen, guard


def stated_needs(rows, answers):
    hits = set()
    for key, (_, _, reference) in rows.items():
        for item in answers[key]["signals"]:
            identity = item["kind"], person(item["person"])
            if identity[0] != "need" or item["basis"] != "stated" or identity not in reference:
                continue
            basis, cue = reference[identity]
            if basis == "stated" and signals.mentions(item["evidence"], cue):
                hits.add((key, identity))
    return len(hits)


def proposed(rows, source, saved):
    answers = json.loads(verify(source, saved["original_sha256"]).read_bytes())["answers"]
    for key, record in saved["changed"].items():
        answers[key] = source_quotes.restore(record, *rows[key][:2])
    margins = {k: v for k, v in saved["plain"].items() if k not in saved["changed"]} | saved["projected"]
    return answers, margins


def apply(answers, margins, guard):
    if set(margins) != {key for key, answer in answers.items() if answer["signals"]}:
        raise ValueError("Unequal answers and margins")
    return {
        key: (
            evidence.apply(answer, evidence.protect(answer["signals"], margins[key], guard), "both")
            if answer["signals"]
            else answer
        )
        for key, answer in answers.items()
    }


def basis(encoder, weights, text, items):
    values = []
    for item in items:
        x = encoder.encode([evidence.question(text, "", item)], [evidence.LAYER])[0]
        values.append(float(np.dot(x, weights["basis"]) + weights["basis_bias"]))
    if not np.isfinite(values).all():
        raise ValueError("Invalid directness score")
    return values


def compare(encoder, weights, guard, saved, source, data, old_guard):
    rows = cases(data)
    answers, old = proposed(rows, source, saved)
    original = apply(answers, old, old_guard)
    replacement = {}
    for key, values in old.items():
        replacement[key] = [values[0], *basis(encoder, weights, rows[key][0], answers[key]["signals"])]
    revised = apply(answers, replacement, guard)
    before = score(rows, original)
    after = score(rows, revised)
    old_needs = stated_needs(rows, original)
    new_needs = stated_needs(rows, revised)
    delta = exam.gaps(rows, dict(original=before, socialite=after))["original"] if data == projection.DEV else None
    fixes = sorted(set(before["misses"]) - set(after["misses"]))
    losses = sorted(set(after["misses"]) - set(before["misses"]))
    print(
        data,
        after["correct"],
        after["both_correct"],
        after["items"]["implied"]["matched"],
        unmatched(after),
        "stated needs",
        old_needs,
        new_needs,
        "fixes",
        fixes,
        "losses",
        losses,
    )
    return dict(
        margins=replacement,
        baseline=before,
        results=after,
        earlier_stated_needs=old_needs,
        stated_needs=new_needs,
        difference=delta,
        fixes=fixes,
        losses=losses,
    )


def qualifies(study, dev, control):
    previous = study["results"][POLICY]
    row = dev["results"]
    before = dev["baseline"]
    return (
        attribution.improves(study["results"]["original-none"], row)
        and attribution.retains_controls(control["results"])
        and row["correct"] > previous["correct"]
        and row["both_correct"] > previous["both_correct"]
        and row["correct"] >= before["correct"]
        and row["both_correct"] >= before["both_correct"]
        and row["items"]["implied"]["matched"] >= previous["items"]["implied"]["matched"]
        and unmatched(row) <= min(unmatched(before), unmatched(previous))
        and dev["stated_needs"] >= dev["earlier_stated_needs"]
    )


def select(encoder):
    weights, guard = fit(encoder)
    study = json.loads(composition.STUDY.read_bytes())
    combined = json.loads((ROOT / "composition/selection.json").read_bytes())
    if (
        study["selected"] != POLICY
        or combined["qualifies"]
        or combined["study_sha256"] != digest(composition.STUDY)
    ):
        raise ValueError("Unexpected source studies")
    results = {}
    for name, dev, control in [
        ("original", ROOT / "attribution/dev/original.json", components.CONTROL),
        ("retain", composition.DEVELOPMENT, ROOT / "composition/control.json"),
    ]:
        print(name)
        results[name] = {}
        for key, source, data in [("dev", dev, projection.DEV), ("control", control, attribution.ORIGINAL)]:
            if name == "retain":
                prior = combined[key]["record"]
                expected = combined[key]["results"][POLICY]
            else:
                prior = study[key]
                expected = study["results" if key == "dev" else "checks"][POLICY]
            report = compare(encoder, weights, guard, prior, source, data, study["guard"])
            if report["baseline"] != expected:
                raise ValueError("Changed control readings")
            results[name][key] = report
    passed = qualifies(study, **results["retain"])
    write(DIRECT / "selection.json", dict(guard=guard, results=results, qualifies=passed))
    print("Eligible for new seeds:", passed)


class DirectReader:
    """Generate with context and ask about each quote without the prior turn."""

    def __init__(self, reader, adapter):
        self.reader, self.adapter = reader, adapter
        fit = json.loads((DIRECT / "fit.json").read_bytes())
        self.guard = projection.protection(fit)
        self.digest = fit["reader_sha256"]
        with np.load(verify(DIRECT / "weights.npz", self.digest), allow_pickle=False) as data:
            self.weights = dict(data)
        if int(self.weights["layer"]) != evidence.LAYER or str(self.weights["revision"]) != fit["revision"]:
            raise ValueError("Different encoder from directness training")

    def signals(self, text, previous=""):
        original = self.reader.signals(
            text.translate(source_quotes.STRAIGHT), previous.translate(source_quotes.STRAIGHT)
        )
        answer = source_quotes.restore(original, text, previous)
        items = answer["signals"]
        if not items:
            return answer
        encoder = self.reader.encoder
        values = evidence.margins(encoder, self.weights, text, previous, [])
        values.extend(basis(encoder, self.weights, text, items))
        return evidence.apply(answer, evidence.protect(items, values, self.guard), "both")


def repeat(base, seed):
    selection = json.loads((DIRECT / "selection.json").read_bytes())
    study = json.loads(composition.STUDY.read_bytes())
    if not selection["qualifies"] or not qualifies(study, **selection["results"]["retain"]):
        raise ValueError("No qualifying update")
    reader = DirectReader(*attribution.checkpoint(base, "retain", seed, 4))
    if reader.guard != selection["guard"]:
        raise ValueError("The boundary changed after selection")
    results = {}
    for split, path in [("dev", projection.DEV), ("control", attribution.ORIGINAL)]:
        record = attribution.read_dev(reader, path, reader.adapter)
        record.update(seed=seed, evidence_sha256=reader.digest, guard=reader.guard)
        if seed == 42:
            saved = selection["results"]["retain"][split]
            combined = json.loads((ROOT / "composition/selection.json").read_bytes())
            source = composition.DEVELOPMENT if split == "dev" else ROOT / "composition/control.json"
            answers, _ = proposed(cases(path), source, combined[split]["record"])
            if (
                reader.adapter != combined["adapter_sha256"]
                or saved["results"] != record["results"]
                or apply(answers, saved["margins"], reader.guard) != record["answers"]
            ):
                raise ValueError("Individual answers differ from the selected update")
        write(DIRECT / str(seed) / f"{split}.json", record)
        results[split] = record["results"]
    passed = attribution.improves(
        study["results"]["original-none"], results["dev"]
    ) and attribution.retains_controls(results["control"])
    print("Seed", seed, "qualified:", passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "repeat"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), nargs="+", default=(42, 43, 44))
    args = parser.parse_args()
    if args.action == "select":
        select(Encoder(args.directory, "9B"))
    else:
        base = ContextReader(args.directory)
        for seed in args.seed:
            repeat(base, seed)
