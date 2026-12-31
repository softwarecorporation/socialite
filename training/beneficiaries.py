"""Probe beneficiary attribution against human judgments of negotiation strategies."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from socialite import signals
from socialite.assets import CACHE, digest, download, verify
from socialite.context import ContextReader, REVISIONS
from training import brighter, goemotions
from training.goemotions import fingerprint
from training.replay import write

REVISION = "290898d2d08b6591db17005504e40ce00ac1028e"
SHA256 = "1fb8a0da5097d2b6564090021d9d72bd43c214e95a872f4abf9626730067fd72"
URL = f"https://huggingface.co/datasets/kchawla123/casino/resolve/{REVISION}/data/train-00000-of-00001.parquet"
ROOT = CACHE / "affect" / "beneficiaries"
ROLES = ("self", "other")
CHOICES = (*ROLES, "both", "none", "abstained", "rejected")


def earlier():
    seen = {fingerprint(t) for split in goemotions.SPLITS for t, _, _ in goemotions.rows(split)}
    seen.update(map(fingerprint, goemotions.disputed()[0]))
    for split in brighter.FILES:
        seen.update(map(fingerprint, brighter.table(split, ["text"])["text"]))
    for path in sorted(Path("data").rglob("*.tsv")):
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                seen.update(fingerprint(row[k]) for k in ("text", "previous") if row.get(k))
    return seen


def source():
    import pyarrow.parquet as parquet

    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = download(URL, Path(tmp) / "source.parquet", SHA256)
        if path.stat().st_size != 1_247_368:
            raise ValueError("Unexpected CaSiNo release")
        with parquet.ParquetFile(path) as file:
            names = [file.schema.column(i).path for i in range(len(file.schema))]
            fields = [s for s in names if s.startswith("annotations.") or (
                s.startswith("chat_logs.") and s.endswith((".id", ".text")))]
            if len(fields) != 3:
                raise ValueError("Missing dialogue or annotation fields")
            return file.read(columns=fields, use_threads=False).to_pylist()


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    dialogs = source()
    prior = earlier()
    counts, candidates = Counter(), []
    for d, dialog in enumerate(dialogs):
        turns = dialog["annotations"]
        if not turns:
            continue
        counts["annotated_dialogues"] += 1
        messages = dialog["chat_logs"]
        cursor, speaker = 0, None
        for j, (text, annotation) in enumerate(turns):
            # The chat also contains negotiation actions without a corresponding annotation.
            matches = [k for k in range(cursor, len(messages)) if messages[k]["text"] == text]
            if len(matches) != 1 or not text.strip():
                raise ValueError(f"Cannot uniquely align annotation {d}:{j}")
            k = matches[0]
            counts["shifted"] += k != j
            same = speaker == messages[k]["id"]
            counts["same_speaker"] += same
            previous = turns[j - 1][0] if j and not same else ""
            cursor, speaker = k + 1, messages[k]["id"]
            labels = set(annotation.split(","))
            owners = [k for k in ROLES if f"{k}-need" in labels]
            counts["turns"] += 1
            if len(owners) != 1:
                counts["both" if owners else "neither"] += 1
                continue
            counts[owners[0]] += 1
            if fingerprint(text) in prior:
                counts["overlap"] += 1
                continue
            key = hashlib.sha256(f"camp:{d}:{j}".encode()).digest()
            candidates.append((key, d, text, previous, owners[0]))
    counts["dialogues"] = len(dialogs)
    if len(dialogs) != 1030 or counts["annotated_dialogues"] != 396 or counts["turns"] != 4615:
        raise ValueError(f"Different release statistics: {counts}")
    kept, seen, sample = Counter(), set(), []
    for _, group, text, previous, role in sorted(candidates):
        signature = fingerprint(text)
        if signature in seen:
            counts["repeat"] += 1
            continue
        seen.add(signature)
        if kept[role] < 96:
            kept[role] += 1
            sample.append([group, text, previous, role])
    if min(kept[k] for k in ROLES) < 48:
        raise ValueError(f"Too few exclusive annotations: {counts}")
    path = ROOT / "inputs.json"
    write(path, sample)
    study = dict(revision=REVISION, sha256=SHA256, counts=dict(counts), sample=dict(kept),
                 groups=len({r[0] for r in sample}), previous=sum(bool(r[2]) for r in sample),
                 inputs=digest(path), decoder=REVISIONS["9B"],
                 instructions=hashlib.sha256(signals.INSTRUCTIONS.encode()).hexdigest())
    write(ROOT / "source.json", study)
    print(study)


def classify(reader, text, previous):
    if (any("<|" in x or "|>" in x for x in (text, previous)) or
            len(reader.encoder.tokenizer.encode(signals.prompt(text, previous), add_special_tokens=False).ids) > 512):
        return ["rejected", "rejected"]
    answer = reader.signals(text, previous)
    if answer["status"] == "abstained":
        return ["abstained", "abstained"]
    result = []
    for allowed in (("want", "need"), ("need",)):
        roles = {"self" if s["person"] == "speaker" else "other" for s in answer["signals"] if s["kind"] in allowed}
        result.append("both" if len(roles) == 2 else next(iter(roles), "none"))
    return result


def readings(directory, sample, metadata):
    reader = ContextReader(directory)
    path = ROOT / "readings.json"
    answers = []
    if path.exists():
        saved = json.loads(path.read_bytes())
        if saved["source"] != metadata:
            raise ValueError("Cannot reuse predictions on a different sample")
        answers = saved["answers"]
    for _, text, previous, _ in sample[len(answers):]:
        full = classify(reader, text, previous)
        alone = classify(reader, text, "") if previous else full
        answers.append([full, alone])
        if len(answers) % 8 == 0 or len(answers) == len(sample):
            interim = path.with_suffix(".tmp")
            write(interim, dict(source=metadata, answers=answers))
            interim.replace(path)
            print(len(answers), "of", len(sample), flush=True)


def compare(sample, answers):
    groups, group = np.unique([r[0] for r in sample], return_inverse=True)
    truth = np.array([r[-1] for r in sample])
    pairs = np.array(answers)
    if (pairs.shape != (len(truth), 2, 2) or not np.isin(pairs, CHOICES).all()
            or set(truth) != set(ROLES) or any(full != alone for (_, _, earlier, _), (full, alone)
                                              in zip(sample, answers, strict=True) if not earlier)):
        raise ValueError("Incomplete or inconsistent predictions")
    report = {}
    for col, scope in enumerate(("preferences_and_requirements", "requirements")):
        full, alone = pairs[:, :, col].T
        delta = (full == truth).astype(int) - (alone == truth)
        summary = dict(gained=int(sum(delta > 0)), lost=int(sum(delta < 0)))
        for mode, pred in (("full", full), ("alone", alone)):
            matrix = {label: dict(Counter(pred[truth == label].tolist())) for label in ROLES}
            recall = [np.mean(pred[truth == label] == label) for label in ROLES]
            summary[mode] = dict(counts=matrix, correct=int(sum(pred == truth)), balanced=float(np.mean(recall)))
        summary["difference"] = summary["full"]["balanced"] - summary["alone"]["balanced"]
        if col == 0:
            indices = np.random.default_rng(1776).integers(len(groups), size=(10000, len(groups)))
            rates = []
            for label in ROLES:
                subset = group[truth == label]
                totals = np.bincount(subset, minlength=len(groups))[indices].sum(axis=1)
                if not np.all(totals):
                    raise ValueError("A resample lacks one of the beneficiary groups")
                gains = np.bincount(subset, weights=delta[truth == label], minlength=len(groups))
                rates.append(gains[indices].sum(axis=1) / totals)
            summary["interval"] = np.quantile(np.mean(rates, axis=0), [0.025, 0.975]).tolist()
        report[scope] = summary
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "read", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        metadata = json.loads((ROOT / "source.json").read_bytes())
        if (metadata["decoder"] != REVISIONS["9B"] or metadata["sha256"] != SHA256
                or metadata["instructions"] != hashlib.sha256(signals.INSTRUCTIONS.encode()).hexdigest()):
            raise ValueError("The reader or data changed")
        sample = json.loads(verify(ROOT / "inputs.json", metadata["inputs"]).read_bytes())
        if args.action == "read":
            readings(args.directory, sample, metadata)
        else:
            records = json.loads((ROOT / "readings.json").read_bytes())
            if records["source"] != metadata:
                raise ValueError("Different sample or reader")
            result = compare(sample, records["answers"])
            write(ROOT / "comparison.json", dict(source=metadata, results=result))
            print(result)
