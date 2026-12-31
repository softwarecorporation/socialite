"""Compare frozen readers on masked first-person accounts, publishing aggregates only."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from tokenizers import Tokenizer

from socialite import affect, encode, query, writer
from socialite.assets import CACHE, FILES, digest, download, verify
from socialite.context import Encoder, REVISIONS
from training import averaging, beneficiaries, choice_fusion as fusion, eight, scene
from training.goemotions import fingerprint
from training.replay import write

ROOT = CACHE / "affect" / "crowd"
ARCHIVE = ROOT / "crowd-envent.zip"
URL = "https://www.emotionanalysis.de/assets/downloads/data/crowd-envent.zip"
SOURCE = "60e965aa42a792cdd469f6164f68d1820ec1d30d651e888975a602b73b2f1875"
DATA = "ef5f8dc3c890a8b596994b4e49c7b12fed18cdb59edc4366214b48f893b06642"
AVERAGE = Path("benchmarks/affect/focus/averaging.json")
PLAN = Path(__file__).with_suffix(".md")


def sample():
    with ZipFile(verify(ARCHIVE, SOURCE)) as z:
        raw = z.read("crowd-envent/crowd-envent.jsonl")
    if sha256(raw).hexdigest() != DATA:
        raise ValueError("Changed Emotion Hub records")
    records = [json.loads(line) for line in raw.splitlines()]
    rows = [r for r in records if r["meta"]["paper_test_set"] is True]
    if len(rows) != 1200 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Changed paper cohort")
    known = beneficiaries.earlier()
    known.update(fingerprint(r["sentence"]) for split in ("train", "val", "test") for r in scene.scenes(split))
    turns = beneficiaries.ROOT / "inputs.json"
    verify(turns, json.loads((beneficiaries.ROOT / "source.json").read_bytes())["inputs"])
    known.update(fingerprint(s) for _, text, prev, _ in json.loads(turns.read_bytes()) for s in (text, prev))
    counts = Counter(fingerprint(r["text"]) for r in rows)
    seen, eligible, selected = Counter(), Counter(), []
    key = lambda r: sha256(("account:" + r["id"]).encode()).digest()
    for r in sorted(rows, key=key):
        if (r["license"] != "CC-BY-4.0" or r["split"] != "test" or r["perspective"] != "writer"
                or r["annotation"] != "self" or r["labeling"] != "single" or r["lang"] != "en"):
            raise ValueError("Unexpected text or reuse terms")
        label, = r["emotions"]["original"]
        if label == "no-emotion":
            label = "neutral"
        if label not in writer.CHOICES or label == "amusement":
            continue
        seen[label] += 1
        fp = fingerprint(r["text"])
        if counts[fp] != 1 or fp in known:
            continue
        eligible[label] += 1
        if eligible[label] <= 48:
            selected.append((r["text"], writer.CHOICES.index(label)))
    if len(selected) != 336 or len(seen) != 7 or set(seen.values()) != {100}:
        raise ValueError("Incomplete self-report sample")
    texts, labels = zip(*selected)
    source = dict(archive=SOURCE, data=DATA, plan=digest(PLAN), eligible=dict(eligible),
                  panel=sha256(json.dumps(selected).encode()).hexdigest(), previous=digest(AVERAGE),
                  decoder=REVISIONS["9B"], original=digest(affect.WEIGHTS), writer=digest(writer.WEIGHTS))
    return texts, np.array(labels), source


def tone_inputs(texts):
    tone = Tokenizer.from_file(str(verify(CACHE / "tokenizer.json", FILES["tokenizer.json"])))
    keep = np.array([not tone.encode(f'"{t.strip()}"').overflowing for t in texts])
    if keep.sum() != 330:
        raise ValueError("Changed Tone length limits")
    for text, take in zip(texts, keep, strict=True):
        if take:
            encode(tone, [(text, "")])
    return keep


def read(texts, source, directory):
    tone_inputs(texts)
    encoder = Encoder(directory, "9B")
    for t in texts:
        query.tokens(encoder.tokenizer, writer.question(t), writer.ANSWERS)
        if len(encoder.tokenizer.encode(affect.prompt(t), add_special_tokens=False).ids) > affect.MAX_TOKENS:
            raise ValueError("Overlong account")
    base = affect.load(affect.WEIGHTS, source["decoder"])
    head = writer.load(writer.WEIGHTS, source["decoder"])
    for start in range(0, len(texts), 24):
        out = ROOT / f"{start:03d}.npz"
        if out.exists():
            continue
        batch = []
        for text in texts[start:start + 24]:
            original = affect.predict(encoder, [text], base)[0, fusion.COLUMNS]
            state, raw = query.features(encoder, writer.question(text), writer.ANSWERS)
            corrected = writer.scores(np.concatenate((state, raw)), head)
            batch.append([original, raw, corrected])
        values = np.array(batch)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, source=json.dumps(source), start=start, values=values, checksum=sha256(values.tobytes()).hexdigest())
        tmp.replace(out)
        print("Accounts", start + len(batch), "of", len(texts), flush=True)


def compare(texts, gold, source):
    parts = []
    for start in range(0, len(texts), 24):
        with np.load(ROOT / f"{start:03d}.npz", allow_pickle=False) as data:
            block = data["values"]
            if (json.loads(str(data["source"])) != source or int(data["start"]) != start
                    or sha256(block.tobytes()).hexdigest() != str(data["checksum"])
                    or block.shape != (24, 3, fusion.N) or not np.isfinite(block).all()):
                raise ValueError("Changed account predictions")
            parts.append(block)
    original, raw, corrected = np.concatenate(parts).transpose(1, 0, 2)
    valid = tone_inputs(texts)
    tone = np.full(len(gold), fusion.N)
    tone[valid] = eight.tone([t for t, ok in zip(texts, valid, strict=True) if ok]).argmax(1)
    clipped = original.clip(1e-6, 1 - 1e-6)
    logits = np.log(clipped) - np.log1p(-clipped)
    fit = json.loads(AVERAGE.read_bytes())["fit"]
    a = averaging.probabilities(logits) + averaging.probabilities(raw)
    b = (averaging.probabilities(logits / fit["socialite"]["temperature"])
         + averaging.probabilities(raw / fit["names"]["temperature"]))
    choices = dict(average=a.argmax(1), calibrated=b.argmax(1), original=original.argmax(1),
                   question=raw.argmax(1), writer=corrected.argmax(1), tone=tone)
    hit = np.column_stack(list(choices.values())) == gold[:, None]
    total = hit.sum(0)
    rng = np.random.default_rng(1776)
    draws = np.zeros((10000, len(choices)), dtype=int)
    for label in np.unique(gold):
        group = np.flatnonzero(gold == label)
        draws += hit[rng.choice(group, (len(draws), len(group)))].sum(axis=1)
    centered = draws - total
    radius = np.quantile(np.abs(centered[:, :1] - centered[:, 1:]).max(axis=1), .95)
    results, gaps = {}, {}
    for i, (name, prediction) in enumerate(choices.items()):
        matrix = np.zeros((fusion.N, fusion.N + 1), dtype=int)
        np.add.at(matrix, (gold, prediction), 1)
        recall = [int(row[k]) / int(row.sum()) if row.sum() else None for k, row in enumerate(matrix)]
        results[name] = dict(correct=int(total[i]), accuracy=float(total[i] / len(gold)),
                             interval=(np.quantile(draws[:, i], [.025, .975]) / len(gold)).tolist(),
                             common=int(hit[valid, i].sum()), rejected=int(matrix[:, -1].sum()),
                             false_feelings=int(matrix[0, 1:-1].sum()), recall=recall, confusion=matrix.tolist())
        if name != "average":
            delta = total[0] - total[i]
            gaps[name] = dict(delta=float(delta / len(gold)), gained=int((hit[:, 0] & ~hit[:, i]).sum()),
                              lost=int((~hit[:, 0] & hit[:, i]).sum()),
                              simultaneous=((delta + np.array([-radius, radius])) / len(gold)).tolist())
    return dict(source=source, rows=len(gold), common=int(valid.sum()), tone=FILES["model.opt.onnx"],
                labels=[*writer.CHOICES, "rejected"], counts=np.bincount(gold).tolist(), readers=results,
                gaps=gaps, qualifies=all(r["simultaneous"][0] > 0 for r in gaps.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "read", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.action == "prepare":
        download(URL, ARCHIVE, SOURCE)
    texts, gold, source = sample()
    print(source)
    if args.action == "read":
        read(texts, source, args.directory)
    elif args.action == "compare":
        report = compare(texts, gold, source)
        write(ROOT / "comparison.json", report)
        for name, result in report["readers"].items():
            print(name, result["correct"], result["common"], result["false_feelings"], result["interval"])
