"""Compare local, constrained speaker readings with the corrected CEI archives."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from socialite import query
from socialite.assets import CACHE, digest, download, verify
from socialite.context import Encoder, REVISIONS
from training import cei_score as score, scene
from training.replay import write

ROOT = CACHE / "affect" / "cei"
DATA = "https://huggingface.co/datasets/jonc/cei-benchmark/resolve/251afdb2eb98147fd3bb3fd97d0217c5be9a5c70/"
ARCHIVE = "https://raw.githubusercontent.com/jon-chun/cei-tom-dataset-base/ef39daebccc0012cef7fc6970c96fbaac7808050/"
PINS = Path(__file__).with_suffix(".json")
TEMPLATE = "scripts/run_pipeline_dmlr2026.py"
SIZES = {"train": 211, "validation": 48, "test": 41}
VIEWS = ("full", "words", "situation")
FIT = ROOT / "fit.json"
WEIGHTS = ROOT / "fit.npz"


def source(name):
    path = ROOT / Path(name).name
    return path.with_suffix(".txt") if name == TEMPLATE else path


def uid(row):
    return f"{row['subtype']}::{row['id']}"


def corpus():
    pins = json.loads(PINS.read_bytes())
    # The split release trims 31 fields and changes two adjudications. Match the archive.
    originals = {}
    for key, pin in pins.items():
        if not key.startswith("data/human-gold/"):
            continue
        subtype = Path(key).stem.removeprefix("data_")
        with verify(source(key), pin).open(encoding="utf-8", newline="") as f:
            for entry in csv.DictReader(f):
                originals[f"{subtype}::{entry['id']}"] = entry
    rows = {}
    fields = {"context": "sd_situation", "speaker": "sd_speaker_role",
              "listener": "sd_listener_role", "utterance": "sd_utterance"}
    seen = {field: set() for field in ("context", "utterance")}
    for split, count in SIZES.items():
        key = f"data/{split}.csv"
        with verify(source(key), pins[key]).open(encoding="utf-8", newline="") as f:
            rows[split] = list(csv.DictReader(f))
        if len(rows[split]) != count:
            raise ValueError(f"Unexpected number of CEI rows in {split}")
        for row in rows[split]:
            original = originals.pop(uid(row))
            votes = [v.strip().lower() for k, v in original.items() if k.startswith("sl_plutchik_primary_")]
            if (sorted(votes) != sorted(row[f"ann{i}_emotion"] for i in (1, 2, 3))
                    or any(row[k] != original[v].strip() for k, v in fields.items())):
                raise ValueError(f"Inconsistent CEI versions for {uid(row)}")
            row.update({k: original[v] for k, v in fields.items()})
            row["split_label"] = row["gold_standard"]
            row["gold_standard"] = original["gold_standard"].strip().lower()
        for field, earlier in seen.items():
            values = {" ".join(row[field].casefold().split()) for row in rows[split]}
            if earlier & values:
                raise ValueError(f"Repeated CEI {field} across splits")
            earlier.update(values)
    all_rows = sum(rows.values(), [])
    types = Counter(row["subtype"] for row in all_rows)
    if originals or len(types) != 5 or set(types.values()) != {60} or len(seen["context"]) != len(all_rows):
        raise ValueError("Unexpected CEI groups or repeated situations")
    # Match the release's regex extraction, not the interpreted Python constant.
    script = verify(source(TEMPLATE), pins[TEMPLATE]).read_text(encoding="utf-8")
    template, = re.findall(r'DMLR_BASELINE_PROMPT = """(.*?)"""', script, re.S)
    return rows, template


def question(template, row, view):
    if view not in VIEWS:
        raise ValueError("Unknown CEI control")
    return template.format(situation="" if view == "words" else row["context"],
                           speaker_role="" if view == "words" else row["speaker"],
                           listener_role="" if view == "words" else row["listener"],
                           utterance="" if view == "situation" else row["utterance"])


def archived(rows, template):
    expected = {uid(row): (row["gold_standard"], sha256(question(template, row, "full").encode()).hexdigest()[:16])
                for row in rows}
    answers, models = {}, {}
    for path, sha in json.loads(PINS.read_bytes()).items():
        if not path.endswith("__base.jsonl"):
            continue
        name = Path(path).name.removesuffix("__base.jsonl")
        found = {}
        for line in verify(source(path), sha).read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            key = item["uid"]
            if (key in found or key != uid(item) or expected.get(key) != (item["gold"], item["prompt_hash"])
                    or item["arm"] != "schema" or item["model"] != name or item["mode"] != "base"
                    or models.setdefault(name, item["model_id"]) != item["model_id"]):
                raise ValueError(f"Mismatched CEI response for {key} in {name}")
            raw = (item["raw_response"] or "").strip()
            match = re.search(r'"emotion"\s*:\s*"([^"]*)"', raw, re.I)
            label = (match[1].strip() if match else raw.strip('".{}')).lower()
            found[key] = score.LABELS.index(label) if label in score.LABELS else -1
        if found.keys() != expected.keys():
            raise ValueError(f"Incomplete CEI archive for {name}")
        answers[name] = np.array([found[uid(row)] for row in rows])
    if len(models) != 7:
        raise ValueError("Expected seven corrected CEI base runs")
    return answers, models


def prompt(content):
    if "<|" in content or "|>" in content:
        raise ValueError("Unexpected chat control marker")
    return (f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"
            '<think>\n\n</think>\n\n{"emotion": "')


def starts(tokenizer, text):
    prefix = tokenizer.encode(text, add_special_tokens=False).ids
    choices = []
    for label in score.LABELS:
        ids = tokenizer.encode(text + label + '"', add_special_tokens=False).ids
        if ids[:len(prefix)] != prefix or not len(prefix) < len(ids) <= 512:
            raise ValueError("Emotion name changes prefix or exceeds token limit")
        choices.append(tokenizer.decode([ids[len(prefix)]]))
    # query.features also checks that these are distinct one-token completions.
    return choices


def states(split, rows, template, view, encoder=None):
    directory = ROOT / view
    directory.mkdir(exist_ok=True)
    blocks = []
    for i in range(0, len(rows), 16):
        texts = [prompt(question(template, row, view)) for row in rows[i:i + 16]]
        signature = json.dumps([REVISIONS["9B"], query.LAYER, score.LABELS, texts]).encode()
        key = sha256(signature).hexdigest()
        path = directory / f"{split}-{i:03}.npz"
        if encoder is not None and not path.exists():
            features = [query.features(encoder, p, starts(encoder.tokenizer, p), check=j == 0)
                        for j, p in enumerate(texts)]
            hidden, scores = zip(*features, strict=True)
            h, z = np.array(hidden, dtype=np.float16), np.array(scores, dtype=np.float32)
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                staged = Path(tmp) / path.name
                np.savez(staged, key=key, h=h, z=z, sha=sha256(h.tobytes() + z.tobytes()).hexdigest())
                staged.replace(path)
            print(split, view, i + len(texts), "of", len(rows), flush=True)
        with np.load(path, allow_pickle=False) as data:
            h, z = data["h"], data["z"]
            if (str(data["key"]) != key or str(data["sha"]) != sha256(h.tobytes() + z.tobytes()).hexdigest()
                    or h.shape != (len(texts), 4096) or z.shape != (len(texts), score.N)
                    or h.dtype != np.float16 or z.dtype != np.float32 or not np.isfinite(z).all()
                    or not np.allclose(np.linalg.norm(h.astype(float), axis=1), 1, atol=.001)):
                raise ValueError(f"Changed CEI feature shard {path}")
            blocks.append(np.column_stack((h, z)))
    x = np.concatenate(blocks).astype(np.float64)
    x[:, -score.N:] -= x[:, -score.N:].mean(1, keepdims=True)
    return x


def probabilities(logits):
    exp = np.exp(logits - logits.max(1, keepdims=True))
    return exp / exp.sum(1, keepdims=True)


def supervised(rows, x, weights, outside):
    n = len(rows)
    estimates = {"untrained": probabilities(x["full"][:, -score.N:]),
                 "mean": np.broadcast_to(weights["prior"], (n, score.N))}
    for head in ("votes", "final", "scores", "words"):
        features = x["words"] if head == "words" else x["full"]
        if head == "scores":
            features = features[:, -score.N:]
        z = np.einsum("ij,jk->ik", features, weights[head + "_w"]) + weights[head + "_b"]
        estimates[head] = probabilities(z)
    choices = {k: v.argmax(1) for k, v in estimates.items()}
    choices["frequent"] = np.full(n, int(weights["frequent"]))
    return score.compare(rows, "votes", choices | outside, estimates)


def learn(rows, x):
    import torch

    torch.set_num_threads(1)
    gold, counts = score.targets(rows["train"])
    weights = dict(prior=counts.mean(0) / 3, frequent=np.bincount(gold).argmax())
    checks = {}
    for head in ("votes", "final", "scores", "words"):
        features = x["train"]["words" if head == "words" else "full"]
        targets = gold if head == "final" else counts / 3
        if head == "scores":
            features = features[:, -score.N:]
        widths = (score.N,) if head == "scores" else (4096, score.N)
        w, b, checks[head] = scene.fit(features, targets, widths, 1., classes=score.N)
        weights[head + "_w"], weights[head + "_b"] = w, b
    valid = supervised(rows["validation"], x["validation"], weights, {})
    np.savez(WEIGHTS, **weights)
    write(FIT, dict(inputs=signatures(x), weights=digest(WEIGHTS), objectives=checks, validation=valid))
    print("Fit SHA-256:", digest(FIT))


def signatures(x):
    inputs = {s: {v: sha256(a.tobytes()).hexdigest() for v, a in views.items()} for s, views in x.items()}
    return dict(sources=digest(PINS), protocol=digest(PINS.with_suffix(".md")), revision=REVISIONS["9B"],
                layer=query.LAYER, features=inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "extract", "fit", "test", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--fit", help="Frozen CEI fit digest, required after validation")
    args = parser.parse_args()
    if args.action == "fetch":
        for name, pin in json.loads(PINS.read_bytes()).items():
            url = DATA if Path(name).parent == Path("data") else ARCHIVE
            download(url + name, source(name), pin)
    rows, template = corpus()
    if args.action == "fetch":
        outside, models = archived(sum(rows.values(), []), template)
        print("Verified", sum(map(len, outside.values())), "responses for", list(models.values()))
        return
    if args.action == "extract":
        encoder = Encoder(args.directory, "9B")
        for split in ("train", "validation"):
            for view in VIEWS:
                states(split, rows[split], template, view, encoder)
        return
    x = {s: {v: states(s, rows[s], template, v) for v in VIEWS} for s in ("train", "validation")}
    if args.action == "fit":
        learn(rows, x)
        return
    if not args.fit:
        parser.error("Supply --fit after freezing the training result")
    record = json.loads(verify(FIT, args.fit).read_bytes())
    if record["inputs"] != signatures(x):
        raise ValueError("Training or validation inputs changed")
    verify(WEIGHTS, record["weights"])
    if args.action == "test":
        encoder = Encoder(args.directory, "9B")
        for view in VIEWS:
            states("test", rows["test"], template, view, encoder)
        return
    x["test"] = {v: states("test", rows["test"], template, v) for v in VIEWS}
    all_rows = sum(rows.values(), [])
    outside, names = archived(all_rows, template)
    local = {v: np.concatenate([x[s][v][:, -score.N:].argmax(1) for s in SIZES]) for v in VIEWS}
    direct = score.compare(all_rows, "full", local | outside)
    test = {k: a[-len(rows["test"]):] for k, a in outside.items()}
    with np.load(WEIGHTS, allow_pickle=False) as data:
        trained = supervised(rows["test"], x["test"], data, test)
    write(ROOT / "comparison.json", dict(fit=args.fit, inputs=signatures(x), archived=names,
                                         zero_shot=direct, supervised=trained))


if __name__ == "__main__":
    main()
