"""Compare the frozen writer-focused question on new, paired messages."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from socialite import affect
from socialite.assets import CACHE, REVISION, digest
from socialite.context import ContextReader, Encoder, REVISIONS
from training import choice_fusion, eight, focus, specialists
from training.goemotions import fingerprint
from training.replay import write

WRITING = Path("data/affect/focus.tsv")
BENCH = Path("benchmarks/affect/focus")
SELECTION = Path("benchmarks/affect/choice-fusion/selection.json")
OUTPUT = focus.OUTPUT


def writing(path=WRITING):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    index = {r["id"]: r for r in rows}
    writers = {i[:-2] for i in index}
    if (len(writers) != 8 or len(rows) != 256 or len({fingerprint(r["text"]) for r in rows}) != 256
            or set(index) != {f"{w}{i:02}" for w in writers for i in range(1, 33)}):
        raise ValueError("Expected 32 distinct messages from each of eight sessions")
    for r in rows:
        if (set(r) != {"id", "form", "label", "text"} or r["form"] not in eight.FORMS
                or r["text"] != r["text"].strip() or not r["text"]):
            raise ValueError("Invalid message or description")
    batches = [[], []]
    for writer in sorted(writers):
        group = [index[f"{writer}{i:02}"] for i in range(1, 33)]
        singles, left, right = group[:16], group[16:24], group[24:]
        forms = Counter(r["form"] for r in group)
        if (any(Counter(r["label"] for r in part) != Counter(eight.CHOICES * copies)
                for part, copies in [(singles, 2), (left, 1), (right, 1)])
                or any(a["label"] == b["label"] for a, b in zip(left, right, strict=True))
                or min(forms["indirect"], forms["casual"]) < 4):
            raise ValueError(f"Incorrect reference distribution or unchanged pair for {writer}")
        # Each outside session sees only one side. Do not reveal pair positions or writer IDs.
        batches[0].extend(singles[:8] + left)
        batches[1].extend(singles[8:] + right)
    return [sorted(batch, key=lambda r: hashlib.sha256(f"focus:{r['id']}".encode()).digest()) for batch in batches]


def originals(texts, directory):
    head = affect.load(affect.WEIGHTS, REVISIONS["9B"])
    encoder = Encoder(directory, "9B")
    focus.states("fiction", texts, encoder)
    values = np.concatenate([affect.predict(encoder, [text], head) for text in texts])
    specialists.save(OUTPUT / "socialite.npz", texts, digest(affect.WEIGHTS), values)
    del encoder
    qwen = eight.qwen(texts, directory)
    tone = eight.tone(texts)
    np.savez(OUTPUT / "direct.npz", labels=eight.CHOICES, tone_revision=REVISION, revision=REVISIONS["9B"],
             questions=hashlib.sha256(eight.questions(texts).encode()).hexdigest(), qwen=qwen, tone=tone)


def predictions(texts, include):
    selection = json.loads(SELECTION.read_bytes())
    development = json.loads((OUTPUT / "development.json").read_bytes())
    if (not selection["qualifies"] or digest(SELECTION) != development["previous"]
            or selection["labels"] != list(eight.CHOICES) or development["fit"] != digest(OUTPUT / "fit.json")):
        raise ValueError("Changed fit or earlier validation control")
    x = focus.states("fiction", texts)
    decisions = focus.predict(x)
    path = OUTPUT / "direct.npz"
    with np.load(path, allow_pickle=False) as data:
        if (str(data["questions"]) != hashlib.sha256(eight.questions(texts).encode()).hexdigest()
                or data["labels"].tolist() != list(eight.CHOICES) or str(data["revision"]) != REVISIONS["9B"]
                or str(data["tone_revision"]) != REVISION):
            raise ValueError("Changed messages, choice order or reader")
        scores = {k: data[k].astype(np.float64) for k in ("tone", "qwen")}
    if any(a.shape != (len(x), 8) or not np.isfinite(a).all() for a in scores.values()):
        raise ValueError("Missing or invalid baseline scores")
    decisions.update({k: v.argmax(1) for k, v in scores.items()})
    sources = dict(direct=digest(path), selection=digest(SELECTION), fit=development["fit"],
                   development=digest(OUTPUT / "development.json"), writing=digest(WRITING),
                   states=hashlib.sha256(x.astype("<f4").tobytes()).hexdigest())
    for name in ["socialite", *include]:
        revision = digest(affect.WEIGHTS) if name == "socialite" else specialists.MODELS[name][1]
        path = OUTPUT / f"{name}.npz"
        raw = specialists.load(path, texts, revision)[:, choice_fusion.COLUMNS].astype(np.float64)
        sources[name] = digest(path)
        decisions[name] = raw.argmax(1)
        p = np.clip(raw, 1e-6, 1 - 1e-6)
        scores[name] = np.log(p) - np.log1p(-p)
    for name, values, _ in choice_fusion.conditions(scores):
        decisions[name] = choice_fusion.apply(values, selection["fits"][name]["full"])
    return decisions, sources, development["results"], scores


def score(rows, decisions, dev):
    labels = np.array([eight.CHOICES.index(r["label"]) for r in rows])
    forms = np.array([r["form"] for r in rows])
    groups = np.array([r["id"][:-2] for r in rows])
    report = eight.summarize(labels, groups, decisions, forms, reference="joint")
    ids = {r["id"]: i for i, r in enumerate(rows)}
    singles = [i for k, i in ids.items() if int(k[-2:]) <= 16]
    pairs = [(i, ids[f"{k[:-2]}{int(k[-2:]) + 8}"]) for k, i in ids.items() if 17 <= int(k[-2:]) <= 24]
    results = report["readers"]
    for name, prediction in decisions.items():
        hit = prediction == labels
        row = results[name]
        row["singles"] = int(hit[singles].sum())
        row["pairs"] = int(hit[np.array(pairs)].all(axis=1).sum())
        row["writers"] = {w: int(hit[groups == w].sum()) for w in sorted(set(groups.tolist()))}
    new = results["joint"]
    gaps = report["gaps"]
    criteria = {k: (gaps[k]["interval"][0] > 0 and gaps[k]["omit_writer"][0] > 0
                    and new["pairs"] > results[k]["pairs"]) for k in ("tone", "socialite")}
    for k in ("balanced-qwen", "output"):
        criteria[k] = new["correct"] >= results[k]["correct"] and new["pairs"] >= results[k]["pairs"]
    criteria["development"] = (dev["joint"]["balanced"] > dev["socialite"]["balanced"]
                               and dev["joint"]["balanced"] >= dev["output"]["balanced"] - .01)
    return dict(**report, criteria=criteria, qualifies=all(criteria.values()),
                hidden_gain=gaps["output"]["simultaneous"][0] > 0)


def compare(batches, include, answers):
    rows = sum(batches, [])
    decisions, sources, dev, _ = predictions([r["text"] for r in rows], include)
    sources["requests"] = [hashlib.sha256(eight.questions([r["text"] for r in b]).encode()).hexdigest()
                           for b in batches]
    for folder in sorted(answers.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name in sources or folder.name in decisions:
            raise ValueError("An answer folder would replace another model")
        paths = [folder / f"{i}.txt" for i in (1, 2)]
        decisions[folder.name] = np.concatenate([eight.answers(p.read_text(), len(b))
                                                 for p, b in zip(paths, batches, strict=True)])
        sources[folder.name] = [digest(p) for p in paths]
    missing = sorted(specialists.MODELS.keys() - set(include))
    return dict(sha256=sources, absent_specialists=missing, **score(rows, decisions, dev))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("questions", "verify", "local", "specialist", "compare"))
    parser.add_argument("--batch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--include", choices=specialists.MODELS, nargs="*", default=list(specialists.MODELS))
    parser.add_argument("--answers", type=Path, default=BENCH / "answers")
    args = parser.parse_args()
    batches = writing()
    texts = [r["text"] for batch in batches for r in batch]
    if args.action == "questions":
        print(eight.questions([r["text"] for r in batches[args.batch - 1]]), end="")
    elif args.action == "verify":
        saved = json.loads((BENCH / "comparison.json").read_bytes())
        if digest(WRITING) != saved["sha256"]["writing"]:
            raise ValueError("Changed writer comparison")
        reader = ContextReader(args.directory)
        codes = dict(zip(eight.LETTERS, eight.CHOICES, strict=True))
        corrected, plain = (saved["readers"][k]["decisions"] for k in ("joint", "names"))
        for i, (text, a, b) in enumerate(zip(texts, corrected, plain, strict=True), 1):
            if reader.writer(text) != dict(choice=codes[a], question_choice=codes[b], forced_choice=True):
                raise ValueError(f"Packaged reader disagrees on message {i}")
        print(f"Verified both choices for {len(texts)} messages")
    elif args.action == "local":
        originals(texts, args.directory)
    elif args.action == "specialist":
        for name in args.include:
            model = specialists.Specialist(name, "cpu")
            scores = model.predict(texts)
            for i in specialists.spot_checks(texts):
                np.testing.assert_allclose(scores[i], model.predict([texts[i]])[0], atol=2e-4, rtol=0)
            specialists.save(OUTPUT / f"{name}.npz", texts, specialists.MODELS[name][1], scores)
            del model
    else:
        report = compare(batches, args.include, args.answers)
        write(OUTPUT / "comparison.json", report)
        for name, row in report["readers"].items():
            print(name, row["correct"], row["pairs"], row["singles"])
        print(report["criteria"], report["qualifies"], report["hidden_gain"])
