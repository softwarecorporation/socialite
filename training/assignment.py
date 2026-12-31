"""Learn which of two readings to use when they disagree, without changing either one."""

from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from socialite import affect, writer
from socialite.assets import digest, verify
from socialite.context import REVISIONS
from training import averaging, choice_fusion as fusion, eight, focus, focus_exam, specialists
from training.goemotions import fingerprint
from training.other_scores import correct

PRONOUNS = [set(s.split()) for s in (
    "i me my mine myself", "we us our ours ourselves", "you your yours yourself yourselves",
    "he him his himself she her hers herself they them their theirs themselves",
)]
INPUTS = {"scores": slice(0, 8), "pronouns": slice(8, 12), "joint": slice(None)}
BASELINE = focus_exam.BENCH / "averaging.json"


def features(texts, original, question):
    columns = []
    for scores, other in ((original, question), (question, original)):
        second, first = np.sort(scores, axis=1)[:, -2:].T
        rival = scores[np.arange(len(texts)), other.argmax(1)]
        columns.extend((scores.argmax(1) == 0, first - second, first - rival, scores[:, 1:].max(1) - scores[:, 0]))
    words = [set(re.findall(r"\w+", text.casefold())) for text in texts]
    return np.column_stack([*columns, *[[bool(group & row) for row in words] for group in PRONOUNS]])


def fit(x, original, question, labels):
    won = question == labels
    decisive = won ^ (original == labels)
    target = won[decisive]
    if not target.any() or target.all():
        raise ValueError("Each reading must win some disagreements")
    values = x[decisive]
    mean, scale = values.mean(0), np.maximum(values.std(0), 1e-7)
    design = np.column_stack([(values - mean) / scale, np.ones(len(values))])
    w = correct(design, np.zeros(len(values)), target)
    weights = w[:-1] / scale
    return dict(original=int((~target).sum()), question=int(target.sum()),
                weights=weights.tolist(), bias=float(w[-1] - np.einsum("i,i", mean, weights)))


def choose(x, original, question, model):
    odds = np.einsum("ij,j->i", x, model["weights"]) + model["bias"]
    if not np.isfinite(odds).all():
        raise ValueError("Nonfinite assignment scores")
    return np.where(odds > 0, question, original)


def inputs(split, previous):
    if split == "fiction":
        rows = sum(focus_exam.writing(), [])
        texts = [r["text"] for r in rows]
        labels = np.array([writer.CHOICES.index(r["label"]) for r in rows])
        keep = np.ones(len(texts), bool)
        path = focus.OUTPUT / "socialite.npz"
        source = json.loads((focus_exam.BENCH / "comparison.json").read_bytes())["sha256"]
        original = source["socialite"]
    else:
        texts, keep, labels, _, _ = fusion.panel(split)
        path = fusion.SCORES / "socialite" / f"{split}.npz"
        record = focus_exam.SELECTION if split == "dev" else focus_exam.SELECTION.with_name(f"{split}.json")
        original = json.loads(record.read_bytes())["sha256"]["socialite"]
        if split == "eight":
            source = previous["transfer"]
        else:
            name = "transfer" if split == "dev" else "test"
            source = json.loads((focus_exam.BENCH / f"{name}.json").read_bytes())
    scores = specialists.load(verify(path, original), texts, digest(affect.WEIGHTS))[keep][:, fusion.COLUMNS].astype(float)
    texts = [s for s, use in zip(texts, keep, strict=True) if use]
    head = writer.load(writer.WEIGHTS, REVISIONS["9B"])
    checksum = sha256()
    raw, trained = [], []
    for block in focus.state_blocks(split, texts):
        checksum.update(block.astype("<f4", copy=False).tobytes())
        raw.append(block[:, -fusion.N:].astype(float))
        trained.append(writer.scores(block.astype(float), head).argmax(1))
    if checksum.hexdigest() != source["states"]:
        raise ValueError("Writer question states changed")
    return texts, labels, scores, np.concatenate(raw), np.concatenate(trained)


def compare():
    previous = json.loads(BASELINE.read_bytes())
    verify(writer.WEIGHTS, previous["writer"])
    with np.load(affect.WEIGHTS, allow_pickle=False) as data:
        cutoff = float(data["thresholds"][fusion.COLUMNS[0]])
    panels, fits = {}, {}
    for name, split in (("development", "dev"), ("comments", "test"), ("eight", "eight"), ("roles", "fiction")):
        texts, labels, scores, raw, trained = inputs(split, previous)
        keys = [fingerprint(s) for s in texts]
        p = scores.clip(1e-6, 1 - 1e-6)
        logits = np.log(p) - np.log1p(-p)
        x = features(texts, logits, raw)
        original, question = scores.argmax(1), raw.argmax(1)
        preds = dict(original=original, question=question, writer=trained,
                     average=(averaging.probabilities(logits) + averaging.probabilities(raw)).argmax(1),
                     winner=np.where(original == 0, 0, question), half=np.where(scores[:, 0] >= .5, 0, question),
                     threshold=np.where(scores[:, 0] >= cutoff, 0, question))
        if split == "dev":
            training = set(keys)
            folds = np.array([int.from_bytes(k[:4], "big") % 5 for k in keys])
        elif training.intersection(keys):
            raise ValueError("Repeated development text")
        for arm, cols in INPUTS.items():
            a = x[:, cols]
            if split == "dev":
                held = np.full(len(labels), -1)
                parts = []
                for i in range(5):
                    test = folds == i
                    model = fit(a[~test], original[~test], question[~test], labels[~test])
                    held[test] = choose(a[test], original[test], question[test], model)
                    parts.append(model)
                fits[arm] = dict(folds=parts, full=fit(a, original, question, labels))
                preds[arm] = held
            else:
                preds[arm] = choose(a, original, question, fits[arm]["full"])
        results = {}
        if split == "fiction":
            ids = {r["id"]: i for i, r in enumerate(sum(focus_exam.writing(), []))}
            pairs = [(i, ids[f"{k[:-2]}{int(k[-2:]) + 8}"]) for k, i in ids.items() if 17 <= int(k[-2:]) <= 24]
        if split == "eight":
            forms = np.array([r["form"] for r in eight.writing()])
        for key, pred in preds.items():
            hit = pred == labels
            result = fusion.measure(labels, pred)
            result.update(false=int(((pred != 0) & (labels == 0)).sum()), missed=int(((pred == 0) & (labels != 0)).sum()),
                          wrong_name=int((~hit & (pred != 0) & (labels != 0)).sum()),
                          gained=int((hit & (original != labels)).sum()), lost=int((~hit & (original == labels)).sum()))
            if split == "fiction":
                result["pairs"] = int(hit[np.array(pairs)].all(1).sum())
            if split == "eight":
                result["forms"] = {k: int(hit[forms == k].sum()) for k in eight.FORMS}
            results[key] = result
        if split == "dev":
            reference = json.loads((focus_exam.BENCH / "development.json").read_bytes())["results"]
            for key, old in (("original", "socialite"), ("question", "names"), ("writer", "joint")):
                if results[key]["confusion"] != reference[old]["confusion"]:
                    raise ValueError(f"Different development answers: {key}")
        else:
            for key, old in (("original", "socialite"), ("question", "names"), ("average", "raw-names"), ("writer", "writer")):
                if results[key]["confusion"] != previous["panels"][name]["readers"][old]["confusion"]:
                    raise ValueError(f"Different baseline answers: {name}, {key}")
        panels[name] = dict(rows=len(texts), ceiling=int(((question == labels) | (original == labels)).sum()), readers=results)
    dev = panels["development"]["readers"]
    rates = {k: [panels[n]["readers"][k]["accuracy"] for n in ("comments", "eight", "roles")] for k in dev}
    controls = [rates[k] for k in ("original", "question", "average", "scores", "pronouns")]
    checks = dict(development=all(dev["joint"][k] > dev["original"][k] for k in ("accuracy", "balanced")),
                  neutral=dev["joint"]["false"] <= dev["original"]["false"],
                  mean=sum(rates["joint"]) > max(map(sum, controls)), minimum=min(rates["joint"]) > max(map(min, controls)),
                  comments=rates["joint"][0] + .02 >= rates["original"][0],
                  fiction=all(rates["joint"][i] + .05 >= rates["question"][i] for i in (1, 2)),
                  swaps=panels["roles"]["readers"]["joint"]["pairs"] >= 53)
    return dict(protocol=digest(Path(__file__).with_suffix(".md")), previous=digest(BASELINE), labels=list(writer.CHOICES),
                threshold=cutoff, fits=fits, panels=panels, checks=checks, qualifies=all(checks.values()))


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
