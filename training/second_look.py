"""Diagnose missing roles without turning rejected inputs into claims."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder, REVISIONS
from training import beneficiaries, exam, joint, presence, recipient
from training.replay import write

BENCH = joint.PUBLISHED.parent
LABELS = (*recipient.LABELS, "abstained", "rejected")
FIT = BENCH / "presence/recipient.json"


def fiction():
    rows, records = joint.local(joint.PUBLISHED)
    source = joint.PUBLISHED / "comparison.json"
    if joint.replay(joint.PUBLISHED) != json.loads(source.read_bytes()):
        raise ValueError("Changed fictional passages or reader responses")

    def project(answers):
        roles = recipient.roles(np.stack([presence.project(answers[k]) for k in rows]))
        return np.where([answers[k]["status"] == "ok" for k in rows], roles, LABELS.index("abstained"))

    original = records["original"]
    baseline = project(original["answers"])
    alone = project(original["answers"] | original["repeated_without_previous"])
    controls = {"revised": project(records["socialite"]["answers"])}
    for folder in sorted((joint.PUBLISHED / "answers").iterdir()):
        if folder.is_dir():
            answers = {}
            for i, batch in enumerate(exam.batches(rows), 1):
                answers.update(exam.responses(rows, batch, (folder / f"{i}.txt").read_text(encoding="utf-8")))
            controls[folder.name] = project(answers)
    gold = recipient.roles(np.stack([presence.bits(row[2]) for row in rows.values()]))
    return rows, gold, baseline, alone, controls, digest(source)


def negotiation():
    source = BENCH / "beneficiaries/comparison.json"
    study = json.loads(source.read_bytes())
    metadata = study["source"]
    root = beneficiaries.ROOT
    sample = json.loads(verify(root / "inputs.json", metadata["inputs"]).read_bytes())
    saved = json.loads((root / "readings.json").read_bytes())
    if (metadata["sha256"] != beneficiaries.SHA256 or saved["source"] != metadata
            or beneficiaries.compare(sample, saved["answers"]) != study["results"]):
        raise ValueError("Changed negotiation comparison")
    rows = {i: (t, previous) for i, (_, t, previous, _) in enumerate(sample)}
    gold = np.array([LABELS.index(role) for _, _, _, role in sample])
    baseline, alone = np.array([[LABELS.index(full[0]), LABELS.index(single[0])]
                                for full, single in saved["answers"]]).T
    return rows, gold, baseline, alone, {}, digest(source)


def tally(gold, pred):
    matrix = np.zeros((4, len(LABELS)), dtype=int)
    np.add.at(matrix, (gold, pred), 1)
    additions = np.where(pred < 4, pred, 0) & ~gold
    return dict(correct=int(matrix.trace()), extras=int(((additions & 1) + (additions >> 1)).sum()),
                swaps=int(matrix[1, 2] + matrix[2, 1]), confusion=matrix.tolist())


def panel(name, data, weights, encoder):
    rows, gold, baseline, alone, controls, source = data
    missing = baseline == LABELS.index("abstained")
    subset = {k: row for (k, row), keep in zip(rows.items(), missing, strict=True) if keep}
    if (len(rows), len(subset)) != {"fiction": (160, 9), "negotiation": (192, 62)}[name]:
        raise ValueError("Unexpected number of abstentions")
    x = recipient.states(name, subset, encoder)
    retries = dict(alone=alone[missing], self=np.ones(len(x), int), none=np.zeros(len(x), int),
                   raw=x[:, -4:].argmax(1))
    for key, values in recipient.views(x).items():
        scores = np.einsum("ij,jk->ik", values, weights[key]) + weights[key + "_bias"]
        retries[key] = scores.argmax(1)
    answers = {"original": baseline, **controls}
    for key, retry in retries.items():
        result = baseline.copy()
        result[missing] = retry
        answers[key] = result
    results = {key: dict(all=tally(gold, a), missing=tally(gold[missing], a[missing]))
               for key, a in answers.items()}
    n = results["joint"]["missing"]["correct"]
    checks = dict(recovery=5 * n >= 4 * len(x),
                  simple=all(n > results[k]["missing"]["correct"] for k in ("alone", "self", "none", "raw")))
    if name == "negotiation":
        other = results["joint"]["missing"]["confusion"][2]
        checks["other"] = 2 * other[2] >= sum(other)
    return dict(source=source, rows=len(rows), missing=len(x), states=sha256(x.tobytes()).hexdigest(),
                readers=results, checks=checks)


def compare(encoder=None):
    fit = json.loads(FIT.read_bytes())
    if (fit["question"] != recipient.question("…", "…") or fit["revision"] != REVISIONS["9B"]
            or fit["labels"] != list(recipient.LABELS) or fit["source"] != [digest(p) for p in presence.TRAIN]):
        raise ValueError("Changed recipient question, decoder or training data")
    with np.load(verify(recipient.ROOT / "weights.npz", fit["weights"]), allow_pickle=False) as saved:
        weights = dict(saved)
    panels = {name: panel(name, rows(), weights, encoder)
              for name, rows in (("fiction", fiction), ("negotiation", negotiation))}
    return dict(fit=digest(FIT), labels=LABELS, panels=panels,
                qualifies=all(all(p["checks"].values()) for p in panels.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    report = compare(None if args.replay else Encoder(args.directory, "9B"))
    write(recipient.ROOT / "second-look.json", report)
    for name, study in report["panels"].items():
        print(name, study["checks"], {k: r["missing"]["correct"] for k, r in study["readers"].items()})
