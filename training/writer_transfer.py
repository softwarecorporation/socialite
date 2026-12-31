"""Do the two writer answers hold up on the same human comments as the original readers?"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from socialite import writer
from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder, REVISIONS
from training import choice_fusion as fusion, choice_replay, focus, focus_exam
from training.replay import write

FIT = focus.OUTPUT / "transfer.json"
PREVIOUS = focus_exam.SELECTION.with_name("test.json")


def readings(split, encoder=None):
    texts, keep, labels, _, _ = fusion.panel(split)
    inputs = [text for text, use in zip(texts, keep, strict=True) if use]
    features = focus.states(split, inputs, encoder)
    head = writer.load(writer.WEIGHTS, REVISIONS["9B"])
    scores = writer.scores(features, head)
    raw = features[:, -fusion.N:]
    answers = dict(writer=scores.argmax(1), names=raw.argmax(1))
    if len(labels) != {"dev": 2312, "test": 2346, "eight": 256}[split]:
        raise ValueError("Unexpected writer evaluation set")
    return scores, raw, answers, sha256(features.astype("<f4").tobytes()).hexdigest()


def rules(original, corrected, raw):
    yield "balanced-writer", corrected[:, :, None], True
    yield "balanced-names", raw[:, :, None], True
    yield "with-names", np.stack((original, raw), axis=2), True
    both = np.stack((original, corrected), axis=2)
    yield "with-writer", both, True
    yield "frequency", both, False


def selection():
    old = json.loads(focus_exam.SELECTION.read_bytes())
    dev = json.loads((focus_exam.BENCH / "development.json").read_bytes())
    scores, _, gold, groups, _, manifest = fusion.inputs("dev")
    corrected, raw, choices, states = readings("dev")
    if (old["sha256"] != manifest or old["labels"] != list(writer.CHOICES) or not old["qualifies"]
            or states != dev["states"] or dev["previous"] != digest(focus_exam.SELECTION)):
        raise ValueError("Previous development inputs or labels changed")
    fits, held = fusion.cross_fit(rules(scores["socialite"], corrected, raw), gold, groups)
    results = {k: fusion.measure(gold, v) for k, v in (choices | held).items()}
    for k, source in (("writer", "joint"), ("names", "names")):
        if results[k]["confusion"] != dev["results"][source]["confusion"]:
            raise ValueError(f"Changed development decisions for {source}")
    results.update({k: old["results"][k] for k in ("combined", "balanced-socialite")})
    candidate = results["with-writer"]
    control = [results[k] for k in ("balanced-socialite", "balanced-writer", "combined")]
    fit = fits["with-writer"]
    checks = dict(positive=all(min(f["slopes"]) > 0 for f in [*fit["folds"], fit["full"]]),
                  gains=all(candidate["balanced"] > r["balanced"] for r in control),
                  accuracy=all(candidate["accuracy"] >= r["accuracy"] - .01 for r in control),
                  question=candidate["balanced"] >= results["with-names"]["balanced"])
    return dict(writer=digest(writer.WEIGHTS), previous=dev["previous"], states=states, rows=len(gold),
                labels=list(writer.CHOICES), fits=fits, results=results, checks=checks, qualifies=all(checks.values()))


def test(fit, encoder):
    old = json.loads(PREVIOUS.read_bytes())
    controls = json.loads(focus_exam.SELECTION.read_bytes())
    scores, choices, gold, groups, _, manifest = fusion.inputs("test")
    if old["sha256"] != dict(manifest, selection=fit["previous"]) or old["labels"] != fit["labels"]:
        raise ValueError("Previous test readers or inputs changed")
    for name, x, _ in fusion.conditions(scores):
        choices[name] = fusion.apply(x, controls["fits"][name]["full"])
    if {k: fusion.measure(gold, v) for k, v in choices.items()} != old["readers"]:
        raise ValueError("Previous test scores changed")
    corrected, raw, answers, states = readings("test", encoder)
    choices.update(answers)
    if fit["qualifies"]:
        for name, x, _ in rules(scores["socialite"], corrected, raw):
            choices[name] = fusion.apply(x, fit["fits"][name]["full"])
    agreement = {}
    same = answers["writer"] == answers["names"]
    for group, keep in (("same", same), ("different", ~same)):
        misses = {k: int(np.sum((a != gold) & keep)) for k, a in answers.items()}
        agreement[group] = dict(rows=int(keep.sum()), errors=misses)
    references = [*answers, *(["with-writer"] if fit["qualifies"] else [])]
    return dict(selection=digest(FIT), previous=digest(PREVIOUS), states=states, rows=len(gold),
                groups=len(set(groups)), labels=fit["labels"], agreement=agreement,
                results={k: fusion.measure(gold, v) for k, v in choices.items()},
                gaps={k: choice_replay.paired(gold, groups, choices, reference=k) for k in references})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "test", "replay"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--selection", help="Digest recorded before testing")
    args = parser.parse_args()
    if args.action == "fit":
        report = selection()
        write(FIT, report)
        print(report["checks"], digest(FIT))
    else:
        fit = json.loads(verify(FIT, args.selection).read_bytes())
        if fit != selection():
            raise ValueError("Could not reproduce development fit")
        report = test(fit, Encoder(args.directory, "9B") if args.action == "test" else None)
        write(focus.OUTPUT / "test.json", report)
        print(report["agreement"])
    for name, row in report["results"].items():
        print(name, row["correct"], row["balanced"], row["confusion"][0][0])
