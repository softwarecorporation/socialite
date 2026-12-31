"""Compare two readings across comments and two forms of fictional writing."""

import argparse
import json
from pathlib import Path

import numpy as np

from socialite import writer
from socialite.assets import CACHE, digest
from socialite.context import Encoder
from training import caution, choice_fusion as fusion, eight, focus, focus_exam, writer_transfer
from training.replay import write


def probabilities(values):
    z = np.exp(values - values.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def temperature(values, answers, gold):
    target = float(np.mean(answers == gold))
    low, high = -16., 16.
    for _ in range(64):
        mid = (low + high) / 2
        scale = float(np.exp(mid))
        confidence = float(probabilities(values / scale).max(1).mean())
        if confidence > target:
            low = mid
        else:
            high = mid
    if not abs(confidence - target) < 1e-10:
        raise ValueError("The development accuracy is outside the attainable range")
    return dict(temperature=scale, accuracy=target, mean_confidence=confidence)


def evaluate(scores, choices, gold, fit):
    predictions = {name: choices[name] for name in fit}
    scaled = {name: scores[name] / record["temperature"] for name, record in fit.items()}
    for key in ("names", "writer"):
        for label, views in (("raw", scores), ("calibrated", scaled)):
            total = probabilities(views["socialite"]) + probabilities(views[key])
            predictions[f"{label}-{key}"] = total.argmax(1)
        predictions[f"logits-{key}"] = (scaled["socialite"] + scaled[key]).argmax(1)
    results = {}
    for name, pred in predictions.items():
        results[name] = dict(**fusion.measure(gold, pred), false_feelings=int(((gold == 0) & (pred != 0)).sum()),
                             missed_feelings=int(((gold != 0) & (pred == 0)).sum()))
    return dict(rows=len(gold), counts=np.bincount(gold).tolist(), readers=results)


def earlier(encoder):
    path = focus_exam.SELECTION.with_name("eight.json")
    old = json.loads(path.read_bytes())
    scores, choices, gold, groups, forms, sources = fusion.inputs("eight")
    sources.update(writing=digest(eight.FICTION), selection=digest(focus_exam.SELECTION))
    for answer in sorted((focus_exam.BENCH.parent / "answers").glob("*.txt")):
        sources[answer.stem] = digest(answer)
        choices[answer.stem] = eight.answers(answer.read_text(), len(gold))
    selection = json.loads(focus_exam.SELECTION.read_bytes())
    for name, values, _ in fusion.conditions(scores):
        choices[name] = fusion.apply(values, selection["fits"][name]["full"])
    if sources != old["sha256"] or choices.keys() != old["readers"].keys():
        raise ValueError("Changed earlier comparison")
    scores["writer"], scores["names"], packaged, states = writer_transfer.readings("eight", encoder)
    choices.update(packaged)
    summary = eight.summarize(gold, groups, choices, forms, reference="writer")
    if any(summary["readers"][k] != v for k, v in old["readers"].items()):
        raise ValueError("Changed earlier decisions")
    return dict(previous=digest(path), states=states, **summary), (scores, choices, gold)


def compare(encoder=None):
    dev, decisions, labels, groups = caution.comments("dev")
    fit = {name: temperature(dev[name], decisions[name], labels) for name in ("socialite", "names", "writer")}
    raw, predicted, gold, keys = caution.comments("test")
    if set(groups) & set(keys):
        raise ValueError("Test comment used for calibration")
    transfer, messages = earlier(encoder)
    panels = dict(comments=evaluate(raw, predicted, gold, fit), eight=evaluate(*messages, fit),
                  roles=evaluate(*caution.fiction(), fit))
    summaries = {}
    for name in panels["comments"]["readers"]:
        rates = [part["readers"][name]["accuracy"] for part in panels.values()]
        summaries[name] = dict(mean=sum(rates) / len(rates), minimum=min(rates))
    candidate = "calibrated-names"
    checks = {metric: all(summaries[candidate][metric] > summaries[k][metric]
                          for k in ("socialite", "names", "raw-names")) for metric in ("mean", "minimum")}
    for name, panel in panels.items():
        control, loss = ("socialite", .02) if name == "comments" else ("names", .05)
        checks[name] = panel["readers"][candidate]["accuracy"] >= panel["readers"][control]["accuracy"] - loss
    return dict(writer=digest(writer.WEIGHTS), labels=list(writer.CHOICES), fit=fit, transfer=transfer,
                panels=panels, summaries=summaries, checks=checks, qualifies=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    report = compare(None if args.replay else Encoder(args.directory, "9B"))
    write(focus.OUTPUT / "averaging.json", report)
    for key, row in report["summaries"].items():
        print(key, *(panel["readers"][key]["correct"] for panel in report["panels"].values()), row)
    print(report["checks"])
