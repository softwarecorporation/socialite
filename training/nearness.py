"""Choose between two readings by distance from human training comments."""

from hashlib import sha256
import json

import numpy as np

from socialite.assets import digest
from training import averaging, caution, choice_fusion as fusion, focus, focus_exam
from training.goemotions import fingerprint
from training.replay import write


def normalized(split, texts):
    features = focus.states(split, texts)
    if split == "train":
        fit = json.loads((focus.OUTPUT / "fit.json").read_bytes())
        if len(features) != 1024 or sha256(features.astype("<f4").tobytes()).hexdigest() != fit["states"]:
            raise ValueError("The writer training examples changed")
    hidden = features[:, :-fusion.N]
    length = np.linalg.norm(hidden, axis=1, keepdims=True)
    if np.any(length == 0):
        raise ValueError("Cannot normalize an empty state")
    return hidden / length


def indicators(split, texts, anchors):
    similarity = np.dot(normalized(split, texts), anchors.T)
    fifth = np.partition(similarity, -5, axis=1)[:, -5]
    return dict(distance=1 - fifth, length=np.array([len(text.split()) for text in texts]))


def panel(name, choices, gold, values, cutoffs, control):
    original, question = choices["socialite"], choices["names"]
    if (len(gold) != control["rows"] or any(fusion.measure(gold, choices[k])["confusion"] !=
            control["readers"][k]["confusion"] for k in ("socialite", "names"))):
        raise ValueError(f"Changed baseline decisions: {name}")
    result = {}
    for key, metric in values.items():
        switch = metric > cutoffs[key]
        answer = np.where(switch, question, original)
        changed = original != answer
        result[key] = dict(**fusion.measure(gold, answer), switches=int(switch.sum()),
                           corrections=int((changed & (answer == gold)).sum()),
                           losses=int((changed & (original == gold)).sum()),
                           both_wrong=int((changed & (original != gold) & (answer != gold)).sum()),
                           false_feelings=int(((gold == 0) & (answer != 0)).sum()),
                           missed_feelings=int(((gold != 0) & (answer == 0)).sum()))
    return dict(rows=len(gold), counts=np.bincount(gold).tolist(), readers=result,
                ceiling=int(((original == gold) | (question == gold)).sum()))


def compare():
    training, _ = focus.training()
    anchors = normalized("train", training)
    dev, _ = focus.validation()
    features = indicators("dev", dev, anchors)
    cuts = {k: float(np.quantile(v, .95, method="inverted_cdf")) for k, v in features.items()}
    fit_keys = {fingerprint(t) for t in training + dev}
    previous = focus.OUTPUT / "averaging.json"
    baseline = json.loads(previous.read_bytes())
    panels = {}
    for name, split in (("comments", "test"), ("eight", "eight"), ("roles", "fiction")):
        if name == "roles":
            texts = [r["text"] for batch in focus_exam.writing() for r in batch]
            _, choices, gold = caution.fiction()
        else:
            inputs, keep, *_ = fusion.panel(split)
            texts = [s for s, ok in zip(inputs, keep, strict=True) if ok]
            if name == "comments":
                _, choices, gold, _ = caution.comments(split)
            else:
                _, (_, choices, gold) = averaging.earlier(None)
        if any(fingerprint(t) in fit_keys for t in texts):
            raise ValueError("A test input was used for the reference set or the cutoff")
        values = indicators(split, texts, anchors)
        panels[name] = panel(name, choices, gold, values, cuts, baseline["panels"][name])
    summaries = {k: baseline["summaries"][k] for k in ("socialite", "names", "raw-names", "calibrated-names")}
    for key in features:
        rates = [p["readers"][key]["accuracy"] for p in panels.values()]
        summaries[key] = dict(mean=sum(rates) / len(rates), minimum=min(rates))
    checks = {metric: all(summaries["distance"][metric] > s[metric] for k, s in summaries.items() if k != "distance")
              for metric in ("mean", "minimum")}
    for name, p in panels.items():
        control, loss = ("socialite", .02) if name == "comments" else ("names", .05)
        checks[name] = p["readers"]["distance"]["accuracy"] >= baseline["panels"][name]["readers"][control]["accuracy"] - loss
    return dict(previous=digest(previous), labels=baseline["labels"], anchors=len(anchors), development=len(dev),
                cutoffs=cuts, switches={k: int((v > cuts[k]).sum()) for k, v in features.items()}, panels=panels,
                summaries=summaries, checks=checks, qualifies=all(checks.values()))


if __name__ == "__main__":
    report = compare()
    write(focus.OUTPUT / "nearness.json", report)
    print(report["cutoffs"], report["switches"])
    for name, row in report["panels"].items():
        print(name, {k: (r["switches"], r["correct"], r["false_feelings"]) for k, r in row["readers"].items()})
    print(report["summaries"], report["checks"])
