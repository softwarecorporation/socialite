"""Can the same model's one-pass classifier resolve disagreement between answer orders?"""

import json
from pathlib import Path

import numpy as np

from socialite import writer
from socialite.assets import digest
from training import affect, brighter, comments, focus, perceived, voices
from training.goemotions import fingerprint
from training.replay import write

PLAN = Path(__file__).with_suffix(".md")
EARLIER = voices.BENCH / "perceived.json"


def compare(texts, gold, choices, previous, replay):
    first, reverse = choices["first"], choices["reverse"]
    question = choices["question"]
    split = first != reverse
    decision = np.where(split, choices["socialite/noisy_or"], first)
    changed = decision != question
    changes = dict(messages=int(split.any(1).sum()), disagreements=split.sum(0).tolist(),
                   corrected=(changed & (decision == gold)).sum(0).tolist(),
                   spoiled=(changed & (decision != gold)).sum(0).tolist(),
                   right={name: int(((pred == gold) & split).sum()) for name, pred in
                          dict(first=first, reverse=reverse, question=question, majority=decision).items()})
    results = {name: dict(**affect.decisions(gold, pred), extra=int((~gold & pred).sum()),
                          missed=int((gold & ~pred).sum())) for name, pred in choices.items()}
    groups = len(set(map(fingerprint, texts)))
    if results != previous["results"] or groups != previous["groups"] or (changed & ~split).any():
        raise ValueError("The earlier comparison changed or a unanimous decision was overturned")
    gaps = affect.comparison(texts, gold, dict(socialite=decision, **choices), draws=25000)
    a = dict(**affect.decisions(gold, decision), extra=int((~gold & decision).sum()),
             missed=int((gold & ~decision).sum()))
    b = results["question"]
    leads = {name for name, gap in gaps.items() if gap["simultaneous"][0] > 0}
    readers = {name.split("/")[0] for name in choices if "/" in name}
    ahead = sorted(m for m in readers if all(f"{m}/{rule}" in leads for rule in perceived.RULES))
    if replay:
        checks = dict(macro=a["macro"] >= b["macro"], exact=a["exact"] >= b["exact"])
    else:
        checks = dict(lead={"question", "first", "reverse", "socialite/noisy_or", "socialite/maximum"} <= leads,
                      exact=a["exact"] > b["exact"], micro=a["micro"] >= b["micro"],
                      extra=a["extra"] <= b["extra"], missed=a["missed"] <= b["missed"])
    return dict(groups=groups, majority=a, changes=changes, gaps=gaps, ahead=ahead, checks=checks)


if __name__ == "__main__":
    panel, keep = brighter.inputs()
    labels, gold = brighter.targets(keep)
    previous = json.loads(EARLIER.read_bytes())
    if tuple(labels) != writer.GROUPS or previous["source"]["plan"] != digest(perceived.PLAN):
        raise ValueError("Different groups or question protocol")
    samples = perceived.samples(panel)
    prompts = [q for ids in samples.values() for i in ids for q in perceived.questions(panel[i])]
    blocks = focus.state_blocks(perceived.SPLIT, prompts, render=str, answers=writer.BINARY)
    scores = np.concatenate([b[:, -2:].copy() for b in blocks]).reshape(-1, 10, 2)
    report = dict(source=dict(plan=digest(PLAN), earlier=digest(EARLIER)))
    for (key, ids), values in zip(samples.items(), np.split(scores, [len(samples["main"])]), strict=True):
        texts = [panel[i] for i in ids]
        choices = comments.classifiers(panel, ids, perceived.RULES)
        choices.update(question=comments.picks(values), first=values[:, ::2, 0] > values[:, ::2, 1],
                       reverse=values[:, 1::2, 1] > values[:, 1::2, 0])
        if key == "replay":
            original = [q for t in texts for q in writer.questions(t)]
            blocks = focus.state_blocks(comments.SPLIT, original, render=str, answers=writer.BINARY)
            choices["writer"] = comments.picks(np.concatenate([b[:, -2:].copy() for b in blocks]).reshape(-1, 10, 2))
        report[key] = compare(texts, gold[ids], choices, previous[key], key == "replay")
        print(key, report[key]["checks"], report[key]["ahead"])
    report["qualified"] = all(all(report[key]["checks"].values()) for key in samples)
    write(perceived.OUTPUT / "settle.json", report)
