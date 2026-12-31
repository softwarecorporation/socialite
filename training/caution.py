"""Count uncertain answers without interpreting a withheld choice as neutral."""

from collections import Counter
import json
from pathlib import Path

import numpy as np

from socialite import writer
from socialite.assets import digest
from socialite.context import REVISIONS
from training import choice_fusion as fusion, eight, focus, focus_exam, specialists, writer_transfer
from training.replay import write


def margins(scores):
    # A winning label's rival is the runner-up, not the winner itself.
    first, second = np.sort(scores, axis=1)[:, -2:][:, ::-1].T
    return np.where(scores == first[:, None], second[:, None], first[:, None]) - scores


def cutoff(values):
    rank = (9 * (len(values) + 1) + 9) // 10
    return float(np.sort(values)[rank - 1]) if rank <= len(values) else None


def calibrate(scores, gold, groups):
    counts = Counter(groups)
    unique = np.array([counts[g] == 1 for g in groups])
    result = {}
    for name, values in scores.items():
        observed = margins(values)[np.arange(len(gold)), gold]
        result[name] = dict(pooled=cutoff(observed[unique]),
                            separate=[cutoff(observed[unique & (gold == i)]) for i in range(fusion.N)])
    return dict(rows=int(unique.sum()), removed=int((~unique).sum()),
                counts=np.bincount(gold[unique], minlength=fusion.N).tolist(), thresholds=result)


def answers(gold, choice, weight):
    hit = choice == gold
    total = float(weight.sum())
    right = float(weight[hit].sum())
    return dict(answered=total, withheld=len(gold) - total, correct=right, wrong=total - right,
                answer_rate=total / len(gold), accuracy=right / total if total else None,
                correct_fraction=right / len(gold), false_feelings=float(weight[(gold == 0) & ~hit].sum()),
                missed_feelings=float(weight[(gold != 0) & (choice == 0)].sum()),
                answered_by_label=np.bincount(gold, weights=weight, minlength=fusion.N).tolist(),
                correct_by_label=np.bincount(gold[hit], weights=weight[hit], minlength=fusion.N).tolist())


def selective(gold, choice, differences, limits):
    allowed = differences <= [np.inf if q is None else q for q in limits]
    size = allowed.sum(1)
    unique = size == 1
    keep = unique & allowed[np.arange(len(gold)), choice]
    included = allowed[np.arange(len(gold)), gold]
    rate = np.bincount(gold[included], minlength=fusion.N) / np.bincount(gold, minlength=fusion.N)
    return dict(**answers(gold, choice, keep), empty=int((size == 0).sum()), multiple=int((size > 1).sum()),
                conflicting=int((unique & ~keep).sum()), mean_size=float(size.mean()),
                inclusion=float(included.mean()), mean_inclusion=float(rate.mean()), inclusion_by_label=rate.tolist())


def highest(gaps, count):
    if not count:
        return np.zeros(len(gaps))
    boundary = np.sort(gaps)[-count]
    above, tied = gaps > boundary, gaps == boundary
    return above + tied * ((count - above.sum()) / tied.sum())


def evaluate(gold, scores, choices, thresholds):
    if scores.keys() != thresholds.keys() or np.any(np.bincount(gold, minlength=fusion.N) == 0):
        raise ValueError("Check the reader panel and reference labels")
    results = {}
    gaps = {}
    for name, values in scores.items():
        diff = margins(values)
        gaps[name] = -diff.min(1)
        choice = choices[name]
        cuts = thresholds[name]
        results[name] = dict(always=answers(gold, choice, np.ones(len(gold))),
                             pooled=selective(gold, choice, diff, [cuts["pooled"]]),
                             separate=selective(gold, choice, diff, cuts["separate"]))
    count = int(results["writer"]["separate"]["answered"])
    for name, row in results.items():
        row["matched"] = answers(gold, choices[name], highest(gaps[name], count))
    return dict(rows=len(gold), counts=np.bincount(gold).tolist(), readers=results)


def comments(split):
    scores, choices, gold, groups, _, manifest = fusion.inputs(split)
    scores["writer"], scores["names"], packaged, states = writer_transfer.readings(split)
    choices.update(packaged)
    path = focus.OUTPUT / ("transfer.json" if split == "dev" else "test.json")
    report = json.loads(path.read_bytes())
    previous = focus_exam.SELECTION if split == "dev" else writer_transfer.PREVIOUS
    expected = json.loads(previous.read_bytes())["sha256"]
    if (states != report["states"] or digest(previous) != report["previous"]
            or any(value != expected[k] for k, value in manifest.items())):
        raise ValueError("Changed comment scores")
    for name in (choices if split == "test" else packaged):
        if fusion.measure(gold, choices[name]) != report["results"][name]:
            raise ValueError(f"Changed {split} answers: {name}")
    return scores, choices, gold, groups


def fiction():
    rows = sum(focus_exam.writing(), [])
    texts = [r["text"] for r in rows]
    gold = np.array([writer.CHOICES.index(r["label"]) for r in rows])
    choices, sources, _, scores = focus_exam.predictions(texts, specialists.MODELS)
    old = json.loads((focus_exam.BENCH / "comparison.json").read_bytes())
    if any(value != old["sha256"][k] for k, value in sources.items()):
        raise ValueError("Changed fictional inputs or readers")
    states = focus.states("fiction", texts)
    scores["writer"] = writer.scores(states, writer.load(writer.WEIGHTS, REVISIONS["9B"]))
    scores["names"] = states[:, -fusion.N:]
    choices["writer"] = scores["writer"].argmax(1)
    for name in scores:
        saved = old["readers"]["joint" if name == "writer" else name]
        if "".join(eight.LETTERS[i] for i in choices[name]) != saved["decisions"]:
            raise ValueError(f"Changed fiction answers: {name}")
    return scores, choices, gold


def compare():
    dev, _, labels, groups = comments("dev")
    calibration = calibrate(dev, labels, groups)
    scores, choices, gold, keys = comments("test")
    if set(groups) & set(keys):
        raise ValueError("Test text in calibration")
    test = evaluate(gold, scores, choices, calibration["thresholds"])
    scores, choices, gold = fiction()
    stories = evaluate(gold, scores, choices, calibration["thresholds"])
    human = test["readers"]["writer"]["separate"]
    role = stories["readers"]["writer"]["separate"]
    checks = dict(inclusion=human["inclusion"] >= .85, mean_inclusion=human["mean_inclusion"] >= .8,
                  short=human["mean_size"] <= 3, answers=human["answer_rate"] >= .25,
                  accurate=(human["accuracy"] or 0) >= .85, neutral=human["false_feelings"] <= .02 * test["counts"][0],
                  matched=all(human["correct"] > test["readers"][k]["matched"]["correct"] for k in ("writer", "socialite")),
                  role_answers=role["answer_rate"] >= .75, role_neutral=role["false_feelings"] <= 1,
                  role_matched=role["correct"] >= stories["readers"]["names"]["matched"]["correct"])
    return dict(protocol=digest(Path(__file__).with_suffix(".md")), writer=digest(writer.WEIGHTS),
                labels=list(writer.CHOICES), calibration=calibration, comments=test, fiction=stories,
                checks=checks, qualifies=all(checks.values()))


if __name__ == "__main__":
    report = compare()
    write(focus.OUTPUT / "caution.json", report)
    for split in ("comments", "fiction"):
        print(split, report[split]["readers"]["writer"]["separate"])
    print(report["checks"])
