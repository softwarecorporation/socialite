"""Learn how to separate shared feelings from someone else's reaction on one frozen decoder."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from socialite import affect, query
from socialite.assets import CACHE, digest, verify
from socialite.context import ContextReader, FILES, REVISIONS
from training import choice_fusion, holder, sharing, stakes, voices
from training.replay import write

PLAN = Path(__file__).with_suffix(".md")
DATA = Path("data/affect/roles.tsv")
BENCH = Path("benchmarks/affect/roles")
ROOT = CACHE / "affect/roles"
ORDER = [2 * i + side for i in stakes.shuffle("roles", range(80)) for side in (0, 1)]
VIEWS = {"binary_fit": [0], "pooled_fit": [1], "margins": [0, 1],
         "separate": [1, 2, 3, 4], "candidate": [0, 1, 2, 3, 4]}


def features(record, size):
    values, pooled = sharing.scores(record, size)
    writer, both, other, neither = np.moveaxis(pooled, -1, 0)
    evidence = np.stack([values["binary"], values["roles"], writer - neither, both - other,
                         np.logaddexp(both, other) - np.logaddexp(writer, neither)], axis=-1)
    groups = np.broadcast_to(np.eye(5), evidence.shape)
    for key, columns in VIEWS.items():
        positive = np.concatenate((evidence[..., columns], groups), axis=-1).reshape(size * 5, -1)
        yield key, np.stack((np.zeros_like(positive), positive), axis=1)


def fit():
    calibration, labels = sharing.calibration(sharing.CALIBRATION)
    earlier, gold = voices.writing(sharing.DATA)
    saved = json.loads(holder.CALIBRATION.read_bytes())
    if (saved["source"] != sharing.source(calibration, earlier)
            or saved["cutoffs"] != sharing.fit(saved["calibration"], labels)):
        raise ValueError("The earlier training scores or questions changed")
    answers = {key: saved["calibration"][key] + saved["test"][key] for key in ("logits", "roles")}
    target = np.concatenate([labels, gold]).astype(int).ravel()
    fits = {}
    for key, design in features(answers, len(calibration) + len(earlier)):
        rule = choice_fusion.optimize(design, target, balanced=False, classes=2)
        fits[key] = {name: np.round(value, 10).tolist() for name, value in rule.items()}
    return dict(training=digest(holder.CALIBRATION), cutoffs=saved["cutoffs"], rules=fits)


def packet(texts, number):
    return voices.make_packet([texts[i] for i in ORDER], number)


def source(texts):
    old = sharing.calibration(sharing.CALIBRATION)[0] + voices.writing(sharing.DATA)[0]
    if len({" ".join(t.casefold().split()) for t in old + texts}) != 380:
        raise ValueError("Repeated message across training and test")
    return dict(plan=digest(PLAN), schedule=digest(PLAN.with_name("roles_writers.md")), writing=digest(DATA),
                decoder=REVISIONS["9B"], head=digest(affect.WEIGHTS), cutoffs=digest(voices.FIT),
                prompts=sha256(json.dumps(sharing.inputs(texts)).encode()).hexdigest(),
                packets=[sha256(packet(texts, n).encode()).hexdigest() for n in (1, 2)])


def read(texts, directory):
    fitted = fit()
    write(ROOT / "fit.json", fitted)
    test = sharing.read("test", texts, ContextReader(directory), study="roles")
    write(ROOT / "local.json", dict(source=source(texts), fit=holder.fit_digest(fitted), test=test))


def compare(texts, gold, folder):
    path = folder / "local.json"
    record = json.loads(path.read_bytes())
    fitted = fit()
    if record["source"] != source(texts) or record["fit"] != holder.fit_digest(fitted):
        raise ValueError("Different model, training scores, rules or test inputs")
    test = record["test"]
    original = voices.local_choices(test)
    local = {k: original[k] for k in ("maximum", "noisy_or")}
    values, _ = sharing.scores(test, len(texts))
    for key in ("binary", "roles"):
        local[key] = values[key] > 0
        local[key + "_cutoffs"] = values[key] > fitted["cutoffs"][key]
    if not np.array_equal(local["binary"], original["question"]):
        raise ValueError("Different writer baseline")
    for key, design in features(test, len(texts)):
        local[key] = choice_fusion.apply(design, fitted["rules"][key]).reshape(gold.shape).astype(bool)
    rows = PLAN.with_name("roles_writers.md").read_text(encoding="utf-8").splitlines()
    schedule = "".join("".join(line.split("|")[-3:-1]).replace(" ", "") for line in rows if line.startswith("| ")
                       and line[2:6] in {f"{k} | " for k in "ABCDEFGH"})
    if len(schedule) != 80 or [schedule.count(k) for k in "SMT"] != [40, 20, 20]:
        raise ValueError("Incomplete change schedule")
    results, readings, gaps, files, missing = sharing.evaluate(
        gold, local, folder, readers=holder.OUTSIDE, order=ORDER, changes=np.array(list(schedule)))
    for key, answers in readings.items():
        results[key]["first_extra"] = sum(1 for row, expected in zip(answers[::2], gold[::2], strict=True)
                                          if row is None or any(bit == "1" and not hit for bit, hit in zip(row, expected)))
    candidate, binary = results["candidate"], results["binary"]
    leads = {key: gap["simultaneous"][0] > 0 and min(gap["omit_one"]) > 0
                  and candidate["pairs"] > results[key]["pairs"] for key, gap in gaps.items()}
    checks = dict(maximum=leads["maximum"], binary=leads["binary"], exact=candidate["exact"] > binary["exact"],
                  micro=candidate["micro"] >= binary["micro"], extra=candidate["extra"] <= binary["extra"],
                  missed=candidate["missed"] <= binary["missed"],
                  shared=candidate["changes"]["S"]["caught"] >= binary["changes"]["S"]["caught"])
    return dict(source=record["source"], local=digest(path), outside=files, missing=missing, schedule=schedule,
                results=results, gaps=gaps, checks=checks, qualified=all(checks.values()),
                contrasts_helped=leads["margins"], both_helped=leads["binary_fit"] and leads["separate"],
                ahead=[k for k in files if leads[k]]), readings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "questions", "check", "read", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--answers", type=Path, default=BENCH / "answers")
    parser.add_argument("--packet", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.action == "fit":
        write(ROOT / "fit.json", fit())
        raise SystemExit
    texts, gold = voices.writing(DATA)
    if args.action == "questions":
        print(packet(texts, args.packet), end="")
    elif args.action == "check":
        tok = Tokenizer.from_file(str(verify(args.directory / "tokenizer.json", FILES["9B"]["tokenizer.json"])))
        tok.no_padding()
        tok.no_truncation()
        for key, (letters, prompts) in sharing.inputs(texts).items():
            lengths = [len(query.tokens(tok, prompt, letters)[0]) for prompt in prompts]
            print(key, len(lengths), "questions. Longest:", max(lengths))
    elif args.action == "read":
        read(texts, args.directory)
    else:
        report, readings = compare(texts, gold, args.answers)
        write(ROOT / "comparison.json", report)
        write(ROOT / "readings.json", readings)
        for name, result in report["results"].items():
            print(name, round(100 * result["macro"], 2), result["exact"], result["pairs"], result["extra"], result["missed"])
        print(report["checks"], report["qualified"])
