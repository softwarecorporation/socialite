"""Test the frozen preference evidence question on a second collection of short passages."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from socialite import query
from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder, FILES
from training import basis, conditions, emobench_score, focus, opinion, preferences, stakes
from training.replay import write

TEST = Path("data/affect/current.tsv")
PLAN = Path(__file__).with_suffix(".md")
ROOT = preferences.ROOT / "current"
BENCH = Path("benchmarks/affect/current")
FIT = preferences.BENCH / "answers/fit.json"
OLD = (*preferences.READERS, "hint_letters_first", "hint_words_mean")
CONTROLS = ("first", "binary", "old_direction", "old_presence")


def questions(rows):
    yield "direct", conditions.LETTERS, [conditions.questions(*r)[0] for r in rows]
    yield "hint", opinion.ANSWERS, [q for r in rows for q in list(opinion.questions(r))[2:]]
    yield "evidence", basis.LETTERS, [q for r in rows for q in basis.questions(r)]


def packet(number):
    items = [3 * k + stakes.shuffle(f"current:{k}", range(3))[number - 1] for k in range(48)]
    return stakes.shuffle(f"current:packet:{number}", items)


def make_packet(direct, number):
    lines = [conditions.SYSTEM + " Each passage stands alone. Write the three-digit item number, a space and "
             "the answer letter on one line for each item."]
    for n, i in enumerate(packet(number), 1):
        user = direct[i].split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
        lines.append(f"{n:03} {user}")
    return "\n\n".join(lines) + "\n"


def source(rows):
    fit = json.loads(FIT.read_bytes())
    if any(fit[k] != v for k, v in preferences.source().items()):
        raise ValueError("Changed fit, question or decoder")
    prompts = {key: sha256(json.dumps([letters, texts]).encode()).hexdigest()
               for key, letters, texts in questions(rows)}
    return dict(fit=digest(FIT), plan=digest(PLAN), writing=digest(TEST), prompts=prompts)


def read(rows, directory):
    provenance = source(rows)
    verify(preferences.FIT, provenance["fit"])
    weights = verify(preferences.WEIGHTS, json.loads(FIT.read_bytes())["weights"])
    encoder = Encoder(directory, "9B")
    scores = {}
    for key, letters, prompts in questions(rows):
        blocks = focus.state_blocks(f"conditions/preferences/current/{key}", prompts, encoder,
                                    render=str, answers=letters)
        x = np.concatenate(list(blocks), dtype=np.float64)
        if key == "direct":
            x[:, -3:] -= x[:, -3:].mean(1, keepdims=True)
            scores["question"] = x[:, -3:].tolist()
            with np.load(weights, allow_pickle=False) as params:
                for name, values in preferences.design(rows, x, params["terms"].tolist()).items():
                    scores[name] = (np.einsum("ij,jk->ik", values, params[name]) + params[name + "_bias"]).tolist()
        else:
            scores[key] = x[:, -len(letters):].reshape(len(rows), -1, len(letters)).tolist()
    write(ROOT / "local.json", dict(source=provenance, scores=scores))


def compare(rows, answers):
    local = json.loads((answers / "local.json").read_bytes())
    scores = local["scores"]
    if local["source"] != source(rows) or set(scores) != {*preferences.READERS, "hint", "evidence"}:
        raise ValueError("Different inputs or missing scores")
    decisions = {}
    for key in preferences.READERS:
        x = np.asarray(scores[key], dtype=float)
        if x.shape != (144, 3) or not np.isfinite(x).all():
            raise ValueError("Incomplete direct question scores")
        decisions[key] = x.argmax(1)
    hint = np.asarray(scores["hint"], dtype=float)
    decisions["hint_letters_first"] = opinion.readings(hint[:, :, :3])["first"]
    decisions["hint_words_mean"] = opinion.readings(hint[:, :, 3:])["mean"]
    decisions.update(basis.readings(np.asarray(scores["evidence"], dtype=float), np.asarray(scores["question"])))
    receipts = {}
    for folder in sorted(f for f in answers.iterdir() if f.is_dir()):
        name = "outside/" + folder.name
        choices = np.full(144, -1)
        receipts[name] = []
        for number in (1, 2, 3):
            path = folder / f"{number}.txt"
            choices[packet(number)] = stakes.parse(path.read_text(encoding="utf-8"), 48, "abc")
            receipts[name].append(digest(path))
        decisions[name] = choices
    results, hits = {}, {}
    for key, labels in decisions.items():
        results[key], hits[key] = preferences.measure(labels)
    groups, gaps = np.arange(48) // 6, {}
    for family in (OLD, CONTROLS, receipts):
        if family:
            gaps.update(emobench_score.gaps(groups, hits["source"], {k: hits[k] for k in family}))
    candidate = results["source"]
    for name, gap in gaps.items():
        delta = hits["source"] - hits[name]
        gap["omit_one"] = [float(delta[groups != i].mean()) for i in range(8)]
        gap["improved"] = (gap["simultaneous"][0] > 0 and min(gap["omit_one"]) > 0
                           and candidate["correct"] > results[name]["correct"]
                           and all(candidate[k] <= results[name][k]
                                   for k in ("invented", "unsupported_wishes", "unsupported_aversions")))
    qualified = (gaps["question"]["improved"] and candidate["complete"] > results["words"]["complete"]
                 and min(candidate["confusion"][i][i] for i in (0, 1)) >= 40
                 and candidate["opposite"] <= 4 and candidate["invented"] <= 16)
    direct = next(questions(rows))[2]
    return dict(local=digest(answers / "local.json"), source=local["source"], outside=receipts,
                packets=[sha256(make_packet(direct, i).encode()).hexdigest() for i in (1, 2, 3)],
                results=results, gaps=gaps, qualified=qualified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "questions", "read", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--answers", type=Path, default=BENCH / "answers")
    parser.add_argument("--packet", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    writing = preferences.writing(TEST)
    if args.action == "questions":
        if not args.packet:
            parser.error("Choose packet 1, 2 or 3")
        print(make_packet(next(questions(writing))[2], args.packet), end="")
    elif args.action == "check":
        tokenizer = Tokenizer.from_file(str(verify(args.directory / "tokenizer.json", FILES["9B"]["tokenizer.json"])))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        for key, letters, prompts in questions(writing):
            lengths = [len(query.tokens(tokenizer, prompt, letters)[0]) for prompt in prompts]
            print(key, len(lengths), "questions. Maximum tokens:", max(lengths))
    elif args.action == "read":
        read(writing, args.directory)
    else:
        report = compare(writing, args.answers)
        write(ROOT / "comparison.json", report)
        for k, r in report["results"].items():
            print(k, r["complete"], r["correct"], r["invented"], r["opposite"], r["invalid"])
        print("Qualified:", report["qualified"])
