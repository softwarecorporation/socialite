"""Check a fixed preference classifier on corrections, speaker changes and open questions."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from socialite import query
from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder, FILES, REVISIONS
from training import conditions, emobench_score, focus, scene, stakes
from training.replay import write

ROOT = conditions.ROOT / "preferences"
WEIGHTS = ROOT / "weights.npz"
FIT = ROOT / "fit.json"
TEST = Path("data/affect/preferences.tsv")
BENCH = Path("benchmarks/affect/preferences")
PLAN = Path(__file__).with_suffix(".md")
TYPES = ("correction", "speaker", "rule", "circumstances", "choice", "quote")
FIELDS = ("id", "name", "goal", "option", "prefer", "avoid", "open")
READERS = ("question", "words", "scores", "state", "combined")


def design(rows, x, vocabulary):
    terms = conditions.word_features(rows)
    words = np.array([[k in row for k in vocabulary] for row in terms], dtype=np.float64)
    return dict(words=words, scores=x[:, -3:], state=x[:, :-3], combined=x)


def source():
    return dict(decoder=REVISIONS["9B"], layer=query.LAYER, training=digest(conditions.DATA), plan=digest(PLAN),
                prompt=conditions.questions("…", "person", "goal", "option")[0], letters=list(conditions.LETTERS))


def train():
    import torch

    torch.set_num_threads(1)
    rows, labels = conditions.situations(conditions.DATA)
    prompts = [q for row in rows for q in conditions.questions(*row)]
    x = conditions.features(prompts)[:, 0]
    terms = conditions.word_features(rows)
    counts = Counter()
    for i in range(0, len(rows), 9):
        counts.update(set.union(*terms[i:i + 9]))
    vocab = sorted(k for k, n in counts.items() if n >= 2)
    params, fits = {}, {}
    for key, values in design(rows, x, vocab).items():
        widths = (4096, 3) if key == "combined" else (values.shape[1],)
        w, b, fits[key] = scene.fit(values, labels[:, 0], widths, 1., classes=3)
        params[key], params[key + "_bias"] = w, b
    ROOT.mkdir(parents=True, exist_ok=True)
    np.savez(WEIGHTS, terms=vocab, **params)
    write(FIT, dict(**source(), fits=fits, weights=digest(WEIGHTS), features=sha256(x.tobytes()).hexdigest()))


def writing(path=TEST):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        if tuple(reader.fieldnames or []) != FIELDS:
            raise ValueError("Expected the three versions of a preference")
        rows = list(reader)
    if [r["id"] for r in rows] != [f"{w}{n:02}" for w in "ABCDEFGH" for n in range(1, 7)]:
        raise ValueError("Expected six situations in each of eight writing groups")
    seen, result = set(), []
    for r in rows:
        if None in r or any(not s or s != s.strip() for s in r.values()):
            raise ValueError(f"Incomplete situation: {r['id']}")
        for version in FIELDS[-3:]:
            text = r[version]
            normalized = " ".join(text.casefold().split())
            if r["name"] not in text or not 25 <= len(text.split()) <= 85 or normalized in seen:
                raise ValueError(f"Repeated, unnamed or wrong length: {r['id']} {version}")
            seen.add(normalized)
            result.append((text, r["name"], r["goal"], r["option"]))
    return result


def packet(number):
    selection = [3 * k + stakes.shuffle(f"preference:{k}", range(3))[number - 1] for k in range(48)]
    return stakes.shuffle(f"preference:packet:{number}", selection)


def questions(prompts, number):
    lines = [conditions.SYSTEM + " Each passage stands alone. Write the three-digit item number, a space and "
             "the answer letter on one line for each item."]
    for n, i in enumerate(packet(number), 1):
        user = prompts[i].split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
        lines.append(f"{n:03} {user}")
    return "\n\n".join(lines) + "\n"


def read(rows, prompts, directory, lock):
    fit = json.loads(verify(FIT, lock).read_bytes())
    if any(fit[k] != v for k, v in source().items()):
        raise ValueError("Different training data, plan, decoder or question")
    verify(WEIGHTS, fit["weights"])
    blocks = focus.state_blocks("conditions/preferences/test", prompts, Encoder(directory, "9B"),
                                render=str, answers=conditions.LETTERS)
    x = np.concatenate(list(blocks), dtype=np.float64)
    x[:, -3:] -= x[:, -3:].mean(1, keepdims=True)
    scores = dict(question=x[:, -3:].tolist())
    with np.load(WEIGHTS, allow_pickle=False) as params:
        for key, values in design(rows, x, params["terms"].tolist()).items():
            scores[key] = (np.einsum("ij,jk->ik", values, params[key]) + params[key + "_bias"]).tolist()
    write(ROOT / "local.json", dict(fit=lock, writing=digest(TEST), prompts=sha256(json.dumps(prompts).encode()).hexdigest(),
                                   features=sha256(x.tobytes()).hexdigest(), scores=scores))


def measure(values):
    decisions = np.asarray(values)
    if (decisions.shape != (144,) or decisions.dtype.kind != "i" or np.any((decisions < -1) | (decisions > 2))):
        raise ValueError("Missing or invalid preference decisions")
    y = np.tile(np.arange(3), 48)
    confusion = np.zeros((3, 4), dtype=int)
    np.add.at(confusion, (y, np.where(decisions == -1, 3, decisions)), 1)
    hit = (decisions == y).reshape(48, 3)
    triples = hit.all(1)
    result = dict(complete=int(triples.sum()), correct=int(hit.sum()), missed=int(confusion[:2, 2:].sum()),
                  unsupported_wishes=int(confusion[1:, 0].sum()), unsupported_aversions=int(confusion[[0, 2], 1].sum()),
                  opposite=int(confusion[0, 1] + confusion[1, 0]), invented=int(confusion[2, :2].sum()),
                  invalid=int(confusion[:, 3].sum()), confusion=confusion.tolist(), decisions=decisions.tolist(),
                  by_writer=triples.reshape(8, 6).sum(1).tolist(),
                  by_task={t: int(triples[k::6].sum()) for k, t in enumerate(TYPES)})
    return result, triples.astype(float)


def compare(prompts, answers):
    local = json.loads((answers / "local.json").read_bytes())
    fit = json.loads(verify(answers / "fit.json", local["fit"]).read_bytes())
    if (any(fit[k] != v for k, v in source().items()) or set(local["scores"]) != set(READERS)
            or local["writing"] != digest(TEST) or local["prompts"] != sha256(json.dumps(prompts).encode()).hexdigest()):
        raise ValueError("Changed inputs or saved scores")
    outcomes, hits, receipts = {}, {}, {}
    for name, scores in local["scores"].items():
        matrix = np.array(scores, dtype=float)
        if matrix.shape != (144, 3) or not np.isfinite(matrix).all():
            raise ValueError("Incomplete local choices")
        outcomes[name], hits[name] = measure(matrix.argmax(1))
    for folder in sorted(p for p in answers.iterdir() if p.is_dir()):
        name = "outside/" + folder.name
        values = np.full(144, -1)
        receipts[name] = []
        for number in (1, 2, 3):
            path = folder / f"{number}.txt"
            values[packet(number)] = stakes.parse(path.read_text(encoding="utf-8"), 48, "abc")
            receipts[name].append(digest(path))
        outcomes[name], hits[name] = measure(values)
    groups = np.arange(48) // 6
    main = hits["combined"]
    gaps = {}
    for partition in (READERS[:-1], receipts):
        if partition:
            gaps.update(emobench_score.gaps(groups, main, {k: hits[k] for k in partition}))
    for name, gap in gaps.items():
        delta = main - hits[name]
        gap["omit_one"] = [float(delta[groups != i].mean()) for i in range(8)]
    raw, candidate = outcomes["question"], outcomes["combined"]
    errors = ("unsupported_wishes", "unsupported_aversions", "opposite", "invented")
    improved = (gaps["question"]["simultaneous"][0] > 0 and min(gaps["question"]["omit_one"]) > 0
                and candidate["correct"] > raw["correct"] and candidate["complete"] > outcomes["words"]["complete"]
                and all(candidate[k] <= raw[k] for k in errors))
    return dict(fit=local["fit"], local=digest(answers / "local.json"), writing=digest(TEST),
                packets=[sha256(questions(prompts, i).encode()).hexdigest() for i in (1, 2, 3)],
                outside=receipts, results=outcomes, gaps=gaps, improved=improved,
                both_helped=all(gaps[k]["simultaneous"][0] > 0 for k in ("state", "scores")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "check", "questions", "read", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--answers", type=Path, default=BENCH / "answers")
    parser.add_argument("--packet", type=int, choices=(1, 2, 3))
    parser.add_argument("--fit", help="Digest of the fit frozen before test writing")
    args = parser.parse_args()
    if args.action == "fit":
        with redirect_stdout(sys.stderr):
            train()
        print(digest(FIT))
    else:
        rows = writing()
        prompts = [conditions.questions(*r)[0] for r in rows]
        if args.action == "questions":
            if not args.packet:
                parser.error("Choose packet 1, 2 or 3")
            print(questions(prompts, args.packet), end="")
        elif args.action == "compare":
            report = compare(prompts, args.answers)
            write(ROOT / "comparison.json", report)
            for k, row in report["results"].items():
                print(k, row["complete"], "complete", row["correct"], "correct", row["invented"], "invented")
            print("Improved:", report["improved"], "Both helped:", report["both_helped"])
        elif args.action == "check":
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(str(verify(args.directory / "tokenizer.json", FILES["9B"]["tokenizer.json"])))
            tokenizer.no_padding()
            tokenizer.no_truncation()
            lengths = [len(query.tokens(tokenizer, q, conditions.LETTERS)[0]) for q in prompts]
            print(len(lengths), "questions. Maximum tokens:", max(lengths))
        else:
            if not args.fit:
                parser.error("Supply a frozen fit digest")
            read(rows, prompts, args.directory, args.fit)
