"""Compare two native decoding budgets on the same local preference question."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from socialite import query
from socialite.assets import CACHE, digest
from socialite.context import Encoder, REVISIONS
from training import conditions, emobench_score, opinion, preferences
from training.replay import write

PLAN = Path(__file__).with_suffix(".md")
ROOT = preferences.ROOT / "consider"
LIMIT = 2048
TAIL = "\n\nAnswer:"
IMMEDIATE = "\n</think>" + TAIL
PILOT = [18 * w + 3 * (w % 6) + k for w in range(8) for k in range(3)]


def source():
    return dict(revision=REVISIONS["9B"], plan=digest(PLAN), writing=digest(preferences.TEST),
                original=digest(opinion.ORIGINAL), limit=LIMIT)


def inputs():
    prompts = [conditions.questions(*row)[0] for row in preferences.writing()]
    saved = json.loads(opinion.ORIGINAL.read_bytes())
    if (saved["writing"] != digest(preferences.TEST) or len(prompts) != 144
            or saved["prompts"] != sha256(json.dumps(prompts).encode()).hexdigest()
            or not all(p.endswith("<|im_start|>assistant\n<think>\n" + IMMEDIATE) for p in prompts)):
        raise ValueError("Different writing, question or model template")
    return prompts, {k: np.asarray(saved["scores"][k], dtype=float) for k in opinion.BASES}


def decode(encoder, prompt, letters=conditions.LETTERS):
    """Start a fresh cache. Only the final letter scores can leave this call."""
    import mlx.core as mx

    tokenizer = encoder.tokenizer
    ids, columns = query.tokens(tokenizer, prompt, letters)
    prefix_text, _, tail = prompt.rpartition("\n</think>")
    if not prefix_text.endswith("<|im_start|>assistant\n<think>\n") or tail not in (TAIL, "\n\n"):
        raise ValueError("Expected the immediate Qwen chat template")
    opening, closing, *stops = [tokenizer.token_to_id(t) for t in
                                ("<think>", "</think>", "<|im_end|>", "<|endoftext|>", "<|im_start|>")]
    prefix = tokenizer.encode(prefix_text, add_special_tokens=False).ids
    suffix = [closing, *tokenizer.encode(tail, add_special_tokens=False).ids]
    if (None in (opening, closing, *stops) or ids[-len(suffix):] != suffix or not 0 < len(prefix) <= 512):
        raise ValueError("Invalid mode switch or letter boundary")
    cache = encoder.language.make_cache()
    current = mx.array([prefix])
    for n in range(1, LIMIT + 1):
        h = encoder.text(current, cache=cache)[:, -1:, :]
        z = encoder.language.lm_head(h)[0, 0]
        token = mx.where(mx.all(mx.isfinite(z)), mx.argmax(z).astype(mx.int32), -1).item()
        if token == closing:
            final = encoder.text(mx.array([suffix]), cache=cache)[:, -1:, :]
            scores = encoder.language.lm_head(final)[0, 0, columns].astype(mx.float32).tolist()
            if np.isfinite(scores).all():
                return dict(extra=n, status="ok", scores=scores)
            return dict(extra=n, status="nonfinite", scores=None)
        if token in (-1, opening, *stops):
            return dict(extra=n, status="nonfinite" if token == -1 else "boundary", scores=None)
        current = mx.array([[token]])
    return dict(extra=LIMIT, status="budget", scores=None)


def choice(record, i, prompt, letters=conditions.LETTERS):
    if (set(record) != {"index", "prompt", "extra", "status", "scores"} or record["index"] != i
            or record["prompt"] != sha256(prompt.encode()).hexdigest() or type(record["extra"]) is not int
            or not 1 <= record["extra"] <= LIMIT):
        raise ValueError("Wrong question, budget or record shape")
    scores = record["scores"]
    if record["status"] == "ok" and np.shape(scores) == (len(letters),) and np.isfinite(scores).all():
        return int(np.argmax(scores))
    if scores is None and (record["status"] in ("nonfinite", "boundary")
                           or (record["status"] == "budget" and record["extra"] == LIMIT)):
        return -1
    raise ValueError("Inconsistent answer and completion status")


def recorded(encoder, path, signature, i, prompt, letters, expected, *, centered=False):
    if not path.exists():
        _, scores = query.features(encoder, prompt, letters)
        if centered:
            scores = scores.astype(np.float64)
            scores -= scores.mean()
        np.testing.assert_array_equal(scores, expected)
        row = dict(index=i, prompt=sha256(prompt.encode()).hexdigest(), **decode(encoder, prompt, letters))
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            staged.write_text(json.dumps(dict(source=signature, reading=row), allow_nan=False), encoding="utf-8")
            staged.replace(path)
    saved = json.loads(path.read_bytes())
    if saved["source"] != signature:
        raise ValueError("Earlier answer came from a different run")
    row = saved["reading"]
    return row, choice(row, i, prompt, letters)


def read(directory, pilot):
    prompts, original = inputs()
    signature = source()
    if not pilot:
        report = compare(ROOT / "pilot.json", True)
        if not report["qualified"]:
            raise ValueError("The pilot didn't qualify")
    encoder = Encoder(directory, "9B")
    folder = ROOT / "readings"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for i in PILOT if pilot else range(len(prompts)):
        row, _ = recorded(encoder, folder / f"{i:03}.json", signature, i, prompts[i],
                          conditions.LETTERS, original["question"][i], centered=True)
        rows.append(row)
        print(i, row["status"], row["extra"], flush=True)
    if pilot:
        if decode(encoder, prompts[0]) != {k: rows[0][k] for k in ("extra", "status", "scores")}:
            raise ValueError("First answer changed after unrelated input")
        write(ROOT / "pilot.json", dict(source=signature, rows=rows))
    else:
        if [rows[i] for i in PILOT] != json.loads((ROOT / "pilot.json").read_bytes())["rows"]:
            raise ValueError("Pilot answers changed")
        write(ROOT / "full.json", dict(source=signature, rows=rows))


def compare(path, pilot):
    prompts, original = inputs()
    data = json.loads(path.read_bytes())
    if data["source"] != source():
        raise ValueError("Different training record, plan or inputs")
    indices = PILOT if pilot else list(range(len(prompts)))
    decisions = {name: scores[indices].argmax(1) for name, scores in original.items()}
    decisions["longer"] = np.array([choice(r, i, prompts[i]) for r, i in zip(data["rows"], indices, strict=True)])
    results, hits, gaps = {}, {}, {}
    if pilot:
        for name, values in decisions.items():
            table = np.zeros((3, 4), dtype=int)
            np.add.at(table, (np.arange(len(values)) % 3, np.where(values == -1, 3, values)), 1)
            solved = (values.reshape(-1, 3) == np.arange(3)).all(1)
            results[name] = dict(complete=int(solved.sum()), correct=int(table.trace()), invented=int(table[2, :2].sum()),
                                 opposite=int(table[0, 1] + table[1, 0]), invalid=int(table[:, 3].sum()),
                                 unsupported_wishes=int(table[1:, 0].sum()), unsupported_aversions=int(table[[0, 2], 1].sum()),
                                 missed=int(table[:2, 2:].sum()), confusion=table.tolist(), decisions=values.tolist())
        c = results["longer"]
        checks = dict(feasible=c["invalid"] <= 1 and c["correct"] >= 20 and c["complete"] >= 5
                      and c["invented"] <= 2 and c["opposite"] <= 1)
    else:
        pilot_path = path.with_name("pilot.json")
        if (not compare(pilot_path, True)["qualified"]
                or [data["rows"][i] for i in PILOT] != json.loads(pilot_path.read_bytes())["rows"]):
            raise ValueError("Pilot failed or changed")
        for name, values in decisions.items():
            results[name], hits[name] = preferences.measure(values)
        c = results["longer"]
        writers = np.arange(48) // 6
        main = hits.pop("longer")
        gaps = emobench_score.gaps(writers, main, hits)
        checks = dict(coverage=c["complete"] >= 40 and c["correct"] >= 134 and c["invalid"] <= 3
                      and c["invented"] <= 5 and c["opposite"] <= 2 and min(c["confusion"][i][i] for i in (0, 1)) >= 44)
        for name, gap in gaps.items():
            gap["omit_one"] = [float((main - hits[name])[writers != i].mean()) for i in range(8)]
            checks[name] = (gap["simultaneous"][0] > 0 and min(gap["omit_one"]) > 0
                            and all(c[k] <= results[name][k] for k in ("unsupported_wishes", "unsupported_aversions")))
    return dict(answers=digest(path), results=results, gaps=gaps, checks=checks, qualified=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("read", "compare"))
    parser.add_argument("panel", choices=("pilot", "full"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--answers", type=Path, default=preferences.BENCH / "consider")
    args = parser.parse_args()
    if args.action == "read":
        read(args.directory, args.panel == "pilot")
    else:
        report = compare(args.answers / f"{args.panel}.json", args.panel == "pilot")
        write(ROOT / f"{args.panel}-results.json", report)
        for name, result in report["results"].items():
            print(name, *(result[k] for k in ("complete", "correct", "invented", "opposite", "invalid")))
        print(report["checks"], report["qualified"])
