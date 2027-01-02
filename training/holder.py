"""Test whether changing another person's reaction changes the answer about the writer."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from socialite import affect, query, writer
from socialite.assets import CACHE, digest, verify
from socialite.context import ContextReader, FILES, REVISIONS
from training import choice_fusion, focus, sharing, stakes
from training.replay import write

DATA = Path("data/affect")
BENCH = Path("benchmarks/affect")
ROOT = CACHE / "affect"
PRIMARY = {"holder": "fitted", "quoted": "roles_cutoffs", "stance": "candidate"}
FRAMES = ("speaker", "time", "performance", "possibility")
CALIBRATION = sharing.BENCH / "answers/local.json"
OUTSIDE = ("gpt-6.2-astra", "opus-5.5", "glm-5.3")
VIEWS = {"binary_fit": [0], "roles_fit": [1], "fitted": [0, 1]}


def writing(study):
    header, *rows = (DATA / f"{study}.tsv").read_text(encoding="utf-8").splitlines()
    if header != "id\tgroup\topening\tw0\tw1\to0\to1\tfirst" or len(rows) != 40:
        raise ValueError("Expected 40 situations")
    messages = []
    for i, row in enumerate(rows):
        key, group, opening, w0, w1, o0, o1, first = row.split("\t")
        session, j = divmod(i, 5)
        writer_first = ("ABCDEFGH"[session] in "ACFH") == (j % 2 == 0)
        if (key != f"{'ABCDEFGH'[session]}{j + 1:02}" or group != writer.GROUPS[j]
                or first != ("writer" if writer_first else "other")
                or any(not s or s.strip() != s for s in (opening, w0, w1, o0, o1))):
            raise ValueError(f"Wrong situation or cue order on row {i + 1}")
        if study in ("quoted", "stance"):
            quotes = [re.findall("“([^“”]+)”", s) for s in (opening, w0, w1, o0, o1)]
            if len(quotes[1]) != 1 or quotes != [[], quotes[1], quotes[1], [], []]:
                raise ValueError(f"Expected the same quotation twice in {key}")
        for w in (w0, w1):
            for o in (o0, o1):
                messages.append((group, " ".join((opening, w, o) if first == "writer" else (opening, o, w))))
    old, _ = sharing.calibration(sharing.CALIBRATION)
    if len({" ".join(t.casefold().split()) for t in old + [t for _, t in messages]}) != 220:
        raise ValueError("Messages must be distinct from calibration and one another")
    return messages


def packet_indices(study, n):
    ids = [i * 4 + stakes.shuffle(f"{study}:{i}", range(4))[n - 1] for i in range(40)]
    return stakes.shuffle(f"{study}:packet:{n}", ids)


def packet(study, messages, n):
    rows = [writer.SYSTEM + " Judge each message independently, for the named group only. Return one line per "
            "message: its three-digit number, a space and 1 if the writer expresses that feeling now, 0 otherwise. "
            "No explanations."]
    for j, i in enumerate(packet_indices(study, n), 1):
        group, text = messages[i]
        rows.append(f"{j:03} {group}: {json.dumps(text, ensure_ascii=False)}")
    return "\n\n".join(rows) + "\n"


def inputs(messages):
    for key, letters, render in (("logits", writer.BINARY, writer.questions),
                                 ("roles", sharing.LETTERS, sharing.role_questions)):
        prompts = []
        for group, text in messages:
            start = 2 * writer.GROUPS.index(group)
            prompts.extend(list(render(text))[start:start + 2])
        yield key, letters, prompts


def source(study, messages):
    return dict(plan=digest(Path(__file__).with_name(f"{study}.md")), writing=digest(DATA / f"{study}.tsv"),
                calibration=digest(sharing.CALIBRATION),
                previous=digest(CALIBRATION), decoder=REVISIONS["9B"], head=digest(affect.WEIGHTS),
                prompts=sha256(json.dumps(list(inputs(messages))).encode()).hexdigest(),
                packets=[sha256(packet(study, messages, n).encode()).hexdigest() for n in range(1, 5)])


def features(margins):
    yes = np.column_stack([margins[k].ravel() for k in ("binary", "roles")])
    return np.stack([np.zeros_like(yes), yes], axis=1)


def fit():
    _, labels = sharing.calibration(sharing.CALIBRATION)
    record = json.loads(CALIBRATION.read_bytes())
    if (record["source"]["calibration"] != digest(sharing.CALIBRATION)
            or record["source"]["decoder"] != REVISIONS["9B"]
            or record["cutoffs"] != sharing.fit(record["calibration"], labels)):
        raise ValueError("The calibration set, model or cutoffs changed")
    x = features(sharing.scores(record["calibration"], len(labels))[0])
    fits = {}
    for name, cols in VIEWS.items():
        rule = choice_fusion.optimize(x[:, :, cols], labels.ravel().astype(int), balanced=True, classes=2)
        fits[name] = {k: np.round(v, 10).tolist() for k, v in rule.items()}
    return fits, record["cutoffs"]


def fit_digest(fits):
    data = json.dumps(fits, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return sha256(data.encode()).hexdigest()


def read(study, messages, directory):
    fits, _ = fit()
    write(ROOT / study / "fit.json", fits)
    reader = ContextReader(directory)
    answers = dict(source=source(study, messages), fit=fit_digest(fits))
    for key, letters, prompts in inputs(messages):
        width = len(letters)
        blocks = focus.state_blocks(f"{study}-{key}", prompts, reader.encoder, render=str, answers=letters)
        answers[key] = np.concatenate([b[:, -width:] for b in blocks]).reshape(-1, 2, width).tolist()
    scores = [reader.emotions(text)["scores"] for _, text in messages]
    answers["scores"] = [list(s.values()) for s in scores]
    answers["broad"] = [affect.broad_emotions(s) for s in scores]
    write(ROOT / study / "local.json", answers)


def decisions(study, messages, record):
    fits, cutoffs = fit()
    if record["source"] != source(study, messages) or record["fit"] != fit_digest(fits):
        raise ValueError("Different model, questions, writing or fit")
    two, four, scores = (np.array(record[k], dtype=float) for k in ("logits", "roles", "scores"))
    if (two.shape != (160, 2, 2) or four.shape != (160, 2, 4) or scores.shape != (160, 28)
            or not all(np.isfinite(x).all() for x in (two, four, scores)) or scores.min() < 0 or scores.max() > 1):
        raise ValueError("Incomplete model scores")
    broad = [affect.broad_emotions(dict(zip(affect.LABELS, row, strict=True))) for row in scores]
    if record["broad"] != broad:
        raise ValueError("Different maximum decisions")
    local = {"maximum": np.array([g in b for (g, _), b in zip(messages, broad, strict=True)])}
    margins, _ = sharing.margins(two, four)
    groups = [writer.GROUPS.index(g) for g, _ in messages]
    for k in ("binary", "roles"):
        local[k] = margins[k] > 0
        local[k + "_cutoffs"] = margins[k] > np.array(cutoffs[k])[groups]
    local["sum"] = margins["binary"] + margins["roles"] > 0
    x = features(margins)
    for k, cols in VIEWS.items():
        local[k] = choice_fusion.apply(x[:, :, cols], fits[k])
    return local


def outside(study, paths):
    predictions = np.full(160, -1)
    for n, path in enumerate(paths, 1):
        order, seen = packet_indices(study, n), set()
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            m = re.fullmatch(r"([0-9]{3})(?: (.*))?", line.strip())
            if not m or not 1 <= int(m[1]) <= len(order):
                raise ValueError(f"Unidentifiable answer in packet {n} from {path.parent.name}")
            i = order[int(m[1]) - 1]
            predictions[i] = int(m[2]) if i not in seen and m[2] in ("0", "1") else -1
            seen.add(i)
    return predictions


def measure(study, answers):
    rows = answers.reshape(40, 4)
    correct = rows == [0, 0, 1, 1]
    solved = correct.all(1)
    pairs = rows.reshape(80, 2)
    unstable = (pairs < 0).any(1) | (pairs[:, 0] != pairs[:, 1])
    counts = dict(correct=int(correct.sum()), versions=correct.sum(0).tolist(), complete=int(solved.sum()),
                  by_writer=solved.reshape(8, 5).sum(1).tolist(), invalid=int((rows < 0).sum()),
                  other_errors=int((~correct[:, 1]).sum()), both_errors=int((~correct[:, 3]).sum()),
                  unstable=int(unstable.sum()))
    if study in ("quoted", "stance"):
        counts["changed"] = int((correct[:, :2] & correct[:, 2:]).sum())
        counts["right_by_writer"] = correct.reshape(8, 20).sum(1).tolist()
        # The writing schedule cycles through the four frames across session boundaries.
        counts["frames"] = {key: dict(complete=int(solved[i::4].sum()), correct=int(correct[i::4].sum()))
                            for i, key in enumerate(FRAMES)}
    return counts


def compare(study, messages, folder):
    path = folder / "local.json"
    record = json.loads(path.read_bytes())
    local = decisions(study, messages, record)
    if study == "stance":
        from training.stance import VIEWS as state_views

        fitted = folder.parent / "decisions.json"
        extra = json.loads(fitted.read_bytes())
        if set(extra) != set(state_views):
            raise ValueError("Expected the five written-quotation rules")
        for name, rows in extra.items():
            values = np.asarray(rows)
            if values.shape != (160,) or values.dtype.kind != "i" or not np.isin(values, [0, 1]).all():
                raise ValueError(f"Invalid decisions for {name}")
            local[name] = values
    other, hashes, missing = {}, {}, {}
    for name in OUTSIDE:
        files = [folder / name / f"{n}.txt" for n in range(1, 5)]
        absent = [p.name for p in files if not p.is_file()]
        if absent:
            missing[name] = absent
        else:
            hashes[name] = [digest(p) for p in files]
            other[name] = outside(study, files)
    answers = {**local, **other}
    results = {k: measure(study, a) for k, a in answers.items()}
    primary = PRIMARY[study]
    candidate = results[primary]
    draws = np.random.default_rng(1776).integers(8, size=(50000, 8))
    gaps, leads = {}, {}
    for family in (local.keys() - {primary}, other.keys()):
        for name in sorted(family):
            control = results[name]
            diff = np.subtract(candidate["by_writer"], control["by_writer"])
            tail = .025 / len(family)
            bounds = np.quantile(diff[draws].sum(1) / 40, [.025, .975, tail, 1 - tail])
            omit = (diff.sum() - diff) / 35
            gaps[name] = dict(delta=float(diff.sum() / 40), interval=bounds[:2].tolist(),
                              simultaneous=bounds[2:].tolist(), omit_one=omit.tolist())
            leads[name] = bool(bounds[2] > 0 and min(omit) > 0 and candidate["correct"] >= control["correct"])
            if study in ("quoted", "stance"):
                signs = np.array(list(product((-1, 1), repeat=len(diff))))
                p = float(np.mean(np.abs((signs * diff).sum(1)) >= abs(diff.sum())))
                gaps[name]["exchange"] = p
                leads[name] &= p <= (.05 / len(other) if name in other else .05)
    if study == "stance":
        checks = {k: leads[k] for k in ("maximum", "binary", "roles_cutoffs", "fitted")}
        checks.update({k: candidate[k] <= results["binary"][k] for k in ("other_errors", "both_errors", "unstable")})
        contributions = dict(pairing_helped=leads["unpaired"], states_helped=leads["margins"],
                             quotes_helped=leads["ordinary"], decisions=digest(fitted),
                             training={s: digest(BENCH / s / "answers/local.json") for s in ("holder", "quoted")})
    elif study == "quoted":
        binary = results["binary"]
        checks = dict(lead=leads["maximum"] and leads["binary"], changed=candidate["changed"] >= binary["changed"],
                      attribution=all(candidate[e] <= binary[e] for e in ("other_errors", "both_errors", "unstable")))
        contributions = dict(cutoffs_helped=leads["roles"], format_helped=leads["binary_cutoffs"])
    else:
        checks = dict(lead=all(leads[k] for k in ("maximum", "binary", "roles")),
                      attribution=all(candidate[e] <= results[k][e] for k in ("binary", "roles")
                                      for e in ("other_errors", "both_errors")))
        contributions = dict(fit_helped=all(checks.values()) and all(leads[k] for k in ("sum", "binary_fit", "roles_fit")))
    return dict(source=record["source"], local=digest(path), outside=hashes, missing=missing,
                results=results, gaps=gaps, checks=checks, qualified=all(checks.values()), **contributions,
                ahead=[k for k in other if leads[k]]), {k: v.astype(int).tolist() for k, v in answers.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "questions", "read", "compare"))
    parser.add_argument("--study", choices=tuple(PRIMARY), default="holder")
    parser.add_argument("--packet", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--answers", type=Path)
    args = parser.parse_args()
    rows = writing(args.study)
    if args.action == "questions":
        print(packet(args.study, rows, args.packet), end="")
    elif args.action == "check":
        path = verify(args.directory / "tokenizer.json", FILES["9B"]["tokenizer.json"])
        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        for name, letters, prompts in inputs(rows):
            lengths = [len(query.tokens(tokenizer, q, letters)[0]) for q in prompts]
            print(name, len(lengths), "questions. Longest:", max(lengths))
    elif args.action == "read":
        read(args.study, rows, args.directory)
    else:
        report, picks = compare(args.study, rows, args.answers or BENCH / args.study / "answers")
        write(ROOT / args.study / "comparison.json", report)
        write(ROOT / args.study / "readings.json", picks)
