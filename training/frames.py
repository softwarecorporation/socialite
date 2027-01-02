"""Check the same short answer in four contexts. Fit only on the earlier paired notes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from socialite import query
from socialite.assets import CACHE, digest
from socialite.context import Encoder, REVISIONS
from training import focus, holder, meaning, stakes
from training.replay import write

ROOT = holder.ROOT / "frames"
BENCH = holder.BENCH / "frames"
DATA = holder.DATA / "frames.tsv"
PLAN = Path(__file__).with_suffix(".md")
WRITERS = PLAN.with_name("frames_writers.md")
EARLIER = meaning.BENCH / "answers/local.json"
VIEWS = {"transfer": ("source", "yes"), "masked": ("source",), "full": ("direct",),
         "margins": ("yes", "current"), "unpaired": ("source", "direct"), "joined": ("source", "direct")}


def writing(data=DATA, prior=()):
    header, *rows = data.read_text(encoding="utf-8").splitlines()
    if header != "id\tnone\tfeeling\twish\tneed" or len(rows) != 24:
        raise ValueError("Expected 24 situations with four readings each")
    known = {meaning.quotation(t).casefold() for t in meaning.writing()[0]}
    known.update(meaning.quotation(t).casefold() for t in prior)
    texts = []
    for i, row in enumerate(rows):
        key, *notes = row.split("\t")
        if key != f"{'ABCDEFGHIJKL'[i // 2]}{i % 2 + 1}" or len(notes) != 4:
            raise ValueError("Missing version or unexpected order")
        line = meaning.quotation(notes[0])
        if (line.casefold() in known or not 2 <= len(line.split()) <= 5
                or any(t != t.strip() or meaning.quotation(t) != line for t in notes)):
            raise ValueError(f"Expected one new fragment repeated unchanged in {key}")
        known.add(line.casefold())
        texts.extend(notes)
    if len(set(texts)) != 96:
        raise ValueError("Repeated note")
    return texts


def order(n, study):
    indices = [4 * i + stakes.shuffle(f"{study}:{i}", range(4))[n - 1] for i in range(24)]
    return stakes.shuffle(f"{study}:packet:{n}", indices)


def packet(texts, n, study="frames"):
    return meaning.render_packet(texts, order(n, study))


def source(texts, data=DATA, plan=PLAN, writers=WRITERS, training=EARLIER):
    prompts = list(meaning.questions(texts, []))
    return dict(model=REVISIONS["9B"], training=digest(training), plan=digest(plan), authors=digest(writers),
                writing=digest(data), questions=sha256(json.dumps(prompts).encode()).hexdigest(),
                packets=[sha256(packet(texts, n, data.stem).encode()).hexdigest() for n in range(1, 5)])


def features(rows):
    blocks = {}
    for name, key in (("source", "yes"), ("direct", "current")):
        data = rows[name]
        blocks[name] = data[:, :, :4096].mean(1)
        scores = (data[:, 0, 4096:] + data[:, 1, 4096:][:, ::-1]) / 2
        blocks[key] = scores[:, 1:].max(1, keepdims=True) - scores[:, :1]
    return blocks


def fit():
    texts, gold = meaning.writing()
    record = json.loads(EARLIER.read_bytes())
    meaning.decisions(texts, record)
    rows = {}
    for key, letters, prompts in meaning.inputs(texts):
        if key == "kind":
            continue
        blocks = focus.state_blocks(f"meaning-{key}", prompts, render=str, answers=letters)
        x = np.concatenate(list(blocks), dtype=np.float64).reshape(-1, 2, 4096 + len(letters))
        if not np.array_equal(x[-72:, :, 4096:], record[key + "_scores"]):
            raise ValueError(f"Training scores changed for {key}")
        rows[key] = x
    blocks = features(rows)
    fits = {}
    for name, keys in VIEWS.items():
        if name == "transfer":
            design = [blocks[key][:80] for key in keys]
            target = np.tile([0, 1], 40)
        else:
            design = [blocks[key][-72:] for key in keys]
            target = (gold > 0).astype(int)
        fits[name] = meaning.fit_ownership(design, target, paired=name != "unpaired")
    prior = meaning.attribution([blocks[k][-72:] for k in VIEWS["transfer"]], fits["transfer"])
    if not np.array_equal(prior, record["transfer"]):
        raise ValueError("The earlier training run no longer reproduces its decisions")
    return fits


def fingerprint(fits):
    return holder.fit_digest({name: np.round(np.append(w, b), 8).tolist() for name, (w, b) in fits.items()})


def predict(rows, fits):
    blocks = features(rows)
    gates = {name: meaning.attribution([blocks[k] for k in VIEWS[name]], model).tolist()
             for name, model in fits.items()}
    return dict(gates=gates, **{key + "_scores": x[:, :, 4096:].tolist() for key, x in rows.items()})


def states(texts, study, encoder, *, include_kind=True):
    rows = {}
    for key, letters, prompts in meaning.questions(texts, []):
        if key == "kind" and not include_kind:
            continue
        blocks = focus.state_blocks(f"{study}-{key}", prompts, encoder, render=str, answers=letters)
        rows[key] = np.concatenate(list(blocks), dtype=np.float64).reshape(len(texts), 2, -1)
    return rows


def read(texts, fits, encoder):
    rows = states(texts, "frames", encoder)
    return dict(source=source(texts), fit=fingerprint(fits), **predict(rows, fits))


def trial(text, fits, encoder):
    line = meaning.quotation(text)
    rows = {}
    # The benchmark cache is only for fixed public material. Never write user input or states.
    for key, letters, prompts in meaning.questions([text], []):
        values = [np.concatenate(query.features(encoder, p, letters)) for p in prompts]
        rows[key] = np.asarray([values], dtype=np.float64)
    record = predict(rows, fits)
    outcomes = meaning.choices(record, 1)
    for name in ("transfer", "joined"):
        outcomes[name] = record["gates"][name] * outcomes["kind"]
    return dict(quote=line, forced_choice=True, **{name: meaning.LABELS[outcomes[name][0]]
                                                for name in ("direct", "split", "transfer", "joined")})


def measure(values, frames):
    answers = values.reshape(24, 4)
    correct = answers == np.arange(4)
    complete = correct.all(1)
    false = answers[:, 0] > 0
    pos = answers[:, 1:]
    return dict(complete=int(complete.sum()), by_session=complete.reshape(12, 2).sum(1).tolist(),
                correct=int(correct.sum()), by_label=correct.sum(0).tolist(), three=int(correct[:, 1:].all(1).sum()),
                false_claims=int(false.sum()), misses=int((pos == 0).sum()), invalid=int((answers < 0).sum()),
                wrong_kind=int(((pos > 0) & ~correct[:, 1:]).sum()),
                by_frame={k: int(false[frames == k].sum()) for k in "STFH"})


def decisions(record, expected):
    if record["source"] != expected or set(record["gates"]) != set(VIEWS):
        raise ValueError("Different model, training data, writing or questions")
    local = meaning.choices(record, 96)
    for name, values in record["gates"].items():
        gate = np.asarray(values)
        if gate.shape != (96,) or gate.dtype.kind != "i" or not np.isin(gate, [0, 1]).all():
            raise ValueError(f"Invalid decisions for {name}")
        local[name] = gate * local["kind"]
    return local


def score(local, folder, writers, primary, baseline, comparisons):
    other, hashes, missing = {}, {}, {}
    for name in holder.OUTSIDE:
        paths = [folder / name / f"{n}.txt" for n in range(1, 5)]
        absent = [p.name for p in paths if not p.is_file()]
        if absent:
            missing[name] = absent
            continue
        hashes[name] = [digest(p) for p in paths]
        answers = np.full(96, -1)
        for n, p in enumerate(paths, 1):
            answers[order(n, writers.stem.removesuffix("_writers"))] = stakes.parse(p.read_text(encoding="utf-8"), 24, "abcd")
        other[name] = answers
    frames = np.array([cell.strip() for line in writers.read_text(encoding="utf-8").splitlines()
                       if line.startswith("| ") and line[2:6] in {f"{c} | " for c in "ABCDEFGHIJKL"}
                       for cell in line.split("|")[-3:-1]])
    if sorted(frames) != sorted("STFH" * 6):
        raise ValueError("Missing negative frame assignments")
    readings = {**local, **other}
    results = {k: measure(v, frames) for k, v in readings.items()}
    candidate, old = results[primary], results[baseline]
    gaps = {k: meaning.gap(candidate, r, len(local) - 1 if k in local else len(holder.OUTSIDE))
            for k, r in results.items() if k != primary}
    checks = dict(lead=all(gaps[k]["ahead"] for k in comparisons),
                  errors=all(candidate[k] <= old[k] for k in ("false_claims", "misses")),
                  categories=all(a >= b for a, b in zip(candidate["by_label"][1:], old["by_label"][1:])))
    report = dict(outside=hashes, missing=missing, labels=list(meaning.LABELS), results=results,
                  gaps=gaps, checks=checks, qualified=all(checks.values()))
    return report, {k: v.tolist() for k, v in readings.items()}


def compare(texts, folder):
    path = folder / "local.json"
    record = json.loads(path.read_bytes())
    local = decisions(record, source(texts))
    report, readings = score(local, folder, WRITERS, "joined", "transfer", ("transfer", "split", "direct"))
    return dict(source=record["source"], local=digest(path), fit=record["fit"], **report), readings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("try", "questions", "fit", "read", "compare"))
    parser.add_argument("--packet", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--answers", type=Path, default=BENCH / "answers")
    args = parser.parse_args()
    if args.action in ("try", "fit", "read"):
        try:
            if args.action == "try":
                text = sys.stdin.read().strip()
                meaning.quotation(text)
            models = fit()
        except FileNotFoundError as error:
            parser.error(f"{error}. First run python -m training.meaning read")
        except ValueError as error:
            parser.error(str(error))
        if args.action == "fit":
            print(fingerprint(models))
        elif args.action == "try":
            try:
                print(json.dumps(trial(text, models, Encoder(args.directory, "9B")), ensure_ascii=False))
            except (OSError, ValueError) as error:
                parser.error(str(error))
        else:
            write(ROOT / "local.json", read(writing(), models, Encoder(args.directory, "9B")))
    elif args.action == "questions":
        print(packet(writing(), args.packet), end="")
    else:
        report, predictions = compare(writing(), args.answers)
        write(ROOT / "comparison.json", report)
        write(ROOT / "readings.json", predictions)
