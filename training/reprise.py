"""Train all four interpretations together using a different set of short answers."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from socialite import query
from socialite.assets import CACHE, digest
from socialite.context import Encoder
from training import frames, holder, meaning
from training.replay import write

ROOT = holder.ROOT / "reprise"
BENCH = holder.BENCH / "reprise"
DATA = holder.DATA / "reprise.tsv"
PLAN = Path(__file__).with_suffix(".md")
WRITERS = PLAN.with_name("reprise_writers.md")
TRAINING = frames.BENCH / "answers/local.json"
VIEWS = {"joint": ("source", "direct"), "ordinary": ("source", "direct"),
         "context": ("source",), "intact": ("direct",), "scores": ("binary", "four")}


def writing():
    return frames.writing(DATA, frames.writing())


def source(texts):
    return frames.source(texts, DATA, PLAN, WRITERS, TRAINING)


def features(rows):
    blocks = {}
    for name, key in (("source", "binary"), ("direct", "four")):
        x = rows[name]
        blocks[name] = x[:, :, :4096].mean(1)
        mean = (x[:, 0, 4096:] + x[:, 1, 4096:][:, ::-1]) / 2
        blocks[key] = mean - mean.mean(1, keepdims=True)
    return blocks


def fit(encoder=None):
    texts = frames.writing()
    record = json.loads(TRAINING.read_bytes())
    frames.decisions(record, frames.source(texts))
    rows = frames.states(texts, "frames", encoder, include_kind=False)
    for key, x in rows.items():
        if not np.array_equal(x[:, :, 4096:], record[key + "_scores"]):
            raise ValueError(f"Different training answers for {key}")
    blocks = features(rows)
    # Within a group P subtracts the four-note mean. P² = P, so (I + P)⁻¹ = I − P/2.
    centered = np.eye(4) - .25
    target = np.tile(centered, (24, 1))
    contrast = np.kron(np.eye(24), centered)
    fits = {}
    for name, keys in VIEWS.items():
        parts, means, scales = [], [], []
        for key in keys:
            mean = blocks[key].mean(0)
            values = blocks[key] - mean
            scale = np.sqrt(np.square(values).sum() / len(target))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid scale for {key}")
            means.append(mean)
            scales.append(np.full(len(mean), scale))
            parts.append(values / scale)
        x = np.column_stack(parts)
        kernel = np.dot(x, x.T) + np.eye(len(target))
        if name != "ordinary":
            kernel -= contrast / 2
        dual = np.linalg.solve(kernel, target)
        np.testing.assert_allclose(np.dot(kernel, dual), target, atol=1e-9, rtol=0)
        weight = np.dot(x.T, dual) / np.concatenate(scales)[:, None]
        fits[name] = weight, np.dot(np.concatenate(means), weight)
    return fits


def predict(rows, fits):
    blocks = features(rows)
    choices = {}
    for name, (weight, offset) in fits.items():
        scores = np.dot(np.column_stack([blocks[key] for key in VIEWS[name]]), weight) - offset
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite class scores")
        choices[name] = scores.argmax(1).tolist()
    return choices


def read(texts, fits, previous, encoder):
    rows = frames.states(texts, "reprise", encoder)
    return dict(source=source(texts), fit=frames.fingerprint(fits), previous=frames.fingerprint(previous),
                classes=predict(rows, fits), **frames.predict(rows, previous))


def trial(text, fits, encoder):
    line = meaning.quotation(text)
    rows = {}
    for key, letters, prompts in meaning.questions([text], []):
        if key != "kind":
            values = [np.concatenate(query.features(encoder, p, letters)) for p in prompts]
            rows[key] = np.asarray([values], dtype=np.float64)
    answer = predict(rows, {"joint": fits["joint"]})["joint"][0]
    return dict(quote=line, reading=meaning.LABELS[answer], forced_choice=True)


def compare(texts, folder):
    path = folder / "local.json"
    record = json.loads(path.read_bytes())
    local = frames.decisions(record, source(texts))
    if set(record["classes"]) != set(VIEWS) or record["previous"] != json.loads(TRAINING.read_bytes())["fit"]:
        raise ValueError("Missing classifier or different previous fit")
    for name, values in record["classes"].items():
        row = np.asarray(values)
        if row.shape != (96,) or row.dtype.kind != "i" or not np.isin(row, range(4)).all():
            raise ValueError(f"Invalid decisions for {name}")
        local[name] = row
    report, readings = frames.score(local, folder, WRITERS, "joint", "joined", ("joined", "direct", "masked"))
    return dict(source=record["source"], local=digest(path), fit=record["fit"], **report), readings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "try", "questions", "fit", "read", "compare"))
    parser.add_argument("--packet", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--answers", type=Path, default=BENCH / "answers")
    args = parser.parse_args()
    if args.action == "questions":
        print(frames.packet(writing(), args.packet, "reprise"), end="")
    elif args.action == "compare":
        report, predictions = compare(writing(), args.answers)
        write(ROOT / "comparison.json", report)
        write(ROOT / "readings.json", predictions)
    else:
        try:
            if args.action == "try":
                text = sys.stdin.read().strip()
                meaning.quotation(text)
            models = fit(Encoder(args.directory, "9B") if args.action == "prepare" else None)
            if args.action in ("prepare", "fit"):
                print(frames.fingerprint(models))
            elif args.action == "try":
                print(json.dumps(trial(text, models, Encoder(args.directory, "9B")), ensure_ascii=False))
            else:
                write(ROOT / "local.json", read(writing(), models, frames.fit(), Encoder(args.directory, "9B")))
        except FileNotFoundError as error:
            parser.error(f"{error}. Run training.reprise prepare first. The full comparison also needs training.meaning read.")
        except (OSError, ValueError) as error:
            parser.error(str(error))
