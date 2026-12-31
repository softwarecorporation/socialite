"""Read one comment at a time with the packaged decoder and the selected emotion head."""

import argparse
import json
from pathlib import Path

import numpy as np

from socialite import affect
from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder, REVISIONS
from training.affect import calibrate
from training.compare_emotions import FROZEN, SCORES
from training.goemotions import ROOT, examples
from training.specialists import comments, load, save, spot_checks


def singletons(encoder, head, texts, split, revision):
    """Resume only when both the input order and the fitted model match the checkpoint."""
    result = []
    for start in range(0, len(texts), 256):
        group = texts[start:start + 256]
        chunk = ROOT / "singletons" / revision / f"{split}-{start:05}.npz"
        if not chunk.is_file():
            values = np.concatenate([affect.predict(encoder, [text], head) for text in group])
            save(chunk, group, revision, values)
        result.append(load(chunk, group, revision))
        print(split, start + len(group), "of", len(texts), flush=True)
    return np.concatenate(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test", "brighter", "eight"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--candidate", type=Path, help="Calibrate this selected fit on validation and package it")
    args = parser.parse_args()
    if args.candidate is not None and args.split != "dev":
        parser.error("Only the development split may calibrate a candidate")
    if args.split != "dev":
        record = json.loads(FROZEN.read_text())["socialite"]
        verify(affect.WEIGHTS, record["revision"])
    path = args.candidate or affect.WEIGHTS
    model = affect.load(path, REVISIONS["9B"])
    texts = comments(args.split)
    encoder = Encoder(args.directory, "9B")
    values = singletons(encoder, model, texts, args.split, digest(path))
    if args.candidate is not None:
        model["thresholds"] = calibrate(examples("dev")[2], values)
        np.savez(affect.WEIGHTS, **model)
    published = affect.load(affect.WEIGHTS, REVISIONS["9B"])
    for i in spot_checks(texts):
        np.testing.assert_array_equal(affect.predict(encoder, [texts[i]], published)[0], values[i])
    save(SCORES / "socialite" / f"{args.split}.npz", texts, digest(affect.WEIGHTS), values)
