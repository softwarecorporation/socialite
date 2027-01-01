"""Compare the earlier preference classifiers on one JSON object from stdin."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from socialite import query
from socialite.assets import CACHE, verify
from socialite.context import Encoder
from socialite.preference import CHOICES, fields
from training import conditions, preferences


def question(item):
    return conditions.questions(*fields(item))[0]


def choices(state, logits, weights):
    scores = logits.astype(np.float64)
    scores -= scores.mean()
    result = {"question": CHOICES[scores.argmax()]}
    for name, features in (("scores", scores), ("combined", np.concatenate((state, scores)))):
        w, b = weights[name], weights[name + "_bias"]
        if w.shape != (len(features), 3) or b.shape != (3,) or not np.isfinite(w).all() or not np.isfinite(b).all():
            raise ValueError("Invalid preference classifier")
        result[name] = CHOICES[(np.einsum("i,ij->j", features, w) + b).argmax()]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--fit", required=True, help="Digest from training.preferences fit")
    args = parser.parse_args()
    try:
        prompt = question(json.load(sys.stdin))
        fit = json.loads(verify(preferences.FIT, args.fit).read_bytes())
        if any(fit[k] != v for k, v in preferences.source().items()):
            raise ValueError("Different training data, plan, decoder or question")
        with np.load(verify(preferences.WEIGHTS, fit["weights"]), allow_pickle=False) as weights:
            state, logits = query.features(Encoder(args.directory, "9B"), prompt, conditions.LETTERS)
            result = choices(state, logits, weights)
        print(json.dumps(result))
    except (OSError, ValueError) as error:
        parser.error(str(error))
