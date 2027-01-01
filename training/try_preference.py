"""Check for a current preference in one JSON object from stdin. Nothing is saved."""

import argparse
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np

from socialite import query
from socialite.assets import CACHE, verify
from socialite.context import Encoder
from training import basis, conditions, preferences

CHOICES = ("prefer", "avoid", "unclear")


def question(item, *, evidence=False):
    fields = ("passage", "person", "goal", "option")
    if (not isinstance(item, dict) or set(item) != set(fields)
            or any(not isinstance(v, str) or not v.strip() for v in item.values())
            or any(item[k].splitlines() != [item[k]] for k in fields[1:])):
        raise ValueError("Supply passage, person, goal and option as strings. Only the passage can span lines.")
    row = tuple(item[k] for k in fields)
    return list(islice(basis.questions(row), 6)) if evidence else conditions.questions(*row)[0]


def evidence_choice(scores):
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (6, 4) or not np.isfinite(values).all():
        raise ValueError("Expected six complete evidence and direction readings")
    source = basis.pooled(values[None, :4])[0]
    direction = basis.pooled(values[None, 4:])[0]
    if max(source[:2]) <= max(source[2:]) or direction[0] == direction[1]:
        return "unclear"
    return CHOICES[direction.argmax()]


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
    parser.add_argument("--fit", help="Instead compare the earlier readers using the digest from training.preferences fit")
    args = parser.parse_args()
    try:
        item = json.load(sys.stdin)
        if args.fit is None:
            prompts = question(item, evidence=True)
            encoder = Encoder(args.directory, "9B")
            scores = [query.features(encoder, prompt, basis.LETTERS)[1] for prompt in prompts]
            result = {"preference": evidence_choice(scores)}
        else:
            prompt = question(item)
            fit = json.loads(verify(preferences.FIT, args.fit).read_bytes())
            if any(fit[k] != v for k, v in preferences.source().items()):
                raise ValueError("Different training data, plan, decoder or question")
            with np.load(verify(preferences.WEIGHTS, fit["weights"]), allow_pickle=False) as weights:
                state, logits = query.features(Encoder(args.directory, "9B"), prompt, conditions.LETTERS)
                result = choices(state, logits, weights)
        print(json.dumps(result))
    except (OSError, ValueError) as error:
        parser.error(str(error))
