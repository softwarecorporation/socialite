"""Compare two proposed readings of one call. Only the word naming the reading changes."""

import hashlib
import json

import numpy as np

from socialite.assets import CACHE
from socialite.context import REVISIONS, probabilities, render
from training.data import load
from training.represent import DEV, TRAIN, read_states

VIEWS = ("serious", "playful")
RECIPES = ("direct", *VIEWS, "shared", "change", "both")
SPLITS = (*TRAIN["call"], *DEV["call"], "matched/dev")
OUT = CACHE / "matched" / "readings"


def prompts(rows, tokenizer):
    pair = [[render(r.text, r.previous, view) for r in rows] for view in VIEWS]
    if tokenizer is not None:
        (s,), (p,) = [tokenizer.encode(" " + view, add_special_tokens=False).ids for view in VIEWS]
        for texts in zip(*pair, strict=True):
            a, b = [tokenizer.encode(t, add_special_tokens=False).ids for t in texts]
            if len(a) > 512 or [(i, j) for i, j in zip(a, b, strict=True) if i != j] != [(s, p)]:
                raise ValueError("Expected exactly one token to change in a prompt of at most 512 tokens")
    return pair


def states(encoder=None):
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = {name: [] for name in VIEWS}
    for split in SPLITS:
        pair = prompts(load(split), encoder.tokenizer if encoder else None)
        for view, group in zip(VIEWS, pair, strict=True):
            # Checkpoint 64 individual calls. Batch shape can change the 4-bit decoder's output.
            for start in range(0, len(group), 64):
                part = group[start:start + 64]
                key = json.dumps([REVISIONS["9B"], "single", view, start, part], ensure_ascii=False)
                signature = hashlib.sha256(key.encode()).hexdigest()
                path = OUT / f"{split.replace('/', '-')}-{view}-{start}.npz"
                if encoder and not path.exists():
                    values = np.concatenate([encoder.encode([t], [27]) for t in part])
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez(tmp, signature=signature, states=values, layer=27)
                    tmp.replace(path)
                block = read_states(path, signature, 27)
                if block.shape != (len(part), 4096):
                    raise ValueError(f"Incomplete 9B states: {path}")
                if encoder:
                    if start == 0 or start + len(part) == len(group):
                        i = int(signature[:4], 16) % len(part)
                        np.testing.assert_array_equal(encoder.encode([part[i]], [27])[0], block[i])
                    print(split, view, start + len(part), "of", len(group), flush=True)
                blocks[view].append(block)
    return {name: np.concatenate(parts) for name, parts in blocks.items()}


def design(kind, serious, playful):
    if kind == "serious":
        return serious
    if kind == "playful":
        return playful
    if kind == "shared":
        return (serious + playful) * 0.5
    if kind == "change":
        return playful - serious
    if kind == "both":
        return np.concatenate((serious, playful), axis=1)
    raise ValueError(f"Unknown proposal: {kind}")


def check_projection(kind, serious, playful, params):
    # The live reader concatenates prompts. Fold a sum or a difference into the classifier.
    weight = params["call_weight"]
    if kind == "shared":
        weight = np.concatenate((weight / 2, weight / 2))
    elif kind == "change":
        weight = np.concatenate((-weight, weight))
    inputs = design(kind if kind in VIEWS else "both", serious, playful)
    projected = probabilities(inputs, dict(params, call_weight=weight), "call")
    reference = probabilities(design(kind, serious, playful), params, "call")
    np.testing.assert_allclose(projected, reference, atol=2e-5, rtol=1e-5)
    np.testing.assert_array_equal(projected.argmax(1), reference.argmax(1))
