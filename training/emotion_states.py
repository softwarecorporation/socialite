"""Read each training or validation comment once, retaining only frozen Qwen states."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from socialite.affect import MAX_TOKENS, prompt
from socialite.assets import CACHE
from socialite.context import Encoder, REVISIONS
from training.goemotions import ROOT, disputed, examples

LAYERS = (20, 26, 31)
SHARD = 512
WIDTH = 4096
SOURCES = ("train", "disputed", "dev")


def chunks(split):
    if split not in SOURCES:
        raise ValueError("Only training and development states are used for fitting")
    texts = disputed()[0] if split == "disputed" else examples(split)[0]
    for start in range(0, len(texts), SHARD):
        inputs = [prompt(t) for t in texts[start:start + SHARD]]
        signature = hashlib.sha256(json.dumps([REVISIONS["9B"], LAYERS, inputs]).encode()).hexdigest()
        yield ROOT / "states" / f"{split}-{start:05}.npz", signature, inputs


def read(path, signature, count):
    with np.load(path, allow_pickle=False) as data:
        if str(data["signature"]) != signature:
            raise ValueError(f"Mismatched emotion inputs: {path}")
        values = data["states"]
    if (values.dtype != np.float16 or values.shape != (count, len(LAYERS), WIDTH)
            or not np.allclose(np.linalg.norm(values.astype(np.float32), axis=-1), 1, atol=0.001)):
        raise ValueError(f"Invalid emotion states: {path}")
    return values


def extract(encoder, split, limit=None):
    for number, (path, signature, inputs) in enumerate(chunks(split), 1):
        if limit is not None and number > limit:
            break
        if not path.exists():
            features = encoder.encode(inputs, LAYERS, max_tokens=MAX_TOKENS).reshape(len(inputs), len(LAYERS), WIDTH)
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / path.name
                np.savez(staged, signature=signature, states=features.astype(np.float16))
                read(staged, signature, len(inputs))
                staged.replace(path)
            print(split, number, len(inputs), "comments", flush=True)
        else:
            read(path, signature, len(inputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SOURCES)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--limit", type=int, help="Stop after this many 512-comment shards")
    args = parser.parse_args()
    extract(Encoder(args.directory, "9B"), args.split, args.limit)
