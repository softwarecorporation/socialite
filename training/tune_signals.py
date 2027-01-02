"""Train a small signal-specific update without changing the intent or call readers."""

import argparse
import csv
import json
import math
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from socialite import signals
from socialite.assets import CACHE, digest
from socialite.context import Encoder, REVISIONS
from training.replay import write

DATA = Path("data/affect")
OUTPUT = CACHE / "affect"
RECIPES = ("attention", "paired", "wide")
RETENTION = ("tokens", "retain")
BATCH = 8
EPOCHS = 4


def supervision(tokenizer, source=DATA / "train.tsv"):
    """Keep the first differing answer token for genuine same-text counterfactuals."""
    rows = {}
    groups = defaultdict(list)
    with source.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
            key, text, previous, answer = (row[k] for k in ("id", "text", "previous", "answer"))
            if key in rows or signals.parse(answer, text, previous)["status"] != "ok":
                raise ValueError(f"Invalid supervision: {key}")
            prompt = tokenizer.encode(signals.prompt(text, previous), add_special_tokens=False).ids
            target = tokenizer.encode(answer, add_special_tokens=False).ids + [tokenizer.token_to_id("<|im_end|>")]
            if len(prompt) > 512 or len(target) > signals.LIMIT:
                raise ValueError(f"Would truncate {key}")
            rows[key] = (prompt + target[:-1], target)
            groups[text].append(key)
    rivals = {}
    for group in groups.values():
        if len(group) == 1:
            continue
        a, b = group
        left, right = rows[a][1], rows[b][1]
        pivot = next(i for i, (u, v) in enumerate(zip(left, right)) if u != v)
        rivals[a], rivals[b] = (pivot, right[pivot], b), (pivot, left[pivot], a)
    return rows, rivals


def units(rows, rivals, rng, together):
    if not together:
        return [(key,) for key in rng.permutation(list(rows)).tolist()]
    pairs = [(key, other) for key, (_, _, other) in rivals.items() if key < other]
    rng.shuffle(pairs)
    singles = rng.permutation([key for key in rows if key not in rivals]).tolist()
    pairs.extend(zip(singles[::2], singles[1::2], strict=True))
    rng.shuffle(pairs)
    return pairs


def prefix(encoder, rows):
    """Teacher-force once through blocks 1–31. Keep only the input to block 32 in memory."""
    import mlx.core as mx

    states = {}
    for key, (tokens, _) in rows.items():
        x = encoder.text.embed_tokens(mx.array([tokens]))
        for block in encoder.text.layers[:-1]:
            x = block(x, mask=None if block.is_linear else "causal")
        x = mx.stop_gradient(x)
        mx.eval(x)
        states[key] = x
        if len(states) % 40 == 0:
            print("Encoded", len(states), "training examples", flush=True)
    return states


def next_logits(view, state, count):
    import mlx.core as mx

    x = view.text.layers[-1](state, mask="causal")
    return view.language.lm_head(view.text.norm(x[0, -count:])).astype(mx.float32)


def anchors(encoder, rows, states, source):
    """Protect tokens the unmodified reader already gets right on indirect training passages."""
    import mlx.core as mx
    from mlx import nn

    frozen = {}
    with source.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
            key = row["id"]
            if key not in rows or not any(s[2] == "implied" for s in json.loads(row["answer"])):
                continue
            target = mx.array(rows[key][1])
            logits = next_logits(encoder, states[key], len(target))
            loss = nn.losses.cross_entropy(logits, target, reduction="none")
            frozen[key] = mx.where(mx.argmax(logits, axis=-1) == target, loss + 0.1, mx.inf)
            mx.eval(frozen[key])
    return frozen


def field_weights(tokenizer, answer):
    """Double the first three values of each record, preserving total answer weight."""
    strings = list(re.finditer(r'"(?:[^"\\]|\\.)*"', answer))
    if [json.loads(m[0]) for m in strings] != [s for item in json.loads(answer) for s in item]:
        raise ValueError("Could not locate all answer fields")
    spans = [(m.start() + 1, m.end() - 1) for i, m in enumerate(strings) if i % 5 < 3]
    offsets = tokenizer.encode(answer, add_special_tokens=False).offsets
    weights = [1 + any(a < end and b > start for start, end in spans) for a, b in offsets]
    weights.append(1)  # The stop token is outside the JSON.
    return np.array(weights, dtype=np.float32) * (len(weights) / sum(weights))


def objective(view, group, mean_length, hard):
    import mlx.core as mx
    from mlx import nn

    costs, gaps = [], []
    for state, target, rival, anchor, weights in group:
        logits = next_logits(view, state, len(target))
        losses = nn.losses.cross_entropy(logits, mx.array(target), reduction="none")
        weighted = losses if weights is None else losses * weights
        if anchor is not None:
            weighted = weighted + mx.maximum(0.0, losses - anchor)
        # Normalize the token loss only. Both terms are averaged over passages at the update.
        costs.append(weighted.mean() if mean_length is None else weighted.sum() / mean_length)
        if rival is not None:
            pivot, other, _ = rival
            gaps.append(1.0 - (logits[pivot, target[pivot]] - logits[pivot, other]))
    if hard and gaps:
        x, y = gaps
        return sum(costs) + 0.16 * mx.logaddexp(0.0, mx.logaddexp(x, y) - math.log(2))
    return sum(costs) + sum(0.08 * mx.logaddexp(0.0, x) for x in gaps)


def fit(encoder, rows, rivals, states, recipe, seed, epochs=EPOCHS, *, source=DATA / "train.tsv", output=OUTPUT):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map
    from socialite.signal_adapter import adapt

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    view, adapter = adapt(encoder, wide=recipe == "wide")
    params = dict(tree_flatten(adapter.trainable_parameters()))
    if not params or not all(k.endswith((".lora_a", ".lora_b")) for k in params):
        raise ValueError("Unexpected trainable parameters")
    params_count = sum(w.size for w in params.values())
    print(recipe, seed, params_count, "trainable parameters", flush=True)
    optimizer = optim.AdamW(learning_rate=0.0008 if recipe != "wide" else 0.0004, weight_decay=0.01)
    gradient = nn.value_and_grad(adapter, objective)
    together = recipe in ("together", "hard")
    frozen = anchors(encoder, rows, states, source) if together or recipe in ("retain", "fields") else {}
    weights = {}
    if recipe == "fields":
        with source.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
                weights[row["id"]] = mx.array(field_weights(encoder.tokenizer, row["answer"]))
        if weights.keys() != rows.keys() or any(len(weights[k]) != len(rows[k][1]) for k in rows):
            raise ValueError("Misaligned token weights")
    details = dict(recipe=recipe, seed=seed, trainable=params_count, revision=REVISIONS["9B"],
                   train_sha256=digest(source), epochs=[])
    directory = output / f"{recipe}-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    size = BATCH // 2 if together else BATCH
    for epoch in range(1, epochs + 1):
        order = units(rows, rivals, rng, together)
        losses, norms = [], []
        for start in range(0, len(order), size):
            batch = order[start:start + size]
            n = sum(map(len, batch))
            mean_length = None
            if recipe in RETENTION or weights or together:
                mean_length = sum(len(rows[k][1]) for group in batch for k in group) / n
            total = None
            for keys in batch:
                group = [(states[k], rows[k][1], rivals.get(k) if recipe != "attention" else None,
                          frozen.get(k), weights.get(k)) for k in keys]
                loss, grad = gradient(view, group, mean_length, recipe == "hard")
                total = grad if total is None else tree_map(lambda a, b: a + b, total, grad)
                mx.eval(loss, total)
                losses.extend([loss.item() / len(keys)] * len(keys))
            grad, norm = optim.clip_grad_norm(tree_map(lambda g: g / n, total), 1.0)
            optimizer.update(adapter, grad)
            mx.eval(adapter.trainable_parameters(), optimizer.state, norm)
            norms.append(norm.item())
            if not math.isfinite(norms[-1]) or not np.isfinite(losses[-n:]).all():
                raise ValueError(f"Nonfinite update in epoch {epoch}, row {start}")
        if not any(norms):
            raise ValueError("The adapter did not receive gradients")
        path = directory / f"{epoch}.safetensors"
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            stage = Path(tmp) / path.name
            mx.save_safetensors(str(stage), dict(tree_flatten(adapter.trainable_parameters())))
            stage.replace(path)
        result = dict(epoch=epoch, sha256=digest(path), mean_loss=float(np.mean(losses)), max_norm=max(norms))
        details["epochs"].append(result)
        print(recipe, seed, result, flush=True)
        write(directory / "training.json", details)
    return view


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipes", choices=(*RECIPES, *RETENTION), nargs="+")
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    encoder = Encoder(args.directory, "9B")
    rows, rivals = supervision(encoder.tokenizer)
    states = prefix(encoder, rows)
    for recipe in args.recipes:
        fit(encoder, rows, rivals, states, recipe, args.seed)
