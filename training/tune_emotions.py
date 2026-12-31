"""Fit independent emotion scores on the frozen decoder. Only development chooses the readout."""

import argparse
import itertools
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from socialite.affect import LABELS, scores
from socialite.assets import digest, verify
from socialite.context import REVISIONS
from training.affect import calibrate, development
from training.emotion_states import LAYERS, chunks, read
from training.goemotions import CONSENSUS, DISPUTED, ROOT, disputed, examples
from training.replay import write

VIEWS = {"middle": (26,), "stack": LAYERS, "hidden": LAYERS}
POOLED = ("average", "rectify")
TARGETS = ("hard", "votes", "blend", "expanded")
EXTRA = ("weighted", "ranking", "joint")
EPOCHS = (2, 5, 10)
BATCH = 512
OUTPUT = ROOT / "fits"


def states(split, layers):
    indices = [LAYERS.index(n) for n in layers]
    blocks = [read(path, sha, len(texts))[:, indices, :].reshape(len(texts), -1)
              for path, sha, texts in chunks(split)]
    return np.concatenate(blocks)


def labels():
    hard = examples("train")[2]
    with np.load(verify(ROOT / "ratings.npz", CONSENSUS), allow_pickle=False) as data:
        if not np.array_equal(data["votes"] >= 2, hard):
            raise ValueError("Training labels and rater fractions differ")
        votes = data["votes"] / data["counts"][:, None]
    extra = disputed()[1]
    expanded = np.concatenate([votes, extra])
    # Only the published training comments have a consensus decision to predict.
    present = np.concatenate([hard, np.zeros_like(extra)])
    return dict(hard=hard, votes=votes, blend=(hard + votes) / 2, expanded=expanded,
                auxiliary=np.concatenate([present, expanded], axis=1))


def fit(x, y, dev, view, seed, target="hard", *, checkpoints=None):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    train = mx.array(x)
    targets = mx.array(y.astype(np.float32))
    rows, width = x.shape
    columns = len(LABELS) * (2 if target == "auxiliary" else 1)
    if y.shape != (rows, columns) or dev.shape[1] != width:
        raise ValueError("Mismatched states or training targets")
    if target in EXTRA and (y.dtype != bool or np.any(~y.any(1)) or np.any(y.all(1))):
        raise ValueError("Ranking and weighting require hard labels with both classes in each comment")
    supervision = None
    if target == "auxiliary":
        # Every retained official comment has at least one label with two votes.
        agreed = y[:, :len(LABELS)].any(axis=1)
        if view != "hidden" or agreed.all() or not agreed.any():
            raise ValueError("Joint supervision requires a shared layer and both sets of comments")
        scale = np.ones(y.shape, dtype=np.float32)
        scale[:, :len(LABELS)] = agreed[:, None] / agreed.mean()
        supervision = mx.array(scale)
    positive = None
    if target in ("weighted", "joint"):
        counts = y.sum(0)
        positive = mx.array(np.clip(np.sqrt(counts.max() / (counts + 1)), 1, 50).astype(np.float32))
    # Accumulate in chunks so centering never needs a full second matrix at double precision.
    center = x.mean(axis=0, dtype=np.float64)
    sums = sum(np.square(x[i:i + BATCH] - center).sum(axis=0) for i in range(0, rows, BATCH))
    mean = mx.array(center.astype(np.float32))
    std = mx.array(np.maximum(np.sqrt(sums / rows), 1e-6).astype(np.float32))
    pooled = view in POOLED
    nonlinear = pooled or view == "hidden"
    hidden = 128 if nonlinear else width
    prior = (targets if supervision is None else targets * supervision).mean(axis=0)
    params = {"weight": mx.random.normal((hidden, columns)) * (0.5 / math.sqrt(hidden)),
              "bias": mx.log(prior / (1 - prior))}
    if nonlinear:
        inputs = width // len(LAYERS) if pooled else width
        params.update(hidden=mx.random.normal((inputs, hidden)) / math.sqrt(inputs), offset=mx.zeros((hidden,)))
    drop, drop_hidden = nn.Dropout(0.5), nn.Dropout(0.2)
    rate = 0.0003 if nonlinear else 0.0006
    optimizer = optim.AdamW(learning_rate=rate, weight_decay=0.03)

    def forward(weights, inputs, training):
        z = (inputs.astype(mx.float32) - mean) / std
        if training:
            z = drop(z)
        if nonlinear:
            if pooled:
                z = z.reshape(z.shape[0], len(LAYERS), -1)
                z = z @ weights["hidden"] + weights["offset"]
                z = nn.relu(z).mean(1) if view == "rectify" else nn.relu(z.mean(1))
            else:
                z = nn.silu(z @ weights["hidden"] + weights["offset"])
            if training:
                z = drop_hidden(z)
        return z @ weights["weight"] + weights["bias"]

    def objective(weights, indices):
        logits = forward(weights, train[indices], True)
        truth = targets[indices]
        weight = None if supervision is None else supervision[indices]
        if positive is not None:
            weight = 1 + truth * (positive - 1)
        bce = nn.losses.binary_cross_entropy(logits, truth, weights=weight)
        if target not in ("ranking", "joint"):
            return bce
        # The pair average of exp(negative - positive) factors into two means.
        prob = mx.sigmoid(logits)
        low = ((1 - truth) * mx.exp(prob)).sum(1) / (1 - truth).sum(1)
        high = (truth * mx.exp(-prob)).sum(1) / truth.sum(1)
        return 0.8 * bce + 0.2 * (low * high).mean()

    gradient = mx.value_and_grad(objective)
    if checkpoints is None:
        checkpoints = EPOCHS
    for epoch in range(1, max(checkpoints) + 1):
        order = rng.permutation(rows).astype(np.int32)
        losses = []
        for start in range(0, rows, BATCH):
            # A continuation must not stretch the original ten-epoch schedule.
            fraction = min(1.0, (epoch - 1 + start / rows) / max(EPOCHS))
            optimizer.learning_rate = rate * (0.55 + 0.45 * math.cos(math.pi * fraction))
            indices = order[start:start + BATCH]
            loss, grad = gradient(params, mx.array(indices))
            params = optimizer.apply_gradients(grad, params)
            mx.eval(params, optimizer.state, loss)
            losses.append(loss.item() * len(indices))
        if not np.isfinite(losses).all():
            raise ValueError("Nonfinite training loss")
        if epoch not in checkpoints:
            continue
        head = {k: np.asarray(v) for k, v in params.items()}
        if supervision is not None:
            head["weight"] = head["weight"][:, :len(LABELS)]
            head["bias"] = head["bias"][:len(LABELS)]
        if pooled:
            # Each layer has its own statistics but uses the very same projection.
            head.update(pooling=view, mean=np.asarray(mean), std=np.asarray(std))
        else:
            weight, bias = ("hidden", "offset") if nonlinear else ("weight", "bias")
            head[weight] = head[weight] / np.asarray(std)[:, None]
            head[bias] = head[bias] - np.dot(np.asarray(mean).astype(np.float64), head[weight])
        # Weighted BCE multiplies the optimal odds by the positive class weight.
        correction = mx.log(positive) if positive is not None else 0.0
        if positive is not None:
            head["bias"] = head["bias"] - np.asarray(correction)
        predictions = scores(dev, head)
        # Compare the unfolded and exported CPU calculations. Metal can round the product differently.
        with mx.stream(mx.cpu):
            reference = mx.sigmoid(forward(params, mx.array(dev[:128]), False)[:, :len(LABELS)] - correction)
        np.testing.assert_allclose(predictions[:128], np.asarray(reference), rtol=0, atol=0.0001)
        yield epoch, sum(losses) / rows, head, predictions


def experiment(view, target, seed):
    layers = LAYERS if view in POOLED else VIEWS[view]
    texts, _, gold = examples("dev")
    dev = states("dev", layers)
    x = states("train", layers)
    if target in ("expanded", "auxiliary"):
        x = np.concatenate([x, states("disputed", layers)])
    y = labels()["hard" if target in EXTRA else target]
    folder = OUTPUT / f"{view}-{target}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for epoch, loss, head, values in fit(x, y, dev, view, seed, target):
        summary = development(texts, gold, values)
        path = folder / f"{epoch}.npz"
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / path.name
            np.savez(staged, layers=layers, labels=LABELS, revision=REVISIONS["9B"],
                     thresholds=calibrate(gold, values), **head)
            staged.replace(path)
        row = dict(view=view, target=target, seed=seed, epoch=epoch, training_rows=len(y),
                   loss=loss, **summary, sha256=digest(path))
        results.append(row)
        print(row, flush=True)
    write(folder / "development.json", results)


def selection(stage):
    rows = []
    recipes = list(itertools.product(VIEWS, TARGETS))
    if stage != "select":
        recipes.extend(itertools.product(VIEWS, EXTRA))
    if stage in ("auxiliary", "pooling"):
        recipes.append(("hidden", "auxiliary"))
    if stage == "pooling":
        recipes.extend((view, "votes") for view in POOLED)
    for view, target in recipes:
        folder = OUTPUT / f"{view}-{target}-42"
        trials = json.loads((folder / "development.json").read_text())
        for epoch, result in zip(EPOCHS, trials, strict=True):
            if (result["view"], result["target"], result["seed"], result["epoch"]) != (view, target, 42, epoch):
                raise ValueError(f"Unexpected candidate in {folder}")
            verify(folder / f"{epoch}.npz", result["sha256"])
            rows.append(result)
    best = max(rows, key=lambda r: (r["macro"] + r["mean_ap"], r["micro"]))
    return dict(decoder=REVISIONS["9B"], ratings=CONSENSUS, disputed=DISPUTED, trials=rows, selected=best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "select", "extended", "auxiliary", "pooling"))
    parser.add_argument("--view", choices=(*VIEWS, *POOLED), nargs="+", default=list(VIEWS))
    parser.add_argument("--target", choices=TARGETS + EXTRA + ("auxiliary",), nargs="+", default=TARGETS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.action == "fit":
        if "auxiliary" in args.target and args.view != ["hidden"]:
            parser.error("Use --view hidden for the auxiliary fit")
        if set(args.view).intersection(POOLED) and args.target != ["votes"]:
            parser.error("Use --target votes for both pooling variants")
        for view, target in itertools.product(args.view, args.target):
            experiment(view, target, args.seed)
    else:
        result = selection(args.action)
        print(result["selected"])
        name = "selection" if args.action == "select" else args.action
        write(OUTPUT / f"{name}.json", result)
