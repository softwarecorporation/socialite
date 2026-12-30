"""Fit and calibrate two linear decisions on the same frozen text decoder."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from socialite import INTENTS
from socialite.assets import CACHE, digest
from socialite.context import FILES, REVISIONS, decisions, probabilities, views
from training.data import groups, load, switches
from training.represent import DEV, RANKING, STATES, TRAIN, input_digests, inputs, read_states, state_path


def matrix(directory, size, form, layers, splits):
    blocks, rows = [], []
    for split in splits:
        features = []
        for name, selected in views(form, layers):
            part, _, signature = inputs(split, size, name)
            features.extend(read_states(state_path(directory, size, name, n, split), signature, n) for n in selected)
        if any(len(block) != len(part) for block in features):
            raise ValueError(f"Incomplete features for {split}")
        blocks.append(np.concatenate(features, axis=1))
        rows.extend(part)
    return torch.from_numpy(np.concatenate(blocks)), rows


def comparisons(directory, size, form, layers):
    result = {}
    for split, intent in RANKING.items():
        values, _ = matrix(directory, size, form, layers, [split])
        result[intent] = values[::2] - values[1::2]
    return result


def targets(rows, task):
    if task == "intent":
        return torch.tensor([r.label for r in rows])
    if any(r.intent not in ("literal", "joke", "sarcasm") for r in rows):
        raise ValueError("Binary supervision requires explicit serious or playful examples")
    return torch.tensor([int(r.intent != "literal") for r in rows])


def fit(task, train, rows, dev, dev_rows, seed, *, regularization, dropout, balance, joint, cross,
        ranking=0, relative=None, interaction=0, penalty=None, caption_share=None):
    torch.manual_seed(seed)
    y = targets(rows, task)
    pairs = torch.from_numpy(switches(rows))
    pairs = pairs[y[pairs[:, 0]] != y[pairs[:, 1]]]
    pair_labels = y[pairs]
    classes = len(INTENTS) if task == "intent" else 2
    frequency = y.bincount().float()
    weights = (frequency.mean() / frequency[y]).pow(balance)
    weights /= weights.mean()
    mean = train.mean(0)
    std = train.std(0).clamp_min(1e-7)
    x = (train - mean) / std
    differences = []
    if interaction:
        grids = torch.tensor([g for g in groups(rows) if len(g) == 4])
        if task != "call" or not len(grids) or not (y[grids].sum(1) == 2).all():
            raise ValueError("The interaction loss needs balanced two-by-two calls")
        # A history-only or reply-only feature cancels in this signed contrast.
        contrasts = (x[grids] * (2 * y[grids] - 1).unsqueeze(2)).mean(1)
    if ranking:
        if not relative:
            raise ValueError("Ranking needs supplementary comparisons")
        # Two sources can both supervise the playful column. Each gets equal weight.
        for name, delta in relative.items():
            column = INTENTS.index(name) if task == "intent" else 1
            differences.append((column, delta / std))
    # L-BFGS reevaluates each step. Reuse the same corrupted copy for the whole fit.
    noisy = F.dropout(x, p=dropout)
    w = torch.zeros(x.shape[1], classes, requires_grad=True)
    b = torch.zeros(classes, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=65, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        logits = x @ w + b
        clean = F.cross_entropy(logits, y, reduction="none")
        if dropout:
            corrupted = F.cross_entropy(noisy @ w + b, y, reduction="none")
            clean = (clean + corrupted) / 2
        loss = (weights * clean).mean() + regularization * w.square().sum() / 2
        if caption_share is not None:
            # Split the L2 budget, not the prediction, between two equally wide representations.
            direct, caption = w.chunk(2, dim=0)
            a = caption_share
            loss = loss + (regularization / 2) * (
                (a / (1 - a)) * direct.square().sum() + ((1 - a) / a) * caption.square().sum())
        # Each row should prefer its own label to the other reading of exactly the same words.
        gaps = 1 + logits[pairs, pair_labels.flip(1)] - logits[pairs, pair_labels]
        if joint:
            loss = loss + joint * torch.logsumexp(F.pad(gaps, (1, 0)), dim=1).mean()
        if cross:
            loss = loss + cross * F.softplus(gaps.sum(1)).mean()
        if interaction:
            loss = loss + interaction * F.softplus(1 - contrasts @ (w[:, 1] - w[:, 0])).mean()
        if penalty is not None:
            loss = loss + penalty(logits, w)
        for column, delta in differences:
            # Rank one centered logit. A non-sarcastic turn is not necessarily literal.
            margin = delta @ (w[:, column] - w.mean(1))
            loss = loss + ranking * F.softplus(1 - margin).mean() / len(differences)
        loss.backward()
        return loss

    optimizer.step(objective)
    truth = targets(dev_rows, task)
    with torch.no_grad():
        logits = (dev - mean) / std @ w + b
        temperatures = torch.logspace(-1, 1, 161)
        trials = logits[None, :, :] / temperatures[:, None, None]
        losses = F.cross_entropy(trials.transpose(1, 2), truth.expand(len(trials), -1), reduction="none")
        temperature = temperatures[losses.mean(1).argmin()]
        # Fold standardization and calibration into the affine layer for inference.
        matrix = w / (std[:, None] * temperature)
        params = {f"{task}_weight": matrix.numpy(), f"{task}_bias": (b / temperature - mean @ matrix).numpy()}
        published = probabilities(dev.numpy(), params, task)
        np.testing.assert_allclose(published, (logits / temperature).softmax(1).numpy(), atol=2e-5, rtol=1e-5)
    return params, float(temperature), published


def summarize(task, rows, probs):
    truth = targets(rows, task).numpy()
    top = probs.argmax(1)
    prediction = decisions(probs) if task == "intent" else top
    right = prediction == truth
    pairs = switches(rows)
    grids = [g for g in groups(rows) if len(g) == 4]
    result = {
        "rows": len(rows), "correct": int(right.sum()), "head_top1": int((top == truth).sum()),
        "log_loss": float(-np.log(probs[np.arange(len(rows)), truth]).mean()),
        "switch_pairs": len(pairs), "switch_both": int(right[pairs].all(1).sum()),
        "crossed_scenarios": len(grids), "crossed_all_four": int(right[grids].all(1).sum()) if grids else 0,
    }
    if task == "intent":
        result.update(unknown=int((prediction < 0).sum()), false_literal=int(((prediction == 0) & (truth != 0)).sum()))
    else:
        result.update(jokes_caught=int(right[truth == 1].sum()), serious_correct=int(right[truth == 0].sum()))
    return result


def development(task, scores, temperature):
    result = {"temperature": temperature}
    offset = 0
    for split in DEV[task]:
        part = load(split)
        result[split] = summarize(task, part, scores[offset:offset + len(part)])
        offset += len(part)
    if offset != len(scores):
        raise ValueError("Unexpected number of calibration decisions")
    return result


def train(plan, directory, out, seeds):
    torch.set_num_threads(2)
    size = plan["size"]
    sources = input_digests()
    weights = {seed: {"size": size} for seed in seeds}
    runs = {seed: {"seed": seed} for seed in seeds}
    fingerprints = {}
    for task in ("intent", "call"):
        spec = plan[task]
        form, layers = spec["form"], spec["layers"]
        train, rows = matrix(directory, size, form, layers, TRAIN[task])
        dev, validation = matrix(directory, size, form, layers, DEV[task])
        relative = comparisons(directory, size, form, layers) if spec["loss"].get("ranking") else {}
        fingerprints[task] = {key: hashlib.sha256(x.numpy().astype("<f4", copy=False)).hexdigest()
                              for key, x in (("train", train), ("dev", dev), *relative.items())}
        for seed in seeds:
            params, temperature, scores = fit(task, train, rows, dev, validation, seed, relative=relative, **spec["loss"])
            weights[seed].update(params, **{f"{task}_form": form, f"{task}_layers": layers})
            stats = development(task, scores, temperature)
            runs[seed][task] = stats
            print(task, seed, json.dumps(stats), flush=True)
        del train, dev, relative
    out.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        path = out / f"context-{seed}.npz"
        np.savez(path, **weights[seed])
        runs[seed]["reader_sha256"] = digest(path)
    if sources != input_digests():
        raise ValueError("Benchmark files changed during fitting")
    record = {"recipe": plan, "revision": REVISIONS[size], "upstream_sha256": FILES[size],
              "inputs_sha256": sources, "state_sha256": fingerprints, "fits": list(runs.values())}
    (out / "fit.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--states", type=Path, default=STATES)
    parser.add_argument("--out", type=Path, default=CACHE / "fitted")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()
    train(json.loads(args.recipe.read_text()), args.states, args.out, args.seeds)
