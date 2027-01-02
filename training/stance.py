"""Fit the written-quotation test from the frozen reader’s cached questions."""

import json

import numpy as np

from training import focus, holder, sharing
from training.replay import write

ROOT = holder.ROOT / "stance"
VIEWS = ("candidate", "unpaired", "margins", "states", "ordinary")


def blocks(study, messages, answers):
    record = json.loads((answers / "local.json").read_bytes())
    holder.decisions(study, messages, record)
    two, four = (np.asarray(record[k], dtype=np.float64) for k in ("logits", "roles"))
    margins, _ = sharing.margins(two, four)
    parts = [margins[k][:, None] for k in ("binary", "roles")]
    for key, letters, prompts in holder.inputs(messages):
        saved = focus.state_blocks(f"{study}-{key}", prompts, render=str, answers=letters)
        rows = np.concatenate(list(saved)).reshape(len(messages), 2, -1)
        if not np.array_equal(rows[:, :, 4096:], record[key]):
            raise ValueError(f"Scores changed for {study} {key}")
        parts.append(rows[:, :, :4096].mean(axis=1, dtype=np.float64))
    return parts


def fit(parts, name):
    count = 160 if name == "ordinary" else 320
    if name == "margins":
        parts = parts[:2]
    elif name == "states":
        parts = parts[2:]
    features = []
    for block in parts:
        centered = block - block[:count].mean(axis=0)
        scale = np.sqrt(np.square(centered[:count]).sum() / count)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid training scale")
        features.append(centered / scale)
    x = np.column_stack(features)
    train = x[:count]
    target = np.tile([-.5, -.5, .5, .5], count // 4)
    if name != "unpaired":
        # Within each story: neither, companion alone, writer alone, both.
        stories = train.reshape(-1, 2, 2, train.shape[1])
        change = stories[:, 1] - stories[:, 0]
        same = stories[:, :, 1] - stories[:, :, 0]
        train = np.vstack((train, change.reshape(count // 2, -1), same.reshape(count // 2, -1)))
        target = np.concatenate((target, np.ones(count // 2), np.zeros(count // 2)))
    kernel = np.dot(train, train.T) + np.eye(len(train))
    dual = np.linalg.solve(kernel, target)
    np.testing.assert_allclose(np.dot(kernel, dual), target, atol=1e-9, rtol=0)
    slopes = np.dot(train.T, dual)
    scores = .5 + np.dot(x[320:], slopes)
    if scores.shape != (160,) or not np.isfinite(scores).all():
        raise ValueError("Invalid held-out scores")
    return slopes, scores


def train():
    examples, seen = [], set()
    for study in ("holder", "quoted", "stance"):
        messages = holder.writing(study)
        seen.update(" ".join(text.casefold().split()) for _, text in messages)
        examples.append(blocks(study, messages, holder.BENCH / study / "answers"))
    if len(seen) != 480:
        raise ValueError("Repeated message across training and test")
    parts = [np.concatenate(group) for group in zip(*examples, strict=True)]
    decisions, verification = {}, {}
    for name in VIEWS:
        slopes, scores = fit(parts, name)
        verification[f"slopes_{name}"] = slopes
        verification[f"scores_{name}"] = scores
        decisions[name] = (scores > .5).astype(int).tolist()
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(ROOT / "verify.npz", **verification)
    write(ROOT / "decisions.json", decisions)


if __name__ == "__main__":
    train()
