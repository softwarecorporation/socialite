"""Predict the writer's clearest feeling from one question and one decoder pass."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np

from socialite import query, writer
from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder, REVISIONS
from socialite.writer import ANSWERS, question
from training import choice_fusion, eight
from training.goemotions import ROOT, examples, fingerprint
from training.replay import write

OUTPUT = ROOT / "focus"
WEIGHTS = OUTPUT / "weights.npz"
N = len(ANSWERS)
CORRECTIONS = {"output": (N,), "hidden": (4096,), "joint": (4096, N)}


def training():
    texts, _, labels = examples("train")
    keys = [fingerprint(text) for text in texts]
    counts = Counter(keys)
    eligible = labels.sum(1) == 1
    indices = []
    for column in choice_fusion.COLUMNS:
        ids = [i for i in np.flatnonzero(eligible & labels[:, column]) if counts[keys[i]] == 1]
        ids.sort(key=lambda i: sha256(b"socialite-focus:" + keys[i]).digest())
        if len(ids) < 128:
            raise ValueError("Too few distinct training comments")
        indices.extend(ids[:128])
    return [texts[i] for i in indices], labels[indices][:, choice_fusion.COLUMNS].argmax(1)


def validation():
    texts, keep, labels, _, _ = choice_fusion.panel("dev")
    if len(labels) != 2312:
        raise ValueError("The validation set changed")
    return [s for s, use in zip(texts, keep, strict=True) if use], labels


def state_blocks(split, texts, encoder=None, *, render=question, answers=ANSWERS, max_tokens=512):
    """Only keep prompt digests and features locally. A partial shard is never a checkpoint."""
    directory = OUTPUT / split
    if encoder is not None:
        directory.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(texts), 64):
        prompts = [render(t) for t in texts[start:start + 64]]
        source = json.dumps([REVISIONS["9B"], query.LAYER, answers, prompts])
        signature = sha256(source.encode()).hexdigest()
        path = directory / f"{start:04}.npz"
        if not path.exists() and encoder is not None:
            values = [np.concatenate(query.features(encoder, prompt, answers, check=i == 0, max_tokens=max_tokens))
                      for i, prompt in enumerate(prompts)]
            matrix = np.stack(values)
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                staged = Path(tmp) / path.name
                np.savez(staged, signature=signature, x=matrix, checksum=sha256(matrix.tobytes()).hexdigest())
                staged.replace(path)
            print(split, start + len(values), "of", len(texts), flush=True)
        with np.load(path, allow_pickle=False) as data:
            x = data["x"]
            if (str(data["signature"]) != signature or x.shape != (len(prompts), 4096 + len(answers))
                    or x.dtype != np.float32 or not np.isfinite(x).all()
                    or str(data["checksum"]) != sha256(x.tobytes()).hexdigest()):
                raise ValueError(f"Invalid question checkpoint: {path}")
        yield x


def states(split, texts, encoder=None):
    return np.concatenate(list(state_blocks(split, texts, encoder)), dtype=np.float64)


def fit(x, labels, base, widths):
    import torch
    from torch.nn import functional as F

    # Equalize groups before regularizing, so 4,096 coordinates do not swamp eight logits.
    mean = x.mean(0)
    scale = np.maximum(x.std(0, ddof=1), 1e-7) * np.sqrt(np.repeat(widths, widths) * len(widths))
    z = torch.from_numpy((x - mean) / scale)
    offset = torch.from_numpy(base)
    y = torch.from_numpy(labels)
    w = torch.zeros(z.shape[1], N, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(N, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=300, tolerance_grad=1e-7, tolerance_change=1e-13,
                                  line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        loss = F.cross_entropy(offset + z @ w + b, y, reduction="sum") + (w.square().sum() + b.square().sum()) / 2
        loss.backward()
        return loss

    optimizer.step(objective)
    loss = objective().item()
    residual = max(w.grad.abs().max().item(), b.grad.abs().max().item())
    if not np.isfinite([loss, residual]).all() or residual > 1e-4:
        raise ValueError(f"Question fit did not converge: {loss}, {residual}")
    weight = w.detach().numpy() / scale[:, None]
    bias = b.detach().numpy() - np.dot(mean, weight)
    np.testing.assert_allclose(np.dot(x, weight) + bias, (z @ w + b).detach().numpy(), rtol=0, atol=1e-9)
    return weight, bias, dict(loss=loss, residual=residual)


def views(x):
    logits = x[:, -N:]
    centered = logits - logits.mean(1, keepdims=True)
    return dict(output=centered, hidden=x[:, :-N], joint=np.column_stack([x[:, :-N], centered]))


def learn():
    import torch

    torch.set_num_threads(1)
    texts, labels = training()
    x = states("train", texts)
    logits = x[:, -N:]
    calibration = choice_fusion.optimize(logits[:, :, None], labels, True)
    slope, = calibration["slopes"]
    if slope <= 0:
        raise ValueError("Unexpected calibration direction")
    base = logits * slope + calibration["bias"]
    weights, checks = {}, {}
    for name, values in views(x).items():
        w, b, details = fit(values, labels, base, CORRECTIONS[name])
        weights[name], weights[name + "_bias"] = w, b
        checks[name] = details
    np.savez(WEIGHTS, **weights)
    write(OUTPUT / "fit.json", dict(revision=REVISIONS["9B"], layer=query.LAYER, question=question("…"),
                                    labels=list(eight.CHOICES), rows=len(x), counts=np.bincount(labels).tolist(),
                                    states=sha256(x.astype("<f4").tobytes()).hexdigest(),
                                    calibration=calibration, checks=checks, weights=digest(WEIGHTS)))
    print(checks, flush=True)


def predict(x):
    record = json.loads((OUTPUT / "fit.json").read_bytes())
    if (record["revision"] != REVISIONS["9B"] or record["layer"] != query.LAYER
            or record["question"] != question("…") or record["labels"] != list(eight.CHOICES)):
        raise ValueError("Mismatched question reader")
    logits = x[:, -N:]
    values = record["calibration"]
    base = logits * values["slopes"][0] + values["bias"]
    scores = dict(names=logits, calibrated=base)
    with np.load(verify(WEIGHTS, record["weights"]), allow_pickle=False) as weights:
        for name, features in views(x).items():
            scores[name] = base + np.einsum("ij,jk->ik", features, weights[name]) + weights[name + "_bias"]
    if any(a.shape != (len(x), N) or not np.isfinite(a).all() for a in scores.values()):
        raise ValueError("Incomplete scores")
    return {k: a.argmax(1) for k, a in scores.items()}


def export():
    record = json.loads((OUTPUT / "fit.json").read_bytes())
    calibration = record["calibration"]
    with np.load(verify(WEIGHTS, record["weights"]), allow_pickle=False) as data:
        w, b = data["joint"], data["joint_bias"]
    # Fold centering and the calibrated starting scores into the same affine map.
    w[-N:] -= w[-N:].mean(axis=0)
    w[-N:] += np.eye(N) * calibration["slopes"][0]
    b += calibration["bias"]
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        path = Path(tmp) / "writer.npz"
        np.savez(path, weight=w, bias=b, revision=record["revision"], labels=record["labels"],
                 question=record["question"], layer=record["layer"])
        head = writer.load(path, REVISIONS["9B"])
        for split, source in (("train", training), ("dev", validation)):
            features = states(split, source()[0])
            np.testing.assert_array_equal(writer.scores(features, head).argmax(1), predict(features)["joint"])
        print(path.name, w.size + b.size, "parameters", path.stat().st_size, "bytes", digest(path))
        path.replace(OUTPUT / path.name)


def development():
    texts, labels = validation()
    x = states("dev", texts)
    answers = predict(x)
    results = {k: choice_fusion.measure(labels, a) for k, a in answers.items()}
    source = Path("benchmarks/affect/choice-fusion/selection.json")
    old = json.loads(source.read_bytes())
    if old["rows"] != len(x) or old["labels"] != list(eight.CHOICES):
        raise ValueError("Different validation comparison")
    for name in ("socialite", "qwen", "balanced-socialite", "balanced-qwen", "combined"):
        results[name] = old["results"][name]
    for k, row in results.items():
        matrix = np.array(row["confusion"])
        if not np.array_equal(matrix.sum(1), np.bincount(labels)):
            raise ValueError("Different label counts")
        row["macro"] = float(np.mean(2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))))
        print(k, row["correct"], row["macro"], row["balanced"])
    write(OUTPUT / "development.json", dict(rows=len(x), previous=digest(source), fit=digest(OUTPUT / "fit.json"),
                                            states=sha256(x.astype("<f4").tobytes()).hexdigest(), results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "fit", "compare", "export"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.action == "extract":
        encoder = Encoder(args.directory, "9B")
        for split, inputs in (("train", training), ("dev", validation)):
            states(split, inputs()[0], encoder)
    elif args.action == "fit":
        learn()
    elif args.action == "export":
        export()
    else:
        development()
