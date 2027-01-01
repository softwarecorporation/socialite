"""Learn an additive text correction from the decoder's withheld training predictions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from socialite import affect
from socialite.assets import digest, verify
from training.affect import average_precision, calibrate, decisions
from training.continuation import SEEDS
from training.emotion_states import LAYERS
from training.goemotions import ROOT, examples, fingerprint
from training.other_scores import RECORD, source
from training.replay import write
from training.tune_emotions import OUTPUT as FITS, states

OUTPUT = ROOT / "lexical"
PANEL = Path("benchmarks/affect")
ARMS = ("text", "shuffle", "words", "joint")
PIECE = 1 << 63


def features(text):
    words = re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", text.casefold())
    tokens = {"w" + word for word in words}
    tokens.update("b" + a + " " + b for a, b in zip(words, words[1:]))
    for word in words:
        if re.match(r"\w", word):
            padded = " " + word + " "
            for n in (3, 4):
                tokens.update("c" + padded[i:i+n] for i in range(len(padded) - n + 1))
    # Zero is the intercept. The top bit distinguishes fragments from whole tokens.
    keys = {int.from_bytes(sha256(s.encode()).digest()[:8], "big") % (PIECE - 1) + 1
            + (PIECE if s.startswith("c") else 0) for s in tokens}
    if len(keys) != len(tokens):
        raise ValueError("Two features have the same identifier")
    return np.array([0, *sorted(keys)], dtype=np.uint64)


def indices(lines, vocabulary):
    lengths = np.array([len(row) for row in lines])
    n = len(vocabulary)
    keys = np.concatenate(lines)
    column = np.searchsorted(vocabulary, keys)
    keep = vocabulary[column.clip(max=n-1)] == keys
    counts = np.add.reduceat(keep, np.r_[0, lengths.cumsum()[:-1]], dtype=np.int64)
    if np.any(counts == 0):
        raise ValueError("Missing intercept")
    return column[keep], np.r_[0, counts.cumsum()]


def log_odds(p):
    p = p.astype(np.float64).clip(1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def apply(lines, vocabulary, weight, base):
    column, offsets = indices(lines, vocabulary)
    adjustment = np.add.reduceat(weight[column], offsets[:-1], axis=0)
    return np.exp(-np.logaddexp(0, -log_odds(base) - adjustment))


def fit(lines, vocabulary, offset, labels):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits, embedding_bag

    col, offsets = indices(lines, vocabulary)
    rows = np.repeat(np.arange(len(lines)), np.diff(offsets))
    inverse = torch.from_numpy(rows[np.argsort(col, kind="stable")])
    ends = torch.from_numpy(np.r_[0, np.bincount(col, minlength=len(vocabulary)).cumsum()])
    col, offsets = torch.from_numpy(col), torch.from_numpy(offsets)
    offset = torch.from_numpy(offset)
    labels = torch.from_numpy(labels.astype(np.float64))
    factor = torch.from_numpy(np.where(vocabulary >= PIECE, 1/3, 1.0))[:, None]

    def transpose(values):
        return embedding_bag(inverse, values, ends, mode="sum", include_last_offset=True)

    # Rescale coordinates by the initial diagonal curvature, not the loss or the penalty.
    p = offset.sigmoid()
    scale = (2 + factor.square() * transpose(p * (1 - p))).rsqrt()
    variable = torch.zeros_like(scale, requires_grad=True)
    optimizer = torch.optim.LBFGS([variable], max_iter=380, history_size=12, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-8, tolerance_change=1e-12)

    @torch.no_grad()
    def objective():
        w = variable * scale
        logits = offset + embedding_bag(col, w * factor, offsets, mode="sum", include_last_offset=True)
        variable.grad = (factor * transpose(logits.sigmoid() - labels) + 2 * w) * scale
        return binary_cross_entropy_with_logits(logits, labels, reduction="sum") + w.square().sum()

    for _ in range(4):
        before = optimizer.state[variable].get("n_iter", 0)
        optimizer.step(objective)
        loss = float(objective())
        residual = float((variable.grad / scale).abs().max())
        state = optimizer.state[variable]
        print("Iterations", state["n_iter"], "evaluations", state["func_evals"], loss, residual, flush=True)
        if residual <= .001 or state["n_iter"] <= before + 1 or not np.isfinite(loss):
            break
    if not np.isfinite(loss) or not residual <= .001:
        raise ValueError(f"Unfinished lexical fit: loss {loss}, gradient {residual}")
    return (variable.detach() * scale * factor).numpy(), dict(loss=loss, gradient=residual)


def evaluate(texts, truth, scores):
    group = np.array([int.from_bytes(fingerprint(t)[:4], "big") % 5 for t in texts])
    prediction = np.empty_like(truth)
    for i in range(5):
        keep = group != i
        prediction[~keep] = scores[~keep] >= calibrate(truth[keep], scores[keep])
    stats = decisions(truth, prediction)
    mixed = truth.sum(1) > 1
    return {k: stats[k] for k in ("macro", "micro", "exact")} | dict(
        mean_ap=float(np.mean(average_precision(truth, scores))),
        mixed_exact=int((truth[mixed] == prediction[mixed]).all(1).sum()))


def original(seed, dev, texts, truth):
    if seed == 42:
        report = json.loads((PANEL / "selection.json").read_bytes())["selected"]
    else:
        report = json.loads((PANEL / f"repeats/{seed}.json").read_bytes())[-1]
    path = verify(FITS / f"stack-ranking-{seed}/10.npz", report["sha256"])
    with np.load(path, allow_pickle=False) as head:
        scores = affect.scores(dev, head)
    result = evaluate(texts, truth, scores)
    if any(result[k] != report[k] for k in ("macro", "micro", "exact", "mean_ap")):
        raise ValueError("Base fit did not replay")
    return scores, result, report["sha256"]


def experiment(seeds, arms):
    import torch
    torch.set_num_threads(1)
    texts, _, labels = examples("train")
    lines = [features(t) for t in texts]
    keys, count = np.unique(np.concatenate(lines), return_counts=True)
    keys = keys[count >= 10]
    print("Training vocabulary:", len(keys), "including", int((keys >= PIECE).sum()), "pieces", flush=True)
    inputs = dict(protocol=digest(Path(__file__).with_suffix(".md")), continuation=digest(RECORD),
                  vocabulary=sha256(keys.tobytes()).hexdigest())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        _, scores, y = source(seed)
        np.testing.assert_array_equal(y, labels)
        for arm in arms:
            if arm == "text" and seed != 42:
                continue
            path = OUTPUT / f"{seed}-{arm}.npz"
            vocab = keys[keys < PIECE] if arm == "words" else keys
            p = np.broadcast_to(y.mean(0), y.shape) if arm == "text" else scores
            order = np.random.default_rng(seed).permutation(len(y)) if arm == "shuffle" else np.arange(len(y))
            print("Fitting", seed, arm, len(vocab), flush=True)
            w, status = fit(lines, vocab, log_odds(p[order]), y[order])
            with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
                staged = Path(tmp) / path.name
                np.savez(staged, vocabulary=vocab, weight=w)
                staged.replace(path)
            print(status, flush=True)
            write(path.with_suffix(".json"), dict(inputs=inputs, seed=seed, arm=arm, features=len(vocab),
                                                sha256=digest(path), **status))


def compare():
    _, _, train = examples("train")
    texts, _, truth = examples("dev")
    dev = states("dev", LAYERS)
    lines = [features(t) for t in texts]
    protocol = digest(Path(__file__).with_suffix(".md"))
    runs = []
    for seed in SEEDS:
        scores, base, sha = original(seed, dev, texts, truth)
        results = dict(original=base)
        fits = {}
        for arm in ARMS:
            run = 42 if arm == "text" else seed
            path = OUTPUT / f"{run}-{arm}.npz"
            fit = json.loads(path.with_suffix(".json").read_bytes())
            if (fit["seed"] != run or fit["arm"] != arm or fit["inputs"]["protocol"] != protocol
                    or fit["inputs"]["continuation"] != digest(RECORD) or not fit["gradient"] <= .001):
                raise ValueError("Lexical fit does not match this protocol")
            p = np.broadcast_to(train.mean(0), scores.shape) if arm == "text" else scores
            with np.load(verify(path, fit["sha256"]), allow_pickle=False) as head:
                values = apply(lines, head["vocabulary"], head["weight"], p)
            results[arm] = evaluate(texts, truth, values)
            fits[arm] = fit
        runs.append(dict(seed=seed, base=sha, fits=fits, results=results))
        print(seed, results)
    changes = {a: {k: float(np.mean([r["results"]["joint"][k] - r["results"][a][k] for r in runs]))
                   for k in base} for a in results if a != "joint"}
    measures = ("macro", "mean_ap")
    original_gain = changes["original"]
    qualified = (all(r["results"]["joint"][k] > r["results"][a][k]
                     for r in runs for k in measures for a in ("original", "shuffle"))
                 and all(original_gain[k] >= .005 for k in measures)
                 and original_gain["micro"] >= 0 and original_gain["mixed_exact"] >= 0)
    write(OUTPUT / "comparison.json", dict(rows=len(texts), mixed=int((truth.sum(1) > 1).sum()),
                                           runs=runs, changes=changes, qualified=qualified))
    print("Gains", changes, "qualified", qualified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "compare"))
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    if args.action == "fit":
        experiment(args.seeds, args.arms)
    else:
        compare()
