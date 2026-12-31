"""Fit the six signal questions jointly, including every pair of positive answers."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json

import numpy as np

from socialite.assets import digest, verify
from training import presence as p
from training.replay import write

SUBSETS = np.array(list(product((False, True), repeat=6)))
LEFT, RIGHT = np.triu_indices(6, 1)
PAIRS = SUBSETS[:, LEFT] & SUBSETS[:, RIGHT]


def ids(labels):
    return labels.astype(int) @ (1 << np.arange(5, -1, -1))


def scores(x, weight, bias, pairs):
    logits = np.einsum("ij,j->i", x, weight).reshape(-1, 6) + bias
    values = np.einsum("ij,kj->ik", logits, SUBSETS) + np.einsum("ij,j->i", PAIRS, pairs)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite set scores")
    return values


def fit(x, labels):
    import torch

    x = x.astype(np.float64)
    mean = x.mean(0)
    scale = np.maximum(x.std(0, ddof=1), 1e-7) * np.sqrt(2 * np.repeat([4096, 1], [4096, 1]))
    z = torch.from_numpy((x - mean) / scale)
    options = torch.tensor(SUBSETS.T, dtype=torch.float64)
    joint = torch.tensor(PAIRS, dtype=torch.float64)
    targets = torch.from_numpy(ids(labels))
    w, b, c = [torch.zeros(n, dtype=torch.float64, requires_grad=True) for n in (len(scale), 6, len(LEFT))]
    opt = torch.optim.LBFGS([w, b, c], max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-13,
                            line_search_fn="strong_wolfe")

    def logits():
        return ((z @ w).reshape(-1, 6) + b) @ options + joint @ c

    def objective():
        opt.zero_grad()
        penalty = (w.square().sum() + b.square().sum() + c.square().sum()) / 2
        loss = torch.nn.functional.cross_entropy(logits(), targets, reduction="sum") + penalty
        loss.backward()
        return loss

    opt.step(objective)
    loss = objective().item()
    residual = max(t.grad.abs().max().item() for t in (w, b, c))
    if not np.isfinite([loss, residual]).all() or residual > 1e-4:
        raise ValueError(f"Joint fit did not converge: {loss}, {residual}")
    weight = w.detach().numpy() / scale
    params = dict(weight=weight, bias=b.detach().numpy() - np.sum(mean * weight), pairs=c.detach().numpy())
    np.testing.assert_allclose(scores(x, **params), logits().detach().numpy(), atol=1e-9, rtol=0)
    return params, dict(loss=loss, residual=residual)


def compare():
    import torch

    torch.set_num_threads(1)
    independent = json.loads((p.ROOT / "selection.json").read_bytes())
    fit_record = json.loads(verify(p.ROOT / "fit.json", independent["fit"]).read_bytes())
    train = p.training()
    x = p.states("train", train)
    if sha256(x.tobytes()).hexdigest() != fit_record["states"]:
        raise ValueError("Training inputs changed")
    truth = np.stack([row[2] for row in train.values()])
    frequency = Counter(ids(truth))
    with np.load(verify(p.ROOT / "weights.npz", fit_record["weights"]), allow_pickle=False) as store:
        factorized = scores(x, store["both"], store["both_bias"], np.zeros(len(LEFT)))
        np.testing.assert_array_equal(SUBSETS[factorized.argmax(1)], p.predict(x)["both"])
    params, check = fit(x, truth)
    output = p.ROOT / "joint.npz"
    np.savez(output, **params)
    panels = {}
    for name, (path, baseline) in p.PANELS.items():
        source = independent["panels"][name]
        rows = p.cases(verify(path, source["split"]))
        features = p.states(name, rows)
        if sha256(features.tobytes()).hexdigest() != source["states"] or digest(baseline) != source["original"]:
            raise ValueError("Development comparison changed")
        gold = np.stack([p.bits(r[2]) for r in rows.values()])
        counts = np.array([frequency[i] for i in ids(gold)])
        masks = {"rare": counts <= 5, "unseen": counts == 0, "shared": gold.reshape(-1, 3, 2).all(2).any(1)}
        prediction = SUBSETS[scores(features, **params).argmax(1)]
        joint = p.measure([r[0] for r in rows.values()], gold, prediction, np.ones(len(rows), bool))
        results = {**source["results"], "joint": joint}
        panels[name] = dict(joint=joint, groups={})
        for group, mask in masks.items():
            matches = {k: int(mask.sum() - mask[v["misses"]].sum()) for k, v in results.items()}
            panels[name]["groups"][group] = dict(total=int(mask.sum()), correct=matches)
        print(name, joint["correct"], joint["both_correct"], joint["extras"], joint["swaps"], panels[name]["groups"])

    def total(method, field):
        count = 0
        for name, panel in panels.items():
            stats = panel["joint"] if method == "joint" else independent["panels"][name]["results"][method]
            if field in panel["groups"]:
                count += panel["groups"][field]["correct"][method]
            elif field in stats["kinds"]:
                count += stats["kinds"][field]["matched"]
            else:
                count += stats[field]
        return count

    checks = {}
    for method in ("both", "original", "raw", "answer"):
        checks[method] = {k: total("joint", k) >= total(method, k) for k in ("correct", "both_correct")}
        if method in ("both", "original"):
            rules = checks[method]
            rules["correct"] = total("joint", "correct") > total(method, "correct")
            rules.update({k: total("joint", k) >= total(method, k) for k in ("want", "need")})
            rules.update({k: total("joint", k) <= total(method, k) for k in ("extras", "swaps")})
    checks["both"].update({k: total("joint", k) >= total("both", k) for k in ("rare", "shared")})
    checks["original"]["both_correct"] = total("joint", "both_correct") > total("original", "both_correct")
    for name, panel in panels.items():
        target = independent["panels"][name]["results"]["original"]["correct"]
        checks["original"][name] = panel["joint"]["correct"] >= target - 1
    write(p.ROOT / "interactions.json", dict(independent=digest(p.ROOT / "selection.json"), weights=digest(output),
          fit=check, coefficients=params["pairs"].tolist(), panels=panels, checks=checks,
          qualifies=all(all(rule.values()) for rule in checks.values())))
    print(check, checks)


if __name__ == "__main__":
    compare()
