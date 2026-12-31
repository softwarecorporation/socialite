"""Ask whether the six questions need different weights for the same clues."""

from hashlib import sha256
import json

import numpy as np

from socialite.assets import digest, verify
from training import presence as p
from training.replay import write

METHODS = ("shared", "separate", "partial")


def folds(keys):
    writers = [k[:-2] for k in keys]
    groups = [sorted(set(writers[i:i + 320])) for i in (0, 320)]
    if not all(len(g) == 8 for g in groups) or len(set(writers)) != 16:
        raise ValueError("Expected two groups of eight sessions")
    assignment = {w: n % 4 for group in groups for n, w in enumerate(group)}
    return np.array([assignment[w] for w in writers]), assignment


def margins(x, weight, bias):
    result = np.einsum("ijk,jk->ij", x, weight) + bias
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite decision score")
    return result


def learn(x, y, method):
    import torch

    if method == "shared":
        w, b, info = p.fit(x.reshape(-1, x.shape[-1]), y, (4096, 1))
        return np.tile(w, (6, 1)), b, info

    mean = x.mean((0, 1))
    scale = x.std((0, 1), ddof=1).clip(min=1e-7) * np.sqrt(2 * np.repeat([4096, 1], [4096, 1]))
    z = torch.from_numpy(((x - mean) / scale).transpose(1, 0, 2).copy())
    gold = torch.from_numpy(y.astype(np.float64))
    n = 7 if method == "partial" else 6
    w = torch.zeros((n, x.shape[-1]), dtype=torch.float64, requires_grad=True)
    b = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=300, tolerance_grad=1e-7,
                            tolerance_change=1e-13, line_search_fn="strong_wolfe")

    def slopes():
        return (w[0] + w[1:]) / 2 ** .5 if method == "partial" else w

    def predict():
        return torch.bmm(z, slopes().unsqueeze(2)).squeeze(2).T + b

    def objective():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(predict(), gold, reduction="sum")
        value = loss + (w.square().sum() + b.square().sum()) / 2
        value.backward()
        return value

    opt.step(objective)
    loss = objective().item()
    residual = max(w.grad.abs().max().item(), b.grad.abs().max().item())
    if not np.isfinite([loss, residual]).all() or residual > 1e-4:
        raise ValueError(f"Question slopes did not converge: {loss}, {residual}")
    weight = slopes().detach().numpy() / scale
    bias = b.detach().numpy() - (weight * mean).sum(1)
    np.testing.assert_allclose(margins(x, weight, bias), predict().detach().numpy(), rtol=0, atol=1e-9)
    return weight, bias, dict(loss=loss, residual=residual)


def compare(panels, development):
    def total(key, field):
        states = [r[key] for r in panels.values()]
        return sum(s["kinds"][field]["matched"] if field in s["kinds"] else s[field] for s in states)

    tests = {}
    for control in ("shared", "separate", "original", "raw", "answer") if development else ("shared", "separate"):
        rules = {k: total("partial", k) >= total(control, k) for k in ("correct", "both_correct")}
        if control in ("shared", "original"):
            rules["correct"] = total("partial", "correct") > total(control, "correct")
            rules.update({k: total("partial", k) >= total(control, k) for k in ("want", "need")})
            rules.update({k: total("partial", k) <= total(control, k) for k in ("extras", "swaps")})
        if control == "original":
            rules["both_correct"] = total("partial", "both_correct") > total(control, "both_correct")
            rules.update({k: r["partial"]["correct"] >= r[control]["correct"] - 1 for k, r in panels.items()})
        tests[control] = rules
    return tests


def run():
    import torch

    torch.set_num_threads(1)
    prior = json.loads((p.ROOT / "selection.json").read_bytes())
    fit = json.loads(verify(p.ROOT / "fit.json", prior["fit"]).read_bytes())
    rows = p.training()
    x = p.states("train", rows)
    if fit["specification"] != p.specification() or sha256(x.tobytes()).hexdigest() != fit["states"]:
        raise ValueError("Changed six-question inputs")
    x = x.reshape(-1, 6, 4097).astype(np.float64)
    y = np.stack([row[2] for row in rows.values()])
    held, groups = folds(rows)
    texts = [r[0] for r in rows.values()]
    if len(set(zip(texts, held))) != len(set(texts)) or np.bincount(held).tolist() != [160] * 4:
        raise ValueError("A reply crossed folds or a session changed size")
    decisions = {k: np.zeros_like(y) for k in METHODS}
    checks, weights = {}, {}
    for i in [0, 1, 2, 3, "all"]:
        full = i == "all"
        keep = np.ones(len(x), bool) if full else held != i
        for name in METHODS:
            w, b, record = learn(x[keep], y[keep], name)
            checks[f"{i}/{name}"] = record
            if full:
                weights[name], weights[name + "_bias"] = w, b
            else:
                decisions[name][~keep] = margins(x[~keep], w, b) > 0
            print(i, name, record, flush=True)
    saves = p.ROOT / "pooling.npz"
    np.savez(saves, **weights)
    scores = {k: p.measure(texts, y, pred, np.ones(len(y), bool)) for k, pred in decisions.items()}
    writers = {}
    for writer in sorted(groups):
        indices = [n for n, k in enumerate(rows) if k[:-2] == writer]
        writers[writer] = {k: int((y[indices] == pred[indices]).all(1).sum()) for k, pred in decisions.items()}
    panels = {}
    for key, (path, baseline) in p.PANELS.items():
        source = prior["panels"][key]
        items = p.cases(verify(path, source["split"]))
        raw = p.states(key, items)
        if sha256(raw.tobytes()).hexdigest() != source["states"] or source["original"] != digest(baseline):
            raise ValueError("Changed development comparison")
        gold = np.stack([p.bits(r[2]) for r in items.values()])
        panels[key] = {k: source["results"][k] for k in ("original", "raw", "answer")}
        for name in METHODS:
            pred = margins(raw.reshape(-1, 6, 4097), weights[name], weights[name + "_bias"]) > 0
            if name == "shared":
                np.testing.assert_array_equal(pred, p.predict(raw)["both"])
            panels[key][name] = p.measure([r[0] for r in items.values()], gold, pred, np.ones(len(gold), bool))
    rules = dict(held=compare({"held": scores}, False), development=compare(panels, True))
    qualifies = all(all(rule.values()) for test in rules.values() for rule in test.values())
    write(p.ROOT / "pooling.json", dict(independent=digest(p.ROOT / "selection.json"), fit=checks,
          weights=digest(saves), folds=groups, held=scores, writers=writers, panels=panels, rules=rules,
          qualifies=qualifies))
    for label, panel in {"held": scores, **panels}.items():
        for name, stats in panel.items():
            print(label, name, *(stats[k] for k in ("correct", "both_correct", "extras", "swaps")))
    print(qualifies, rules)


if __name__ == "__main__":
    run()
