"""Check whether a threshold can recover half the real requirements at seven false positives."""

import json

import numpy as np

from socialite.assets import digest
from training import conditions, necessity, support
from training.replay import write


def ceiling(positive, negative, limit):
    # A tie crossing the budget must stay below the cutoff, including any positives in it.
    highest = np.sort(negative)[::-1][:limit + 1]
    return (positive[:, None] > highest).sum(0)


def order(values, limit=7):
    if values.shape != (432,) or not np.isfinite(values).all():
        raise ValueError("Expected a complete set of held-out margins")
    required, alternative, unresolved = values.reshape(-1, 3).T
    groups = values.reshape(-1, 3, 3)
    beats = required > np.maximum(alternative, unresolved)
    universal = ceiling(required, values.reshape(-1, 3)[:, 1:].ravel(), limit)
    flexible = np.zeros(limit + 1, dtype=int)
    for batch in values.reshape(8, 18, 3):
        frontier = ceiling(batch[:, 0], batch[:, 1:].ravel(), limit)
        flexible = np.array([max(flexible[:i + 1] + frontier[i::-1]) for i in range(limit + 1)])
    return dict(alternative=int((required > alternative).sum()), unresolved=int((required > unresolved).sum()),
                tied_alternative=int((required == alternative).sum()), tied_unresolved=int((required == unresolved).sum()),
                both=int(beats.sum()), all=int((groups[:, :, 0].min(1) > groups[:, :, 1:].max((1, 2))).sum()),
                universal=universal.tolist(), by_session=flexible.tolist())


def scores(rows):
    x = conditions.features([q for row in rows for q in conditions.questions(*row)])
    z = support.features([q for row in rows for q in support.questions(*row)])
    views = {"both": conditions.views(x)["both"], "matched": support.design(x, z, 1, "matched")[0]}
    raw = {"raw": x[:, 1, -3:], "raw_without": x[:, 2, -3:][:, [1, 0, 2]]}
    result = {name: np.zeros((len(rows), 3)) for name in (*views, *necessity.METHODS)}
    design, widths = necessity.inputs(rows)
    for fold, writer in enumerate("ABCDEFGH"):
        held = np.arange(len(rows)) // 54 == fold
        for root, name, key in ((conditions.ROOT, "both", "both_weight"), (support.ROOT, "matched", "matched_1")):
            with np.load(root / f"fold-{writer}.npz", allow_pickle=False) as f:
                bias = f["both_bias" if name == "both" else "matched_1_bias"]
                result[name][held] = np.einsum("ij,jk->ik", views[name][held], f[key]) + bias
        train = design[~held]
        std = np.maximum(train.std(0, ddof=1), 1e-7) * np.sqrt(len(widths) * np.repeat(widths, widths))
        val = (design[held] - train.mean(0)) / std
        with np.load(necessity.ROOT / f"{writer}.npz", allow_pickle=False) as f:
            for name in necessity.METHODS:
                result[name][held] = np.einsum("ij,jk->ik", val, f[name][:-1]) + f[name][-1]
    return raw | result


if __name__ == "__main__":
    rows, labels = conditions.situations(conditions.DATA)
    np.testing.assert_array_equal(labels[:, 1], np.tile(np.arange(3), 144))
    source = necessity.ROOT / "comparison.json"
    prior = json.loads(source.read_bytes())
    if prior["qualified"] or prior["results"]["raw"]["unsupported"] != 7:
        raise ValueError("Unexpected previous study")
    report = {}
    for name, z in scores(rows).items():
        pred = z.argmax(1) if name != "raw_without" else np.array([1, 0, 2])[z[:, [1, 0, 2]].argmax(1)]
        np.testing.assert_array_equal(pred, prior["results"][name]["decisions"])
        report[name] = order(necessity.margin(z))
        v = report[name]
        print(name, v["alternative"], v["unresolved"], v["both"], v["all"], v["universal"][-1], v["by_session"][-1])
    write(necessity.ROOT / "order.json", dict(previous=digest(source), allowed=7, results=report))
