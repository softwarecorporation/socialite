"""Distinguish the effect of the owner from its interaction with the type of claim."""

import json
from hashlib import sha256

import numpy as np

from socialite.assets import digest, verify
from training import presence as p, presence_pooling as pooling
from training.replay import write


def components(x):
    cells = x.reshape(len(x), 3, 2, -1)
    overall = cells.mean((1, 2), keepdims=True)
    kind = cells.mean(2, keepdims=True) - overall
    owner = cells.mean(1, keepdims=True) - overall
    other = cells - overall - kind - owner
    return np.concatenate(np.broadcast_arrays(overall, kind, owner, other), axis=-1).reshape(len(x), 6, -1)


def compare(panels, controls):
    def total(name, field):
        rows = (r[name] for r in panels.values())
        return sum(r["kinds"][field]["matched"] if field in r["kinds"] else r[field] for r in rows)

    tests = {}
    for control in controls:
        rules = {k: total("crossed", k) >= total(control, k) for k in ("correct", "both_correct")}
        if control not in ("raw", "answer"):
            rules["correct"] = total("crossed", "correct") > total(control, "correct")
            rules.update({k: total("crossed", k) >= total(control, k) for k in ("want", "need")})
            rules.update({k: total("crossed", k) <= total(control, k) for k in ("extras", "swaps")})
        if control == "original":
            rules["both_correct"] = total("crossed", "both_correct") > total(control, "both_correct")
            rules.update({k: r["crossed"]["correct"] >= r[control]["correct"] - 1 for k, r in panels.items()})
        tests[control] = rules
    return tests


def run():
    import torch

    torch.set_num_threads(1)
    prior = {k: json.loads((p.ROOT / f"{k}.json").read_bytes()) for k in ("selection", "interactions", "pooling")}
    if any(r["qualifies"] for r in prior.values()):
        raise ValueError("A previous approach already qualified")
    for name in ("interactions", "pooling"):
        verify(p.ROOT / "selection.json", prior[name]["independent"])
    record = prior["selection"]
    fit = json.loads(verify(p.ROOT / "fit.json", record["fit"]).read_bytes())
    train = p.training()
    raw = p.states("train", train)
    folds, writers = pooling.folds(train)
    if (fit["specification"] != p.specification() or sha256(raw.tobytes()).hexdigest() != fit["states"]
            or writers != prior["pooling"]["folds"]):
        raise ValueError("Changed training split or features")
    x = components(raw.reshape(-1, 6, 4097).astype(float))
    y = np.stack([r[2] for r in train.values()])
    checks, held, weights = {}, {"shared": prior["pooling"]["held"]["shared"]}, {}
    methods = {"additive": 3, "crossed": 4}
    for name, count in methods.items():
        view = x[:, :, :count * 4097]
        decisions = np.zeros_like(y)
        for i in (0, 1, 2, 3, "all"):
            keep = folds != i if i != "all" else np.ones(len(y), bool)
            z = view[keep].reshape(-1, view.shape[-1])
            w, b, checks[f"{i}/{name}"] = p.fit(z, y[keep], (4096, 1) * count)
            if i == "all":
                weights[name], weights[name + "_bias"] = w, b
            else:
                scores = np.einsum("ijk,k->ij", view[~keep], w) + b
                decisions[~keep] = scores > 0
            print(i, name, checks[f"{i}/{name}"], flush=True)
        held[name] = p.measure([r[0] for r in train.values()], y, decisions, np.ones(len(y), bool))
    path = p.ROOT / "contrasts.npz"
    np.savez(path, **weights)
    panels = {}
    for part, (source, original) in p.PANELS.items():
        reference = record["panels"][part]
        rows = p.cases(verify(source, reference["split"]))
        raw = p.states(part, rows)
        if (sha256(raw.tobytes()).hexdigest() != reference["states"]
                or digest(original) != reference["original"]):
            raise ValueError("Development readings changed")
        x = components(raw.reshape(-1, 6, 4097).astype(float))
        y = np.stack([p.bits(r[2]) for r in rows.values()])
        panels[part] = {k: reference["results"][k] for k in ("original", "raw", "answer")}
        panels[part]["shared"] = reference["results"]["both"]
        for name, count in methods.items():
            scores = np.einsum("ijk,k->ij", x[:, :, :count * 4097], weights[name]) + weights[name + "_bias"]
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite development prediction")
            panels[part][name] = p.measure([r[0] for r in rows.values()], y, scores > 0, np.ones(len(y), bool))
    rules = dict(held=compare({"held": held}, ("shared", "additive")),
                 development=compare(panels, ("shared", "additive", "original", "raw", "answer")))
    qualifies = all(all(r.values()) for test in rules.values() for r in test.values())
    write(p.ROOT / "contrasts.json", dict(prior={k: digest(p.ROOT / f"{k}.json") for k in prior}, fit=checks,
          weights=digest(path), held=held, panels=panels, rules=rules, qualifies=qualifies))
    for group, table in {"held": held, **panels}.items():
        for name, r in table.items():
            print(group, name, *(r[k] for k in ("correct", "both_correct", "extras", "swaps")))
    print(qualifies, rules)


if __name__ == "__main__":
    run()
