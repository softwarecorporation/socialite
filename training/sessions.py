"""Penalize shifts between writing sessions without passing writer IDs to the reader."""

from collections import defaultdict
from statistics import mean

import numpy as np

from socialite.context import probabilities
from training.data import groups, load, switches
from training.represent import TRAIN

CONDITIONS = ("direct", "shuffled", "sessions")


def memberships(rows):
    files = {r.group: split for split in TRAIN["call"] for r in load(split)}
    authors = np.array([r.group.split("-")[0] for r in rows])
    strata, pools = defaultdict(list), defaultdict(list)
    for unit in groups(rows):
        first = rows[unit[0]]
        kind = len(unit), len({rows[i].text for i in unit})
        source = files[first.group]
        for i in unit:
            strata[source, kind, rows[i].intent == "literal"].append(i)
        count = sum(rows[i].intent == "literal" for i in unit)
        pools[source, kind, count].append(unit)
    # Assign entire scenarios to the original slots. No synthetic writer gains or loses a label.
    rng = np.random.default_rng(907)
    shuffled = authors.copy()
    for pool in pools.values():
        slots = np.asarray(pool)
        shuffled[slots] = authors[rng.permutation(slots)]
    return authors, shuffled, list(strata.values())


def bases(x, rows):
    authors, shuffled, strata = memberships(rows)
    values = x.numpy()
    scale = np.maximum(values.std(0, ddof=1, dtype=np.float64), 1e-7)
    names = np.unique(authors)

    def directions(labels):
        # These contrasts sum to zero, so centering cancels and we need only divide by scale.
        coefficients = (labels == names[:, None]).astype(float)
        coefficients /= coefficients.sum(1, keepdims=True)
        for group in strata:
            coefficients[:, group] -= coefficients[:, group].mean(1, keepdims=True)
        shifts = coefficients.dot(values) / scale
        if not np.isfinite(shifts).all():
            raise ValueError("Invalid session contrasts")
        _, singular, basis = np.linalg.svd(shifts, full_matrices=False)
        return basis[singular > 1e-6 * singular[0]]

    actual, control = directions(authors), directions(shuffled)
    rank = min(len(actual), len(control))
    if rank == 0:
        raise ValueError("No session offsets in this fold")
    return {"direct": None, "shuffled": control[:rank].astype(np.float32), "sessions": actual[:rank].astype(np.float32)}


def penalty(basis):
    if basis is None:
        return None
    import torch

    q = torch.from_numpy(basis)
    return lambda _, w: (99 * 0.6 / 2) * (q @ w).square().sum()


def count(rows, scores):
    if scores.shape != (len(rows), len(CONDITIONS)) or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Expected a probability from all three fits for each training row")
    target = np.array([r.intent != "literal" for r in rows])
    author = np.array([r.group.split("-")[0] for r in rows])
    single = [unit[0] for unit in groups(rows) if len(unit) == 1]
    pairs = switches(rows)
    grids = np.asarray([unit for unit in groups(rows) if len(unit) == 4])
    if (len(single), len(pairs), len(grids)) != (453, 412, 95) or not (target[pairs].sum(1) == 1).all():
        raise ValueError("Unexpected training scenarios")
    # Put the playful side first and count only pairs ordered correctly in every condition.
    a, b = pairs.T
    high, low = np.where(target[a], a, b), np.where(target[a], b, a)
    agreed = (scores[high] > scores[low]).all(1)
    results = {}
    for name, values in zip(CONDITIONS, scores.T, strict=True):
        right = (values > 0.5) == target

        def grouped(units):
            success = right[units].all(1)
            writer = author[units[:, 0]]
            return {str(w): [int(success[writer == w].sum()), int((writer == w).sum())] for w in np.unique(writer)}

        pair, grid = grouped(pairs), grouped(grids)
        score = mean(mean(ok / n for ok, n in item.values()) for item in (pair, grid))
        failed = agreed & ~right[pairs].all(1)
        results[name] = dict(pairs=pair, swaps=grid, score=score, singles=int(right[single].sum()),
                             common_order=int(agreed.sum()), offset_errors=int(failed.sum()))
    direct, control, actual = results.values()
    checks = dict(writer_score=actual["score"] >= max(control["score"], direct["score"]) + 0.02,
                  writer_singles=actual["singles"] >= direct["singles"] - 0.01 * len(single),
                  offset=actual["offset_errors"] < min(direct["offset_errors"], control["offset_errors"]))
    return dict(trials=results, checks=checks)


def heldout(train, rows, dev, validation, loss):
    from training.interactions import training
    from training.readout import fit

    original, folds, first, second, _ = training()
    if original != rows or not np.array_equal(train.numpy(), np.column_stack((first, second))):
        raise ValueError("Mismatched prompt states or assignments")
    del first, second
    scores = np.full((len(rows), len(CONDITIONS)), np.nan)
    diagnostics = []
    for fold in range(3):
        keep = folds != fold
        data = train[keep]
        labels = [r for r, fit_row in zip(rows, keep, strict=True) if fit_row]
        blocks = bases(data, labels)
        actual, control = blocks["sessions"], blocks["shuffled"]
        overlap = np.square(actual.dot(control.T)).sum() / len(actual)
        diagnostics.append(dict(fold=fold, rank=len(actual), overlap=float(overlap)))
        for j, name in enumerate(CONDITIONS):
            params, _, _ = fit("call", data, labels, dev, validation, 42, penalty=penalty(blocks[name]), **loss)
            scores[~keep, j] = probabilities(train[~keep].numpy(), params, "call")[:, 1]
    return dict(**count(rows, scores), folds=diagnostics), scores
