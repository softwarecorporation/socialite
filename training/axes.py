"""Extract the history and reply contrasts in the training grids, without their labels."""

import numpy as np

from training.data import groups, load
from training.represent import DEV

CONDITIONS = ("direct", "shuffled", "separate")


def project(states, rows, *, shuffled):
    indices = [g for g in groups(rows) if len(g) == 4]
    if len(indices) != 95 or [rows[i] for g in indices for i in g] != load("contrast/crosscalls"):
        raise ValueError("Expected all 95 training swaps in their original order")
    grids = states[indices].astype(np.float64)
    a, b, c, d = grids.transpose(1, 0, 2)
    history = (a - b) + (c - d)
    reply = (a - c) + (b - d)
    if shuffled:
        swap = np.random.default_rng(907).permutation(len(indices))[:47]
        history[swap], reply[swap] = reply[swap], history[swap]

    def axes(differences):
        lengths = np.linalg.norm(differences, axis=1, keepdims=True)
        if not np.all(lengths > 0):
            raise ValueError("Missing variation within a training swap")
        _, s, vt = np.linalg.svd(differences / lengths, full_matrices=False)
        if len(s) < 32 or s[31] <= 1e-6 * s[0]:
            raise ValueError("Fewer than 32 independent directions")
        basis = vt[:32]
        # Choose the sign consistently even if the SVD flips individual vectors.
        pivot = basis[np.arange(len(basis)), np.abs(basis).argmax(1)]
        return (basis * np.sign(pivot[:, None])).astype(np.float32)

    center = grids.mean(axis=(0, 1)).astype(np.float32)
    return center, np.vstack((axes(history), axes(reply)))


def expand(states, projection):
    center, basis = projection
    coordinates = np.einsum("nd,kd->nk", states - center, basis, dtype=np.float64)
    history, reply = np.split(coordinates, 2, axis=1)
    products = history[:, :, None] * reply[:, None, :]
    return np.column_stack((states, products.reshape(len(states), -1).astype(np.float32)))


def compare(predictions, trials, checks):
    validation = [r for name in DEV["call"] for r in load(name)]
    screen = load("matched/dev")
    grids = [g for g in groups(validation) if len(g) == 4]
    if len(grids) != 40:
        raise ValueError("Expected 40 development swaps")
    labels = np.array([int(r.intent != "literal") for r in validation])
    extra = np.array([int(r.intent != "literal") for r in screen])

    def loss(values, truth):
        return float(-np.log(values[np.arange(len(truth)), truth]).mean())

    counts = {}
    for name in CONDITIONS:
        for size in ("full", "reduced"):
            prefix = "" if size == "full" else "reduced-"
            stats = []
            for seed in (42, 43, 44):
                key = f"{name}-{seed}-{prefix}"
                dev = predictions[key + "dev"]
                right = dev.argmax(axis=1) == labels
                stats.append(dict(seed=seed, swaps=int(right[grids].all(1).sum()), dev_loss=loss(dev, labels),
                                  screen_loss=loss(predictions[key + "screen"], extra)))
            counts[f"{name}-{size}"] = stats
    checks["shuffled"] = trials[2]["mean"] > trials[1]["mean"]
    for size in ("full", "reduced"):
        def total(name, key):
            return sum(stat[key] for stat in counts[f"{name}-{size}"])

        best_control = max(total(s, "swaps") for s in CONDITIONS[:2])
        checks[size + "_swaps"] = total("separate", "swaps") >= best_control + (9 if size == "full" else 1)
        for metric in ("dev_loss", "screen_loss"):
            checks[f"{size}_{metric}"] = total("separate", metric) <= total("direct", metric)
    return counts
