import numpy as np


def measure(texts, gold, predictions, valid):
    """Score exact sets, with speaker then other for each of emotion, want, need."""
    texts = np.asarray(texts, dtype=object)
    if texts.ndim != 1 or not all(isinstance(text, str) for text in texts):
        raise ValueError("texts must be a sequence of final strings")
    n = len(texts)
    for name, array, shape in (
        ("gold", gold, (n, 6)),
        ("predictions", predictions, (n, 6)),
        ("valid", valid, (n,)),
    ):
        if type(array) is not np.ndarray or array.dtype != np.bool_ or array.shape != shape:
            raise ValueError(f"{name} must be a boolean NumPy array of shape {shape}")
    if predictions[~valid].any():
        raise ValueError("invalid rows cannot have positive predictions")

    groups = {}
    for i, text in enumerate(texts):
        rows = groups.setdefault(text, [])
        if len(rows) == 2:
            raise ValueError("a final text may occur at most twice")
        rows.append(i)
    pairs = [rows for rows in groups.values() if len(rows) == 2]

    correct = valid & (gold == predictions).all(axis=1)
    size = gold.sum(axis=1)
    empty = size == 0
    multiple = size > 1
    expected = gold.reshape(n, 3, 2)
    predicted = predictions.reshape(n, 3, 2)
    swaps = (expected.sum(axis=2) == 1) & (predicted == expected[:, :, ::-1]).all(axis=2)
    count = np.count_nonzero

    def totals(ref, pred):
        return {"matched": count(ref & pred), "expected": count(ref), "predicted": count(pred)}

    return {
        "rows": n,
        "correct": count(correct),
        "pairs": len(pairs),
        "both_correct": sum(bool(correct[i] and correct[j]) for i, j in pairs),
        "empty": count(empty),
        "empty_correct": count(empty & correct),
        "multiple": count(multiple),
        "multiple_correct": count(multiple & correct),
        "abstained": count(~valid),
        "extras": count(predictions & ~gold),
        "missed": count(gold & ~predictions),
        "swaps": count(swaps),
        "kinds": {
            kind: totals(expected[:, i], predicted[:, i])
            for i, kind in enumerate(("emotion", "want", "need"))
        },
        "roles": {
            role: totals(expected[:, :, i], predicted[:, :, i])
            for i, role in enumerate(("speaker", "other"))
        },
        "misses": np.flatnonzero(~correct).tolist(),
    }
