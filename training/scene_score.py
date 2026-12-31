"""Compare decisions on complete two-person scenes. An unanswered role is a miss."""

import numpy as np

POSITIVE = {"joy", "pride", "relief", "gratitude", "excitement"}
NEGATIVE = {"anger", "sadness", "fear", "disgust", "embarrassment"}
LABELS = tuple(sorted(POSITIVE | NEGATIVE))
N = len(LABELS)
MISSING = -1


def normalized(value):
    return " ".join(value.casefold().split())


def targets(scenes):
    return np.array([LABELS.index(normalized(s[f"human_gold_{role}"]))
                     for s in scenes for role in "ab"])


def options(scenes):
    masks = []
    for scene in scenes:
        for role in "ab":
            names = {normalized(v) for v in scene[f"options_{role}"].values()}
            if names not in (POSITIVE, NEGATIVE):
                raise ValueError("Expected five options of one polarity")
            masks.append([name in names for name in LABELS])
    return np.array(masks)


def archived(scenes, records):
    """Align decoded answers by the role in the sentence, even if A and B were swapped."""
    keys = [(normalized(s["sentence"]), normalized(s[f"agent_{r}_role"])) for s in scenes for r in "ab"]
    index = {key: i for i, key in enumerate(keys)}
    if len(index) != len(keys):
        raise ValueError("Repeated sentence and person in the reference")
    predictions = np.full(len(keys), MISSING)
    found = set()
    for item in records:
        sentence = normalized(item["sentence"])
        for role in "ab":
            key = sentence, normalized(item[f"agent_{role}_role"])
            if key not in index:
                continue
            if key in found:
                raise ValueError("Ambiguous archived role")
            found.add(key)
            value = item[f"llm_emotion_{role.upper()}"]
            if value:
                predictions[index[key]] = LABELS.index(normalized(value))
    return predictions, len(keys) - len(found)


def macro(hits, total):
    f1 = np.divide(2 * hits, total, out=np.zeros_like(total, dtype=float), where=total > 0)
    return f1.mean(axis=-1)


def measure(gold, prediction):
    if (gold.shape != prediction.shape or gold.ndim != 1 or len(gold) % 2 or not len(gold)
            or (gold < 0).any() or (gold >= N).any() or (prediction < MISSING).any() or (prediction >= N).any()):
        raise ValueError("Expected two reference labels and two decisions per scene")
    matrix = np.zeros((N, N + 1), dtype=int)
    np.add.at(matrix, (gold, prediction), 1)  # The last column holds missing answers (-1).
    answered = matrix[:, :N]
    hits = answered.diagonal()
    actual = matrix.sum(1)
    guessed = answered.sum(0)
    count, correct = int(answered.sum()), int(hits.sum())
    pair = prediction.reshape(-1, 2)
    truth = gold.reshape(-1, 2)
    return dict(correct=correct, answered=count, missing=len(gold) - count, accuracy=correct / len(gold),
                complete=int((truth == pair).all(1).sum()), same_answer=int(((pair[:, 0] == pair[:, 1])
                                                                           & (pair[:, 0] != MISSING)).sum()),
                reversed=int(((truth[:, 0] != truth[:, 1]) & (truth == pair[:, ::-1]).all(1)).sum()),
                macro=float(macro(hits, actual + guessed)), confusion=matrix.tolist(),
                answered_accuracy=correct / count if count else None,
                answered_macro=float(macro(hits, answered.sum(1) + guessed)) if count else None)


def compare(gold, predictions, selected):
    results = {key: measure(gold, prediction) for key, prediction in predictions.items()}
    scenes = len(gold) // 2
    indices = np.random.default_rng(1776).integers(0, scenes, size=(50_000, scenes))
    offsets = np.arange(len(indices))[:, None] * scenes
    counts = np.bincount((indices + offsets).ravel(), minlength=indices.size).reshape(indices.shape)
    expected = gold[:, None] == np.arange(N)
    samples = {}
    for name, pred in predictions.items():
        predicted = pred[:, None] == np.arange(N)
        hits = (expected & predicted).reshape(scenes, 2, N).sum(1)
        total = (expected.astype(int) + predicted).reshape(scenes, 2, N).sum(1)
        samples[name] = macro(counts @ hits, counts @ total)
    gaps = {}
    tail = .025 / (len(results) - 1)
    right = predictions[selected] == gold
    for name, values in samples.items():
        if name == selected:
            continue
        other = predictions[name] == gold
        gap = samples[selected] - values
        gaps[name] = dict(delta=results[selected]["macro"] - results[name]["macro"],
                          wins=int((right & ~other).sum()), losses=int((~right & other).sum()),
                          interval=np.quantile(gap, [.025, .975]).tolist(),
                          simultaneous=np.quantile(gap, [tail, 1 - tail]).tolist())
    return dict(results=results, gaps=gaps)
