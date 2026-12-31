"""Independent emotion labels for the language of one English comment."""

import json
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("emotions.npz")
MAX_TOKENS = 1024
LABELS = (
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear", "gratitude",
    "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness",
    "surprise", "neutral",
)
# Google's GoEmotions ekman_mapping.json, excluding neutral.
GROUPS = {
    "anger": ("anger", "annoyance", "disapproval"),
    "disgust": ("disgust",),
    "fear": ("fear", "nervousness"),
    "joy": ("joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism", "relief", "pride",
            "admiration", "desire", "caring"),
    "sadness": ("sadness", "disappointment", "embarrassment", "grief", "remorse"),
    "surprise": ("surprise", "realization", "confusion", "curiosity"),
}
# Fitted on GoEmotions development by training.group_cutoffs. BRIGHTER English omits disgust.
BROAD_CUTOFFS = {
    "anger": 0.11534692347049713, "fear": 0.02131341490894556, "joy": 0.3096630573272705,
    "sadness": 0.07777558639645576, "surprise": 0.11713063344359398,
}


def broad_emotions(scores):
    """Apply the experimental five-group rule to the original comment scores."""
    return [name for name, cutoff in BROAD_CUTOFFS.items() if max(scores[k] for k in GROUPS[name]) >= cutoff]


def prompt(text):
    if not text.strip() or "<|" in text or "|>" in text:
        raise ValueError("Supply a nonempty comment without chat control markers")
    return ("<|im_start|>user\nWhich emotions does the author express in this comment?\n"
            f"{json.dumps(text, ensure_ascii=False)}<|im_end|>\n<|im_start|>assistant\n"
            "<think>\n\n</think>\n\nEmotions:")


def scores(states, head):
    """Use the same state precision for a single comment and a cached training batch."""
    x = states.astype(np.float16, copy=False).astype(np.float64)
    if "pooling" in head:
        x = (x - head["mean"]) / head["std"]
        x = np.dot(x.reshape(-1, head["hidden"].shape[0]), head["hidden"]) + head["offset"]
        x = x.reshape(len(states), -1, len(head["offset"]))
        x = np.maximum(x, 0).mean(1) if head["pooling"] == "rectify" else np.maximum(x.mean(1), 0)
    elif "hidden" in head:
        x = np.dot(x, head["hidden"]) + head["offset"]
        x *= np.exp(-np.logaddexp(0, -x))
    logits = np.dot(x, head["weight"]) + head["bias"]
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite emotion scores")
    return np.exp(-np.logaddexp(0, -logits)).astype(np.float32)


def load(path, revision):
    with np.load(path, allow_pickle=False) as data:
        head = dict(data)
    if (str(head["revision"]) != revision or head["labels"].tolist() != list(LABELS)
            or head["thresholds"].shape != (len(LABELS),)
            or not np.all((head["thresholds"] >= 0) & (head["thresholds"] <= 1))):
        raise ValueError("Emotion weights do not match the decoder, labels or decision thresholds")
    return head


def predict(encoder, texts, head):
    states = encoder.encode([prompt(text) for text in texts], head["layers"].tolist(), max_tokens=MAX_TOKENS)
    return scores(states, head)
