"""Local, text-only readings of a single turn with optional preceding context."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .assets import CACHE

INTENTS = (
    "literal", "sarcasm", "joke", "figurative", "indirect", "hypothetical",
    "reported", "emotion", "uncertain", "retraction", "past",
)
EMOTIONS = (
    "neutral", "happy", "amused", "angry", "sad", "afraid", "surprised", "disgusted", "contemptuous",
)
MOVES = ("asks", "answers", "hedges", "doesnt_know", "withholds", "closes", "other")
BOUNDARY = [1000, 2077, 1024, 1000]  # closing quote, Before, colon, opening quote
SARCASM_THRESHOLD = 0.59


def encode(tokenizer: Tokenizer, turns: list[tuple[str, str]]) -> dict[str, np.ndarray]:
    lines = []
    for text, previous in turns:
        if not text.strip():
            raise ValueError("The current turn is empty")
        line = f'"{text.strip()}"'
        if previous.strip():
            line += f' Before: "{previous.strip()}"'
        lines.append(line)
    batch = tokenizer.encode_batch(lines)
    for item, (_, previous) in zip(batch, turns):
        if item.overflowing:
            raise ValueError("The rendered turn exceeds 160 tokens; supply a shorter exchange")
        ids = item.ids[:sum(item.attention_mask)]
        # An embedded delimiter would silently turn part of a quote into context.
        boundaries = [i for i in range(len(ids) - 3) if ids[i:i + 4] == BOUNDARY]
        if len(boundaries) != int(bool(previous.strip())):
            raise ValueError('The sequence \'" Before: "\' is reserved for separating turns')
        if len(ids) <= 4 or (boundaries and (boundaries[0] <= 2 or boundaries[0] + 6 >= len(ids))):
            raise ValueError("A turn is empty after tokenization")
    return {
        "input_ids": np.asarray([item.ids for item in batch], dtype=np.int64),
        "attention_mask": np.asarray([item.attention_mask for item in batch], dtype=np.int64),
    }


def session(model: Path | bytes) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def sarcasm_scores(logits: np.ndarray) -> np.ndarray:
    positive = np.exp(logits - logits.max(axis=1, keepdims=True))
    return positive[:, 1] / positive.sum(axis=1)


def decisions(probabilities: np.ndarray, sarcasm: np.ndarray) -> np.ndarray:
    """Apply Tone's raw sarcasm threshold first; -1 means abstention."""
    override = sarcasm_scores(sarcasm) >= SARCASM_THRESHOLD
    selected = np.where(probabilities.max(axis=1) >= 0.5, probabilities.argmax(axis=1), -1)
    return np.where(override, INTENTS.index("sarcasm"), selected)


class Reader:
    """Load once after preparation. Calls never fetch assets or keep conversation state."""

    def __init__(self, directory: Path = CACHE):
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.model = session(directory / "reader.onnx")

    def read(self, text: str, previous: str = "") -> dict:
        inputs = encode(self.tokenizer, [(text, previous)])
        emotion, intensity, backchannel, move, sarcasm, probs = self.model.run(None, inputs)
        choice = decisions(probs, sarcasm)[0]
        raw = sarcasm_scores(sarcasm)[0]
        feeling = EMOTIONS[emotion[0].argmax()]
        return {
            "intent": INTENTS[choice] if choice >= 0 else "unknown",
            "intent_probabilities": dict(zip(INTENTS, probs[0].tolist())),
            "sarcasm_raw": float(raw),
            "sarcasm_override": bool(raw >= SARCASM_THRESHOLD),
            "emotion": feeling,
            "intensity": "low" if feeling == "neutral" else ("low", "medium", "high")[intensity[0].argmax()],
            "move": MOVES[move[0].argmax()],
            "backchannel": bool(backchannel[0, 1] >= backchannel[0, 0]),
        }
