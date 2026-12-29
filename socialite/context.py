"""Read an intent or make a forced playful/serious choice with one local text model."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from . import INTENTS
from .assets import CACHE, download, verify

WEIGHTS = Path(__file__).with_name("context.npz")
REVISIONS = {
    "4B": "32f3e8ecf65426fc3306969496342d504bfa13f3",
    "9B": "938d8919941c6e7efd3c7150eff7fe9d12afa631",
}
VOCAB = "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4"
FILES = {
    "4B": {
        "config.json": "f3efc81b2ea8d96a45301037d3ccccbcccdef44a961845c87f286aaddbc6eaaa",
        "tokenizer.json": VOCAB,
        "model.safetensors": "5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db",
    },
    "9B": {
        "config.json": "a96942cb6a8a1d3f1d17514d81a1925d04362a6a3233b389d13012211baaa9f8",
        "tokenizer.json": VOCAB,
        "model-00001-of-00002.safetensors": "a68b87558c6ef43f74c2bd63ce7e9092ceddc3101f3def0030774bae5f42aadd",
        "model-00002-of-00002.safetensors": "b0a770bf8469c7f3f18756a0e0283f1c1174344a83e059a4e483f6af4907352d",
    },
}


def fetch(directory, size):
    url = f"https://huggingface.co/mlx-community/Qwen3.5-{size}-MLX-4bit/resolve/{REVISIONS[size]}"
    for name, sha in FILES[size].items():
        download(f"{url}/{name}", directory / name, sha)


def render(text, previous, form):
    text, previous = text.strip(), previous.strip()
    if not text or any("<|" in line or "|>" in line for line in (text, previous)):
        raise ValueError("Supply a nonempty target without chat control markers")
    if form == "labels":
        context = f"Context: {previous}\n" if previous else ""
        content = (f"{context}Last line: {text}\nChoose the intent of the last line: literal, sarcasm, joke, "
                   "figurative, indirect, hypothetical, reported, emotion, uncertain, retraction, past.")
        start = "Intent:"
    else:
        history = previous.replace(" | ", "\n")
        if history and not history.startswith("A: "):
            history = "B: " + history
        dialogue = (history + "\n" if history else "") + "A: " + text
        start = "<think>\n\n</think>\n\n"
        if form == "judge":
            before = "Did A mean the last line as said? Read the entire exchange. Judge the target, not the mood of the conversation."
            after = (f"Target: “{text}”\nJ = joking, teasing, sarcastic, playful exaggeration or a mock plan.\n"
                     "S = serious, including an unusual but genuine plan, request or assertion.\nAnswer J or S.")
        elif form == "match":
            before = f"In this conversation, decide whether A is serious when they say “{text}”."
            after = ("Check what the people are actually discussing, even at the start. Does the last line fit "
                     "those facts literally, or does the mismatch make it playful or ironic?")
            start += "The last line is"
        elif form == "frame":
            before = ("What is A doing in the last line? Use the whole context. Whose words are they? "
                      "Is A speaking about the actual situation, correcting something, or imagining a different one?")
            after = ("Choose the main meaning: direct statement, sarcasm, joke, metaphor, hint, hypothetical, "
                     "quoted speech, feeling, uncertainty, retraction, past habit.")
            start += f"In this exchange, “{text}” is"
        else:
            raise ValueError(f"Unknown reading: {form}")
        content = f"{before}\n\n{dialogue}\n\n{after}"
    return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n{start}"


class Encoder:
    """Use the Qwen text blocks only. No generation, conversation state or remote model code."""

    def __init__(self, directory, size):
        if {p.name for p in directory.glob("model*.safetensors")} != {p for p in FILES[size] if p.endswith(".safetensors")}:
            raise ValueError(f"Expected only the pinned {size} model files in {directory}. Run prepare first.")
        for name, sha in FILES[size].items():
            verify(directory / name, sha)
        os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import mlx.core as mx
        from mlx_lm.utils import load_model

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.batch_tokens = 1024 if size == "9B" else 2048
        mx.set_cache_limit(512 * 1024**2)
        model, _ = load_model(directory, lazy=True)
        self.text = model.model
        mx.eval(self.text.parameters())

    def encode(self, prompts, layers):
        import mlx.core as mx

        tokens = [s.ids for s in self.tokenizer.encode_batch(prompts, add_special_tokens=False)]
        if any(len(ids) > 512 for ids in tokens):
            raise ValueError("The rendered exchange exceeds 512 tokens; supply a shorter exchange")
        order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        depth = len(self.text.layers)
        if not layers or min(layers) < 1 or max(layers) > depth:
            raise ValueError(f"Expected decoder blocks between 1 and {depth}")
        width = self.text.norm.weight.shape[0]
        output = np.empty((len(tokens), len(layers) * width), dtype=np.float32)
        while order:
            length = len(tokens[order[-1]])
            batch = self.batch_tokens // length
            ix = order[-batch:]
            del order[-batch:]
            last = mx.array([len(tokens[i]) - 1 for i in ix])
            ids = mx.array([tokens[i] + [0] * (length - len(tokens[i])) for i in ix])
            x = self.text.embed_tokens(ids)
            states = {}
            # All blocks are causal. Gather the last real token, never its right padding.
            for n, block in enumerate(self.text.layers[:max(layers)], 1):
                x = block(x, mask=None if block.is_linear else "causal")
                if n in layers:
                    h = x[mx.arange(len(ix)), last, :]
                    if n == depth:
                        h = self.text.norm(h)
                    h = h.astype(mx.float32)
                    states[n] = h / mx.linalg.norm(h, axis=-1, keepdims=True)
            output[ix] = np.asarray(mx.concatenate([states[n] for n in layers], axis=1))
        if not np.isfinite(output).all():
            raise ValueError("The decoder returned nonfinite values")
        return output


def probabilities(features, weights, task):
    # Accumulate each row in the same precision whether it is read alone or in a batch.
    logits = np.einsum("nd,dc->nc", features, weights[f"{task}_weight"], dtype=np.float64)
    logits += weights[f"{task}_bias"]
    if not np.isfinite(logits).all():
        raise ValueError("Invalid readout logits")
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True)


def decisions(probs):
    return np.where(probs.max(axis=1) >= 0.5, probs.argmax(axis=1), -1)


class ContextReader:
    def __init__(self, directory=CACHE / "context", weights=WEIGHTS):
        with np.load(weights, allow_pickle=False) as data:
            self.weights = dict(data)
        self.encoder = Encoder(directory, str(self.weights["size"]))

    def features(self, text, previous, task):
        form = str(self.weights[f"{task}_form"])
        layers = self.weights[f"{task}_layers"].tolist()
        return self.encoder.encode([render(text, previous, form)], layers)

    def read(self, text, previous=""):
        probs = probabilities(self.features(text, previous, "intent"), self.weights, "intent")
        choice = decisions(probs)[0]
        return {"intent": INTENTS[choice] if choice >= 0 else "unknown",
                "intent_probabilities": dict(zip(INTENTS, probs[0].tolist(), strict=True))}

    def call(self, text, previous=""):
        serious, playful = probabilities(self.features(text, previous, "call"), self.weights, "call")[0].tolist()
        return {"choice": "playful" if playful > serious else "serious", "playful_probability": playful}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Download and verify the text model once")
    for name, help_text in (("read", "Infer the speaker's intent"), ("call", "Choose between playful and serious")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("text")
        command.add_argument("--previous", default="")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            with np.load(WEIGHTS, allow_pickle=False) as data:
                fetch(args.directory, str(data["size"]))
            return
        model = ContextReader(args.directory)
        read = model.read if args.command == "read" else model.call
        print(json.dumps(read(args.text, args.previous), indent=2))
    except (ValueError, OSError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
