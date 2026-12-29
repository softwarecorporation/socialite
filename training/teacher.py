"""Score fictional turns with the optional Qwen teacher on loopback. No server is used at inference."""

import argparse
import hashlib
import http.client
import json
import os
import secrets
import subprocess
import time
from pathlib import Path

import numpy as np

from socialite import INTENTS
from socialite.assets import CACHE, digest, download
from training.data import CONTRAST_TRAINING, EVALUATION, TRAINING, load

MODEL = "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf"
SHA256 = "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a"
GUIDE = """Classify the speaker’s last line, not the situation or the question. What is the speaker trying to communicate? Respond with the single best label.
literal: Sincere, direct answer, request, preference or statement about the current situation
sarcasm: Verbal irony: the words imply the opposite, often as criticism
joke: Playful banter, teasing, a punchline or a pretend commitment
figurative: A metaphor, idiom or exaggeration conveying a serious point
indirect: A request, refusal or suggestion left for the listener to infer
hypothetical: An imagined case, a conditional or a role-play scenario
reported: Someone else's words being quoted or relayed
emotion: Expressing how the speaker feels
uncertain: A guess, hedge or uncertain answer
retraction: Taking back, correcting or cancelling an earlier statement
past: Recalling an earlier state, habit or preference rather than a current one
Take the setup seriously. A quote, a memory, or a reply to an imaginary question can sound like a plain fact. An absurd reply can be a joke. A direct request or an explicit refusal is literal."""


def exchange(row):
    return (f"<|im_start|>user\nEarlier: {row.previous or '(none)'}\nSpeaker: {row.text}<|im_end|>\n"
            "<|im_start|>assistant\nIntent:")


def prefix():
    # One dialogue and one note per class, selected only from training, in fixed order.
    examples = {}
    for row in load("train"):
        examples.setdefault((bool(row.previous), row.label), row)
    prompt = f"<|im_start|>system\n{GUIDE}<|im_end|>\n"
    for dialogue, order in ((True, (6, 8, 4, 2, 3, 10, 7, 5, 9, 0, 1)),
                            (False, (8, 3, 9, 5, 7, 0, 10, 1, 2, 4, 6))):
        for index in order:
            row = examples[dialogue, index]
            prompt += f"{exchange(row)} {row.intent}<|im_end|>\n"
    return prompt


def fingerprint(split):
    inputs = [SHA256, INTENTS, prefix(), digest(Path(f"data/{split}.tsv"))]
    return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()


def load_scores(split):
    path = CACHE / f"qwen-{split}.npz"
    with np.load(path, allow_pickle=False) as data:
        if "fingerprint" not in data or data["fingerprint"] != fingerprint(split):
            raise ValueError(f"Stale Qwen scores for {split}. Run training.teacher again.")
        scores = data["scores"]
    if (scores.shape != (len(load(split)), len(INTENTS)) or not np.isfinite(scores).all()
            or (scores < 0).any() or not np.allclose(scores.sum(1), 1, atol=1e-5, rtol=0)):
        raise ValueError(f"Invalid score distributions in {path}")
    return scores


def score(connection, key, rows):
    def post(path, body):
        connection.request("POST", path, json.dumps(body), {
            "Content-Type": "application/json", "Authorization": f"Bearer {key}",
        })
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"llama-server returned {response.status} for {path}")
        return json.load(response)

    tokens = [post("/tokenize", {"content": " " + name, "add_special": False})["tokens"][0] for name in INTENTS]
    if len(set(tokens)) != len(INTENTS):
        raise ValueError("Each label must start with a distinct token")
    examples = prefix()
    scores = []
    for i, row in enumerate(rows):
        # An equal shift exposes every choice in the top list without changing
        # their relative logits. Reject truncated or incomplete distributions.
        result = post("/completion", {
            "prompt": examples + exchange(row), "n_predict": 1, "seed": 42, "cache_prompt": True,
            "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
            "logit_bias": [[t, 80] for t in tokens], "n_probs": len(tokens), "post_sampling_probs": True,
        })
        choices = {p["id"]: p["prob"] for p in result["completion_probabilities"][0]["top_probs"]}
        if result["truncated"] or set(choices) != set(tokens):
            raise ValueError(f"Invalid choices on row {i}")
        scores.append([choices[t] for t in tokens])
        if (i + 1) % 500 == 0:
            print(f"Scored {i + 1} of {len(rows)}", flush=True)
    scores = np.asarray(scores, dtype=np.float32)
    np.testing.assert_allclose(scores.sum(1), 1, atol=1e-5, rtol=0)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=CACHE / "Qwen3-1.7B-Q8_0.gguf")
    parser.add_argument("--port", type=int, default=18937)
    parser.add_argument("--split", choices=(*TRAINING, *CONTRAST_TRAINING, *EVALUATION), nargs="+", required=True)
    args = parser.parse_args()
    model = download(MODEL, args.model, SHA256)
    CACHE.mkdir(exist_ok=True)
    key = secrets.token_urlsafe(32)
    server = subprocess.Popen([
        "llama-server", "-m", str(model), "--host", "127.0.0.1", "--port", str(args.port),
        "--offline", "--no-ui", "--no-slots", "--reasoning", "off", "-c", "2048", "-np", "1",
        "--threads", "2", "--threads-batch", "2",
    ], env={**os.environ, "LLAMA_API_KEY": key})
    connection = http.client.HTTPConnection("127.0.0.1", args.port, timeout=60)
    try:
        for _ in range(120):
            if server.poll() is not None:
                raise RuntimeError("llama-server failed to start")
            try:
                connection.request("GET", "/health")
                response = connection.getresponse()
                response.read()
                if response.status == 200:
                    break
            except ConnectionError:
                connection.close()
            time.sleep(1)
        else:
            raise TimeoutError("llama-server is not ready")
        for split in args.split:
            rows = load(split)
            scores = score(connection, key, rows)
            path = CACHE / f"qwen-{split}.npz"
            path.parent.mkdir(exist_ok=True)
            np.savez(path, scores=scores, fingerprint=fingerprint(split))
            correct = int((scores.argmax(1) == [r.label for r in rows]).sum())
            print(f"{split}: {correct}/{len(rows)} top choices match, saved {path}", flush=True)
    finally:
        connection.close()
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main()
