"""Run the pinned Hugging Face emotion classifiers without executing repository code."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from socialite.affect import LABELS
from socialite.assets import download, verify
from training import brighter
from training.eight import writing
from training.goemotions import ROOT, examples, rows

MODERN = "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30"
# Repository, immutable revision, config, tokenizer and safetensors digests.
MODELS = {
    "roberta": (
        "SamLowe/roberta-base-go_emotions", "d75048347613a25d77de8cf6412eaae9fa7b26be",
        "3d4ef8e1465958e169761e2eb09d6e2c8d8806216973691ac40e405c97339d5c",
        "90e2336a1cdacffe5d4328ab323aa9e5c33889026e4e4881323bebdeeb0e179d",
        "84d6d338b4cf63f0ed3c990a0ce748d32d1d2965c072f4645accaa71af3888c0"),
    "modern-base": (
        "cirimus/modernbert-base-go-emotions", "808f9dbabf006d17d68cbbf232580e2580e83931",
        "f9be682b919f59511451046b315f5905cf89da0a58993aadc80efa96c522f927", MODERN,
        "c3dd485928dedd2a98cf28f3f7f6f89a6c4e7fde2cfcb78cff4ae14994b83bd1"),
    "modern-large": (
        "cirimus/modernbert-large-go-emotions", "28ae9f00c23e4c73b2935bcc70c2b32184c51258",
        "0985d6f6184ae1107f8ffa495b3159a2d9afc037204615b245c025cb90e070eb", MODERN,
        "a60b685f4205aa36f9b5d326f6013e1cca889fa29d9cda0c459d171dda47bd8d"),
    "modern-english": (
        "fyaronskiy/ModernBERT-large-english-go-emotions", "e295b11fa3136595612f71c0c53ae3ed2803c313",
        "10734294649b348bbc6f896fee88faed9d33723d73772a88393dc47e9417cfb0", MODERN,
        "9c3b340f067818be98bc70c4cae5c149089f2ca2f2d3656f01b25cd2e775a55b"),
    "vvg": (
        "willt-dc/VvG-1", "d728a609dc241363e4579d6e0474cbdfb5145ec7",
        "7c84d1d74acdbeda62bed3d7246139eaf6c74df09c307ed187e8af183750a735",
        "68e83b60c658f52c146e7ee46801922495af28a2977b4a63961fcbbf0ad66884",
        "52197776068f8ee08e1c0176343709e50ab21a9855ede955b4987c2d15ff18ff"),
    "ultra": (
        "cirimus/ultrabert-380M-go-emotions", "39e26b7544a789629f345a56ad8f0d612f34d6dc",
        "3c714984e45ba1a79584b1f9b223dd897c84830a594466de129c33af54b1c548",
        "f11702576c94a72b98702539275c710fefb57a9309ae974467015830a8581337",
        "e324042ad3e177e564c99b63737e5b37b573fc2b7330bb83104188a692915f69"),
    "emoaxis": (
        "Hidden-States/roberta-base-goemotions", "f93dd97046a1dd2ddddacd74d771e3cecf0c39ec",
        "17a16bd8cf2921e1ee087ff9eb6c462543eeaa3c808afbe6ab7b9888fc9f00ff",
        "727009a8214ddfa5af1deedf1006d4d06e8e51e54aa5f03566263d4e19bfcdce",
        "6c1e18aa9f12900ec531911e9e1563d6e428872e7cf9fa620e542ab2b1ea78ec"),
}


def files(name):
    repo, rev, *digests = MODELS[name]
    for filename, sha in zip(("config.json", "tokenizer.json", "model.safetensors"), digests, strict=True):
        yield f"https://huggingface.co/{repo}/resolve/{rev}/{filename}", ROOT / name / filename, sha


def emoaxis(directory):
    """Run the published mean-pooling architecture with stock layers, never the remote auto_map."""
    from safetensors.torch import load_file
    from torch import nn
    from transformers import RobertaConfig, RobertaModel

    config = json.loads((directory / "config.json").read_text())
    # The pinned model card names the 28 columns. Its config records only their count.
    if config["num_classes"] != len(LABELS) or config["model_type"] != "emoaxis":
        raise ValueError("Unexpected EmoAxis architecture")
    config = RobertaConfig(**config, attn_implementation="eager")
    model = nn.Module()
    model.config = config
    model.roberta = RobertaModel(config, add_pooling_layer=False)
    model.mlp = nn.Sequential(nn.Linear(config.hidden_size, 512), nn.LayerNorm(512), nn.GELU(),
                              nn.Identity(), nn.Linear(512, len(LABELS)))
    model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
    return model


class Specialist:
    def __init__(self, name, device):
        import torch
        from transformers import AutoModelForSequenceClassification

        self.device = device
        self.name = name
        for _, path, sha in files(name):
            verify(path, sha)
        self.tokenizer = Tokenizer.from_file(str(ROOT / name / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        if name == "emoaxis":
            model = emoaxis(ROOT / name)
        else:
            model, info = AutoModelForSequenceClassification.from_pretrained(
                ROOT / name, trust_remote_code=False, local_files_only=True, use_safetensors=True,
                dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
            if any(info.values()):
                raise ValueError(f"Incomplete checkpoint: {info}")
            config = model.config
            if (config.problem_type != "multi_label_classification"
                    or config.id2label != dict(enumerate(LABELS))):
                raise ValueError(f"{name} does not use the required 28 independent labels")
        self.model = model.eval().to(device)
        print(name, type(model).__name__, sum(p.numel() for p in model.parameters()), "parameters", flush=True)

    def predict(self, texts):
        import torch

        tokens = [t.ids for t in self.tokenizer.encode_batch(list(texts))]
        order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        if len(tokens[order[-1]]) > 512 or not tokens[order[0]]:
            raise ValueError("Refusing to truncate or omit a comment")
        output = np.full((len(texts), len(LABELS)), np.nan, np.float32)
        pad = self.model.config.pad_token_id
        with torch.inference_mode():
            while order:
                length = len(tokens[order[-1]])
                indices = order[-min(64, 1024 // length):]
                del order[-len(indices):]
                ids = torch.full((len(indices), length), pad, dtype=torch.long)
                mask = torch.zeros_like(ids)
                for row, i in enumerate(indices):
                    ids[row, :len(tokens[i])] = torch.tensor(tokens[i])
                    mask[row, :len(tokens[i])] = 1
                ids, mask = ids.to(self.device), mask.to(self.device)
                if self.name == "emoaxis":
                    states = self.model.roberta(input_ids=ids, attention_mask=mask).last_hidden_state
                    mean = (mask[:, None, :].float() @ states).squeeze(1) / mask.sum(1, keepdim=True)
                    logits = self.model.mlp(torch.nn.functional.normalize(mean))
                else:
                    logits = self.model(input_ids=ids, attention_mask=mask).logits
                output[indices] = torch.sigmoid(logits).cpu().numpy()
        if not np.isfinite(output).all():
            raise ValueError("Missing or nonfinite specialist scores")
        return output


def signature(texts, revision):
    return hashlib.sha256(json.dumps([texts, LABELS, revision]).encode()).hexdigest()


def save(path, texts, revision, scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        np.savez(staged, signature=signature(texts, revision), scores=scores)
        staged.replace(path)


def load(path, texts, revision):
    with np.load(path, allow_pickle=False) as data:
        if str(data["signature"]) != signature(texts, revision):
            raise ValueError(f"Different model, comments or label order in {path}")
        scores = data["scores"]
    if (scores.shape != (len(texts), len(LABELS)) or not np.isfinite(scores).all()
            or scores.min() < 0 or scores.max() > 1):
        raise ValueError(f"Invalid emotion scores in {path}")
    return scores


def comments(split):
    if split == "eight":
        return [r["text"] for r in writing()]
    if split == "brighter":
        return brighter.inputs()[0]
    if split == "test":
        return [text for text, _, _ in rows(split)]
    return examples(split)[0]


def spot_checks(texts):
    lengths = [len(t) for t in texts]
    return [np.argmax(lengths), np.argmin(lengths), 73, 1904 % len(texts), 2850 % len(texts)]


def run(name, device, splits):
    model = Specialist(name, device)
    for split in splits:
        texts = comments(split)
        scores = model.predict(texts)
        # Check both ends of the length distribution and arbitrary positions out of order.
        for i in spot_checks(texts):
            np.testing.assert_allclose(scores[i], model.predict([texts[i]])[0], atol=2e-4, rtol=0)
        save(ROOT / "predictions" / name / f"{split}.npz", texts, MODELS[name][1], scores)
        print(name, split, len(scores), "predictions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("action", nargs="+", choices=("prepare", "dev", "test", "brighter", "eight"))
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if "prepare" in args.action:
        for url, path, sha in files(args.name):
            download(url, path, sha)
    splits = [s for s in args.action if s != "prepare"]
    if splits:
        run(args.name, args.device, splits)
