"""Prepare the two public BamNLP checkpoints separately from the offline writer comparison."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from socialite.assets import download, verify
from training.focus import OUTPUT
from training.masked_score import LABELS, decisions

PINS = Path(__file__).with_suffix(".json")
ROOT = OUTPUT / "masked"


def prepare(name):
    model = json.loads(PINS.read_bytes())[name]
    base = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}"
    for filename, expected in model["files"].items():
        download(f"{base}/{filename}", ROOT / name / filename, expected)


def read(name, texts, source):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(1)
    spec = json.loads(PINS.read_bytes())[name]
    path = ROOT / name
    for filename, expected in spec["files"].items():
        verify(path / filename, expected)
    card = json.loads((path / "card.json").read_bytes())
    if (card["labels"] != list(LABELS) or card["name"] != "full-crowd-envent@writer" or card["seed"] != 13
            or card["noncommercial"] or card["hf_license"] != "cc-by-4.0"
            or [card["thresholds"][k] for k in LABELS] != spec["thresholds"]):
        raise ValueError("Wrong model card, license or thresholds")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32,
        attn_implementation="eager", output_loading_info=True)
    if (any(info.values()) or model.config.id2label != dict(enumerate(LABELS))
            or model.config.problem_type != "multi_label_classification"
            or sum(p.numel() for p in model.parameters()) != spec["parameters"]):
        raise ValueError("Wrong labels or incomplete specialist checkpoint")
    model.eval()
    lengths = np.array([len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]])
    logits = np.full((len(texts), len(LABELS)), np.nan, dtype=np.float32)
    order = np.argsort(lengths, kind="stable")
    with torch.inference_mode():
        for start in range(0, len(order), 8):
            indices = order[start:start + 8]
            batch = tokenizer([texts[i] for i in indices], padding=True, truncation=True, max_length=256, return_tensors="pt")
            logits[indices] = model(**batch).logits.numpy()
            np.testing.assert_array_equal(batch["attention_mask"].sum(1).numpy(), np.minimum(lengths[indices], 256))
            if start % 128 == 0:
                print(name, start + len(indices), "of", len(order), flush=True)
        for i in order[[0, len(order) // 2, -1]]:
            single = tokenizer(texts[i], truncation=True, max_length=256, return_tensors="pt")
            np.testing.assert_allclose(logits[i], model(**single).logits[0].numpy(), atol=1e-4, rtol=1e-4)
    if not np.isfinite(logits).all():
        raise ValueError("Missing specialist logits")
    # Check the offline replay against the model card's float32 sigmoid and fallback.
    probabilities = torch.sigmoid(torch.from_numpy(logits))
    native = probabilities >= torch.tensor(spec["thresholds"])
    empty = ~native.any(dim=1)
    native[empty, probabilities[empty].argmax(dim=1)] = True
    np.testing.assert_array_equal(decisions(logits, spec["thresholds"]), native.numpy())
    with TemporaryDirectory(dir=ROOT) as temp:
        out = Path(temp) / f"{name}.npz"
        np.savez(out, source=source, spec=json.dumps(spec), lengths=lengths, logits=logits,
                 checksum=sha256(logits.tobytes() + lengths.tobytes()).hexdigest())
        out.replace(ROOT / out.name)
    print(name, len(texts), "descriptions;", int((lengths > 256).sum()), "over 256 tokens")


def results(name, source, count):
    spec = json.loads(PINS.read_bytes())[name]
    with np.load(ROOT / f"{name}.npz", allow_pickle=False) as e:
        z, lengths = e["logits"], e["lengths"]
        if (str(e["source"]) != source or json.loads(str(e["spec"])) != spec
                or sha256(z.tobytes() + lengths.tobytes()).hexdigest() != str(e["checksum"])
                or z.shape != (count, len(LABELS)) or lengths.shape != (count,) or not (lengths > 0).all()
                or not np.isfinite(z).all()):
            raise ValueError("Incomplete or mismatched specialist decisions")
    return z, spec["thresholds"], lengths <= 256
