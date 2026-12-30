"""Extract frozen text states once, without loading any evaluation-only split."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from socialite.assets import CACHE, digest
from socialite.context import CAPTION_END, CAPTION_TOKENS, Encoder, REVISIONS, fetch, render
from training.contrasts import references
from training.data import CONTRAST_TRAINING, TRAINING, groups, load

STATES = CACHE / "states"
TRAIN = {
    "intent": (*TRAINING, *CONTRAST_TRAINING),
    "call": ("contrast/sessions", "contrast/distance", "contrast/crosscalls", "contrast/conversations"),
}
DEV = {
    "intent": ("dev", "contrast/panel_dev", "contrast/grid_dev"),
    "call": ("contrast/call_dev", "contrast/history_dev", "contrast/call_grid_dev"),
}
FIRST_FORMS = {"labels": "intent", "frame": "intent", "judge": "call", "match": "call"}
CALL_FORMS = ("literal", "listener", "examples", "evidence")
FORMS = {**FIRST_FORMS, **dict.fromkeys((*CALL_FORMS, *CAPTION_TOKENS), "call")}
PILOT = {"train": 950, "contrast/voices": 160, "contrast/shifts": 260, "contrast/sessions": 210,
         "contrast/distance": 160, "play": 140, "dry": 120}
RANKING = {"tone": "sarcasm", "figures": "figurative"}


def input_digests():
    # Seal the evaluation files as opaque bytes. No test labels or model answers enter a fit.
    paths = [Path("training/contrast.md"), Path("benchmarks/selection.json"),
             *Path("data").glob("*.tsv"), *Path("data/contrast").glob("*.tsv"),
             *Path("benchmarks/contrast/answers").rglob("*.txt")]
    return {str(path): digest(path) for path in sorted(paths)}


def replication_digests():
    paths = [Path("training/replication.md"), Path("benchmarks/contrast/selection.json"),
             *Path("data/replication").glob("*.tsv"), *Path("benchmarks/replication/answers").glob("*.txt")]
    return {**input_digests(), **{str(path): digest(path) for path in sorted(paths)}}


def grounding_digests():
    paths = ("training/grounding.md", "benchmarks/replication/selection.json", "benchmarks/replication/tune.json")
    return {**replication_digests(), **{name: digest(Path(name)) for name in paths}}


def fusion_digests():
    paths = ("training/fusion.md", "data/matched/dev.tsv", "benchmarks/replication/grounded/selection.json",
             "data/fusion/calls.tsv", "data/fusion/history.tsv", "data/fusion/crossed.tsv")
    return {**grounding_digests(), **{name: digest(Path(name)) for name in paths}}


def inputs(split, size, form):
    task = FORMS[form]
    if task == "intent" and split in RANKING:
        # These labels are relative. Never assign an eleven-way class to either side.
        tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
        _, _, pairs = next(references(tokenizer, [split]))
        if split == "tone":
            pairs = [(a, b) for a, b in pairs if a[0] == b[0]]
        else:
            pairs = sorted(pairs, key=lambda p: hashlib.sha256(json.dumps(p).encode()).digest())[:575]
        if len(pairs) != 575:
            raise ValueError(f"Unexpected number of {split} comparisons")
        rows = [turn for pair in pairs for turn in pair]
        prompts = [render(text, previous, form) for text, previous in rows]
    elif task == "intent" and split == "pilot":
        rows = []
        for source, count in PILOT.items():
            pool = load(source)
            units = groups(pool)
            selected = []
            for i in np.random.default_rng(840).permutation(len(units)):
                selected.extend(units[i])
                if len(selected) >= count:
                    break
            rows.extend(pool[i] for i in sorted(selected))
        prompts = [render(r.text, r.previous, form) for r in rows]
    elif split in (*TRAIN[task], *DEV[task]) or (form == "caption" and split == "matched/dev"):
        rows = load(split)
        prompts = [render(r.text, r.previous, form) for r in rows]
    else:
        raise ValueError(f"{split} is not a fitting or calibration split")
    generation = [CAPTION_TOKENS[form], CAPTION_END] if form in CAPTION_TOKENS else []
    signature = json.dumps([REVISIONS[size], prompts, *generation], ensure_ascii=False).encode()
    return rows, prompts, hashlib.sha256(signature).hexdigest()


def state_path(directory, size, form, layer, split):
    return directory / f"{size}-{form}-{layer}-{split.replace('/', '-')}.npz"


def read_states(path, signature, layer):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["signature"]) != signature or int(saved["layer"]) != layer:
            raise ValueError(f"Stale or mismatched states: {path}")
        states = saved["states"]
    if states.dtype != np.float32 or not np.allclose(np.linalg.norm(states, axis=1), 1, atol=1e-5):
        raise ValueError(f"Invalid normalized states: {path}")
    return states


def extract(encoder, directory, size, form, layers, split):
    _, prompts, signature = inputs(split, size, form)
    paths = {n: state_path(directory, size, form, n, split) for n in layers}
    missing = []
    for n, path in paths.items():
        if path.exists():
            read_states(path, signature, n)
        else:
            missing.append(n)
    if not missing:
        return
    started = time.monotonic()
    width = encoder.text.norm.weight.shape[0]
    states = np.empty((len(prompts), width * len(missing)), dtype=np.float32)
    batch = 1 if split == "matched/dev" else 256
    for i in range(0, len(prompts), batch):
        part = prompts[i:i + batch]
        states[i:i + len(part)] = encoder.encode(part, missing, form=form)
        if batch > 1 or (i + 1) % 16 == 0:
            print(form, split, i + len(part), "of", len(prompts), "seconds", round(time.monotonic() - started, 1), flush=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        for layer, x in zip(missing, np.split(states, len(missing), axis=1), strict=True):
            path = paths[layer]
            staging = Path(tmp) / path.name
            np.savez(staging, signature=signature, layer=layer, states=x)
            read_states(staging, signature, layer)
            staging.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--states", type=Path, default=STATES)
    parser.add_argument("--size", choices=REVISIONS, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch the pinned decoder before encoding")
    parser.add_argument("--form", choices=FORMS, required=True)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--pilot", action="store_true", help="Screen intent representations on a smaller training sample")
    subset.add_argument("--ranking", action="store_true", help="Also encode the Tone and Fig-QA training comparisons")
    args = parser.parse_args()
    task = FORMS[args.form]
    if args.form in CAPTION_TOKENS and args.size != "9B":
        parser.error("The caption experiment uses the 9B language head")
    if (args.pilot or args.ranking) and task != "intent":
        parser.error("--pilot and --ranking apply only to intent representations")
    if args.download:
        fetch(args.directory, args.size)
    encoder = Encoder(args.directory, args.size)
    args.states.mkdir(parents=True, exist_ok=True)
    training = ("pilot",) if args.pilot else TRAIN[task]
    comparisons = tuple(RANKING) if args.ranking else ()
    for split in (*DEV[task], *training, *comparisons):
        extract(encoder, args.states, args.size, args.form, args.layers, split)


if __name__ == "__main__":
    main()
