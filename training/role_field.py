"""Test whether specifying the target in a structured answer helps the same local reader."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np

from socialite import query
from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder, REVISIONS
from training import scene, scene_score as score
from training.replay import write

ROOT = scene.ROOT / "field"
PILOT = ROOT / "pilot.json"
FIT = ROOT / "selection.json"
WEIGHTS = ROOT / "weights.npz"
LETTERS = tuple(letter.strip() for letter in scene.LETTERS)
FORMATS = ("answer", "person")


def questions(item, style):
    if style not in FORMATS:
        raise ValueError("Unknown JSON response format")
    field = 'Copy the target role into "person", then put' if style == "person" else 'Put'
    instruction = f'{scene.ASK} Return a JSON object. {field} only the chosen letter in "answer".'
    for prompt, role in zip(scene.questions(item), "ab", strict=True):
        target = item[f"agent_{role}_role"]
        fields = {"person": target} if style == "person" else {}
        prefix = json.dumps({**fields, "answer": ""}, ensure_ascii=False)[:-2]
        prompt = prompt.removesuffix("The target person's reaction:")
        yield prompt.replace(scene.ASK, instruction, 1) + prefix


def extract(split, style, encoder=None):
    rows = scene.scenes(split)
    directory = ROOT / style / split
    directory.mkdir(parents=True, exist_ok=True)
    matrices = []
    for start in range(0, len(rows), 32):
        prompts = [p for row in rows[start:start + 32] for p in questions(row, style)]
        source = json.dumps([REVISIONS["9B"], query.LAYER, LETTERS, prompts])
        key = sha256(source.encode()).hexdigest()
        path = directory / f"{start:04}.npz"
        if encoder is not None and not path.exists():
            features = [query.features(encoder, p, LETTERS, check=i == 0) for i, p in enumerate(prompts)]
            states, logits = zip(*features, strict=True)
            h = np.array(states, dtype=np.float16)
            z = np.array(logits, dtype=np.float32)
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                staged = Path(tmp) / path.name
                np.savez(staged, key=key, h=h, z=z, sha=sha256(h.tobytes() + z.tobytes()).hexdigest())
                staged.replace(path)
            print(split, style, start + len(prompts) // 2, "of", len(rows), flush=True)
        with np.load(path, allow_pickle=False) as block:
            h, z = block["h"], block["z"]
            if (str(block["key"]) != key or str(block["sha"]) != sha256(h.tobytes() + z.tobytes()).hexdigest()
                    or h.shape != (len(prompts), 4096) or z.shape != (len(prompts), score.N)
                    or not np.allclose(np.linalg.norm(h.astype(float), axis=1), 1, atol=.001)
                    or not np.isfinite(z).all() or h.dtype != np.float16 or z.dtype != np.float32):
                raise ValueError("Different JSON question, decoder or activation record")
            matrices.append(np.column_stack((h, z)))
    return np.concatenate(matrices).astype(np.float64)


def validation(record, encoder=None):
    rows = scene.scenes("val")
    gold = score.targets(rows)
    original = scene.states("val", rows)
    if record["validation"] != sha256(original.tobytes()).hexdigest():
        raise ValueError("Validation baseline changed")
    previous = json.loads((scene.ROOT / "voice/selection.json").read_bytes())
    if previous["scene"] != digest(scene.FIT) or previous["qualifies"]:
        raise ValueError("Check the earlier answer formats before continuing")
    results = {k: {field: v for field, v in previous["results"][k].items()
                   if field in ("correct", "complete", "same_answer", "macro")}
               for k in ("original", "both", "paired")}
    if score.measure(gold, original[:, -score.N:].argmax(1))["macro"] != results["original"]["macro"]:
        raise ValueError("Changed question control")
    inputs = {}
    for style in FORMATS:
        x = extract("val", style, encoder)
        inputs[style] = sha256(x.tobytes()).hexdigest()
        row = score.measure(gold, x[:, -score.N:].argmax(1))
        results[style] = row
    person = results["person"]
    checks = {k: (person[k] > max(results["original"][k], results["both"][k])
                  and person[k] >= results["answer"][k]) for k in ("complete", "macro")}
    return dict(baseline=digest(scene.FIT), validation=inputs, results=results, checks=checks,
                qualifies=all(checks.values()))


def fit(pilot):
    import torch

    torch.set_num_threads(1)
    x, valid = (scene.view("one", extract(split, "person")) for split in ("train", "val"))
    train, gold = (score.targets(scene.scenes(split)) for split in ("train", "val"))
    fits = []
    for penalty in (1., .1, .01):
        w, b, check = scene.fit(x, train, scene.WIDTHS["one"], penalty)
        preds = (np.einsum("ij,jk->ik", valid, w) + b).argmax(1)
        fits.append(dict(penalty=penalty, **check, **score.measure(gold, preds)))
        if max(fits, key=lambda r: (r["macro"], r["complete"], r["penalty"])) is fits[-1]:
            selected, weights = fits[-1], (w, b)
    paired, direct = (pilot["results"][k] for k in ("paired", "person"))
    checks = {k: selected[k] > paired[k] and selected[k] >= direct[k] for k in ("macro", "complete")}
    np.savez(WEIGHTS, w=weights[0], b=weights[1])
    write(FIT, dict(pilot=digest(PILOT), train=sha256(x.tobytes()).hexdigest(), weights=digest(WEIGHTS),
                    selected=selected["penalty"], fits=fits, checks=checks, qualifies=all(checks.values())))
    print(selected["penalty"], selected["complete"], selected["macro"], checks, digest(FIT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "train", "fit", "test", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--selection", required=True, help="Original CHIARO selection digest")
    parser.add_argument("--fit", help="Person-first fit digest, required after validation")
    args = parser.parse_args()
    record = scene.frozen(args.selection)
    if args.action == "pilot":
        pilot = validation(record, Encoder(args.directory, "9B"))
        write(PILOT, pilot)
        for name, row in pilot["results"].items():
            print(name, row["correct"], row["complete"], row["macro"], row["same_answer"])
        print(pilot["checks"], digest(PILOT))
    else:
        pilot = validation(record)
        if not pilot["qualifies"] or pilot != json.loads(PILOT.read_bytes()):
            raise ValueError("Format did not qualify or inputs changed")
        if args.action == "train":
            extract("train", "person", Encoder(args.directory, "9B"))
        elif args.action == "fit":
            fit(pilot)
        else:
            if not args.fit:
                parser.error("Freeze the person-first fit before testing. Supply --fit.")
            frozen = json.loads(verify(FIT, args.fit).read_bytes())
            if frozen["pilot"] != digest(PILOT) or not frozen["qualifies"]:
                raise ValueError("Person-first fit did not qualify or pilot changed")
            verify(WEIGHTS, frozen["weights"])
            if args.action == "test":
                extract("test", "person", Encoder(args.directory, "9B"))
            else:
                rows = scene.scenes("test")
                scores = scene.local(rows)
                x = extract("test", "person")
                scores["person"] = x[:, -score.N:]
                with np.load(WEIGHTS, allow_pickle=False) as weights:
                    scores["trained"] = np.einsum("ij,jk->ik", scene.view("one", x), weights["w"]) + weights["b"]
                if not np.isfinite(scores["trained"]).all():
                    raise ValueError("Nonfinite person-first scores")
                result = scene.compare(rows, scores, "trained")
                write(ROOT / "comparison.json", dict(selection=args.fit, original=args.selection,
                                                     test=sha256(x.tobytes()).hexdigest(), **result))
