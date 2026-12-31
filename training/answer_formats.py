"""Check which tokens the decoder prefers before restricting it to emotion choices."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from socialite import query
from socialite.assets import CACHE, digest
from socialite.context import Encoder, REVISIONS
from training import choice_fusion, eight, focus, scene, scene_score
from training.replay import write

FORMS = ("original", "blank", "repeat", "both")


def requests(item, form):
    for prompt, role in zip(scene.questions(item), "ab", strict=True):
        if form in ("repeat", "both"):
            target = json.dumps(item[f"agent_{role}_role"], ensure_ascii=False)
            end = "<|im_end|>\n<|im_start|>assistant"
            prompt = prompt.replace(end, f"\nWhat does {target} feel? Reply with just the letter." + end)
        if form in ("blank", "both"):
            yield prompt.removesuffix("The target person's reaction:"), tuple(v.strip() for v in scene.LETTERS)
        else:
            yield prompt, scene.LETTERS


def writer(text):
    key = ", ".join(f"{letter} = {label}" for letter, label in zip(eight.LETTERS, eight.CHOICES, strict=True))
    instruction = focus.DIRECTIONS.split(" Give one word:")[0] + f" Give just one letter: {key}."
    prompt = focus.question(text).removesuffix("The writer's own feeling:")
    return prompt.replace(focus.DIRECTIONS, instruction, 1)


def reading(encoder, prompt, answers):
    import mlx.core as mx

    prefix, ids = query.tokens(encoder.tokenizer, prompt, answers)
    last = encoder.text(mx.array([prefix]))[:, -1:, :]
    logits = encoder.language.lm_head(last)[0, 0, :].astype(mx.float32)
    selected = logits[ids]
    mass = mx.sum(mx.softmax(logits)[ids])
    top = mx.argmax(logits)
    mx.eval(selected, mass, top)
    return np.asarray(selected), top.item() in ids, mass.item()


def choices(encoder, calls, path, field, key):
    flag = "legal" if field == "stamp" else "valid"
    if encoder is not None:
        print(path.name, len(calls), "questions", flush=True)
        values, valid, mass = zip(*(reading(encoder, *c) for c in calls), strict=True)
        np.savez(path, values=values, mass=mass, **{field: key, flag: valid})
    with np.load(path, allow_pickle=False) as data:
        x, p = data["values"], data["mass"]
        valid = data[flag]
        if (str(data[field]) != key or x.shape != (len(calls), len(calls[0][1])) or not np.isfinite(x).all()
                or valid.shape != (len(calls),) or valid.dtype != bool or p.shape != valid.shape
                or not np.all((0 <= p) & (p <= 1.00001))):
            raise ValueError("Changed prompt or invalid token measurements")
    return x, valid, p


def roles(encoder, record):
    folder = scene.ROOT / "voice"
    folder.mkdir(exist_ok=True)
    results = {}
    penalty = record["penalties"]["paired"]
    fitted = next(f for f in record["fits"]["paired"] if f["penalty"] == penalty)
    for split, count in (("train", 12), ("val", 100)):
        rows = scene.scenes(split)
        states = scene.states(split, rows)
        original = states[:count * 2, -scene_score.N:]
        if split == "val":
            with np.load(scene.WEIGHTS, allow_pickle=False) as weights:
                z = np.einsum("ij,jk->ik", scene.view("paired", states), weights["paired"]) + weights["paired_bias"]
            results["paired"] = scene_score.measure(scene_score.targets(rows), z.argmax(1))
            if any(fitted[k] != value for k, value in results["paired"].items()):
                raise ValueError("The frozen validation decisions changed")
        for form in FORMS:
            calls = [q for item in rows[:count] for q in requests(item, form)]
            key = sha256(json.dumps([REVISIONS["9B"], calls]).encode()).hexdigest()
            x, valid, p = choices(encoder, calls, folder / f"{split}-{form}.npz", "stamp", key)
            if form == "original":
                np.testing.assert_array_equal(x, original)
            if split == "val":
                row = scene_score.measure(scene_score.targets(rows), x.argmax(1))
                ties = int(np.sum((x == x.max(1, keepdims=True)).sum(1) > 1))
                results[form] = dict(**row, allowed=int(valid.sum()), mass=float(p.mean()), questions=key, ties=ties)
    # The order prefers fewer changes when F1 and the number of complete scenes tie.
    best = max(FORMS, key=lambda k: (results[k]["macro"], results[k]["complete"]))
    qualifies = all(results[best][k] > results[b][k] for k in ("macro", "complete") for b in ("original", "paired"))
    write(folder / "selection.json", dict(scene=digest(scene.FIT), results=results, selected=best, qualifies=qualifies))
    for k, row in results.items():
        print(k, row["correct"], row["complete"], row["macro"], row.get("allowed"))
    print("Best format:", best, "qualifies:", qualifies)


def comments(encoder):
    folder = focus.OUTPUT / "plain"
    folder.mkdir(exist_ok=True)
    texts, gold = focus.training()
    names = focus.states("train", texts)[:, -len(eight.CHOICES):]
    batches = []
    for start in range(0, len(texts), 64):
        prompts = [writer(t) for t in texts[start:start + 64]]
        calls = [(p, eight.LETTERS) for p in prompts]
        key = sha256(json.dumps([REVISIONS["9B"], eight.LETTERS, prompts]).encode()).hexdigest()
        batches.append(choices(encoder, calls, folder / f"{start:04}.npz", "key", key))
    letters, valid, mass = (np.concatenate(arrays) for arrays in zip(*batches, strict=True))
    results = {}
    for k, values in (("names", names), ("blank", letters)):
        row = choice_fusion.measure(gold, values.argmax(1))
        m = np.array(row["confusion"])
        counts = zip(m.diagonal(), m.sum(0) + m.sum(1), strict=True)
        row["macro"] = sum(2 * int(n) / int(total) for n, total in counts) / len(m)
        results[k] = row
        print(k, row["correct"], row["macro"])
    passes = all(results["blank"][k] > results["names"][k] for k in ("correct", "macro"))
    write(folder / "pilot.json", dict(output=results, valid=int(valid.sum()), mass=float(mass.mean()),
                                     passes=passes, fit=None))
    print("Legal first tokens:", int(sum(valid)), "qualifies:", passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--selection", required=True, help="Original CHIARO selection digest")
    parser.add_argument("--replay", action="store_true", help="Read cached next-token measurements")
    args = parser.parse_args()
    record = scene.frozen(args.selection)
    encoder = None if args.replay else Encoder(args.directory, "9B")
    roles(encoder, record)
    comments(encoder)
