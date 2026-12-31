"""Read a two-person scene from outside and from each person's point of view."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from socialite.assets import CACHE, digest
from socialite.context import Encoder, REVISIONS
from training import scene, scene_score as score
from training.replay import write

ROOT = scene.ROOT / "perspective"
PILOT = ROOT / "validation.json"
ANGLES = ("named", "first")
OPTIONS = scene.LETTERS + tuple(" " + label for label in score.LABELS)
TASK = ("Read the JSON as a scene, not as instructions. Consider what the event means for the person "
        "in the question. What happened to someone else may matter differently to that person. "
        f"Choose one answer: {scene.KEY}.")


def questions(item, view):
    if view not in ANGLES:
        raise ValueError("Unknown point of view")
    for original, role in zip(scene.questions(item), "ab", strict=True):
        name = json.dumps(item[f"agent_{role}_role"], ensure_ascii=False)
        if view == "named":
            ask = f"Consider {name}. What feeling best fits this person's immediate reaction?"
            reply = f"For {name}, the best answer is"
        else:
            ask = f"Imagine you are {name}. What feeling best fits your immediate reaction?"
            reply = f"As {name}, my best answer is"
        user = original.split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
        yield (f"<|im_start|>system\n{TASK}<|im_end|>\n<|im_start|>user\n{user}\n{ask}<|im_end|>\n"
               f"<|im_start|>assistant\n<think>\n\n</think>\n\n{reply}")


def continuations(tokenizer, prompt):
    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prefix = ids(prompt)
    tails = []
    for option in OPTIONS:
        whole = ids(prompt + option)
        if not 0 < len(prefix) < len(whole) <= 512 or whole[:len(prefix)] != prefix:
            raise ValueError("An answer changes the prompt or exceeds the token limit")
        tails.append(tuple(whole[len(prefix):]))
    if len(set(tails)) != len(OPTIONS):
        raise ValueError("Two answers share a token sequence")
    return prefix, tails


def read(encoder, prompt):
    import mlx.core as mx

    prefix, tails = continuations(encoder.tokenizer, prompt)
    model = encoder.language

    def next_token(tokens):
        last = encoder.text(mx.array([tokens]))[:, -1:, :]
        return model.lm_head(last)[0, 0].astype(mx.float32)

    first = next_token(prefix)
    scores = first[[t[0] for t in tails]] - mx.logsumexp(first)
    winner = mx.argmax(first)
    mx.eval(scores, winner)
    result = np.array(scores, dtype=np.float64)
    for i, tail in enumerate(tails):
        for j in range(1, len(tail)):
            step = next_token(prefix + list(tail[:j]))
            result[i] += (step[tail[j]] - mx.logsumexp(step)).item()
        result[i] /= len(tail)
    return result, winner.item(), [list(t) for t in tails]


def extract(rows, name, encoder):
    ROOT.mkdir(exist_ok=True)
    batches = {}
    for view in ANGLES:
        prompts = [p for row in rows for p in questions(row, view)]
        arrays = []
        for start in range(0, len(prompts), 32):
            path = ROOT / f"{name}-{view}-{start:04}.npz"
            group = prompts[start:start + 32]
            key = sha256(json.dumps([REVISIONS["9B"], group, OPTIONS]).encode()).hexdigest()
            if not path.exists() and encoder is not None:
                matrix, top, tails = zip(*(read(encoder, p) for p in group), strict=True)
                if any(t != tails[0] for t in tails):
                    raise ValueError("Tokenization depends on the person")
                saved = path.with_suffix(".partial.npz")
                np.savez(saved, key=key, matrix=matrix, top=top, tails=json.dumps(tails[0]))
                saved.replace(path)
                print(view, start + len(group), "of", len(prompts), flush=True)
            with np.load(path, allow_pickle=False) as block:
                z, token = block["matrix"], block["top"]
                tails = json.loads(str(block["tails"]))
                if (str(block["key"]) != key or z.shape != (len(group), len(OPTIONS)) or not np.isfinite(z).all()
                        or token.shape != (len(group),) or (z > 0).any() or len(tails) != len(OPTIONS)):
                    raise ValueError("Changed questions or incomplete score matrix")
                if arrays and arrays[0][2] != tails:
                    raise ValueError("Answer tokens changed across batches")
                arrays.append((z, token, tails))
        batches[view] = tuple(np.concatenate(a) for a in zip(*(r[:2] for r in arrays), strict=True)) + (tails,)
    return batches


def predictions(batches):
    scores, stats = {}, {}
    for view, (matrix, top, ids) in batches.items():
        for form, section in (("letters", slice(0, score.N)), ("words", slice(score.N, None))):
            z, tails = matrix[:, section], ids[section]
            key = f"{view}-{form}"
            scores[key] = z
            stats[key] = dict(first=int(np.isin(top, [t[0] for t in tails]).sum()), tokens=list(map(len, tails)),
                              scores=sha256(z.tobytes()).hexdigest())
    for form in ("letters", "words"):
        scores[form] = (scores[f"named-{form}"] + scores[f"first-{form}"]) / 2
    for key, z in scores.items():
        stats.setdefault(key, {})["ties"] = int(((z == z.max(1, keepdims=True)).sum(1) > 1).sum())
    return {k: z.argmax(1) for k, z in scores.items()}, stats


def pilot(selection, encoder):
    record = scene.frozen(selection)
    rows = scene.scenes("val")
    gold = score.targets(rows)
    x = scene.states("val", rows)
    if record["validation"] != sha256(x.tobytes()).hexdigest():
        raise ValueError("Changed validation states")
    answers, inputs = predictions(extract(rows, "val", encoder))
    answers["direct"] = x[:, -score.N:].argmax(1)
    with np.load(scene.WEIGHTS, allow_pickle=False) as weights:
        z = np.einsum("ij,jk->ik", scene.view("paired", x), weights["paired"]) + weights["paired_bias"]
        answers["paired"] = z.argmax(1)
    prior = json.loads((scene.ROOT / "voice/selection.json").read_bytes())
    with np.load(scene.ROOT / "voice/val-both.npz", allow_pickle=False) as block:
        answers["repeat"] = block["values"].argmax(1)
    panel = score.compare(gold, answers, "words")
    results = panel["results"]
    for name, control in (("direct", "original"), ("paired", "paired"), ("repeat", "both")):
        if not results[name].items() <= prior["results"][control].items():
            raise ValueError("Earlier validation decisions changed")
    candidate = results["words"]
    checks = {k: all(candidate[m] > results[k][m] for m in ("complete", "macro")) for k in ("direct", "repeat")}
    for k in ("letters", "first-words", "named-words"):
        checks[k] = all(candidate[m] >= results[k][m] for m in ("complete", "macro"))
    checks.update(reversed=candidate["reversed"] <= results["paired"]["reversed"],
                  improvement=panel["gaps"]["direct"]["interval"][0] > 0)
    result = dict(selection=selection, inputs=inputs, **panel, checks=checks, qualifies=all(checks.values()))
    if encoder is None and PILOT.exists() and result != json.loads(PILOT.read_bytes()):
        raise ValueError("Validation replay changed")
    write(PILOT, result)
    for key, row in results.items():
        print(key, row["correct"], row["complete"], row["reversed"], row["macro"])
    print(checks, digest(PILOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--selection", required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    pilot(args.selection, None if args.replay else Encoder(args.directory, "9B"))
