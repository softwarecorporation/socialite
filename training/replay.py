"""Reproduce the comparison with the exact packaged reader and both original controls."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from socialite.assets import CACHE, verify
from socialite.context import FILES, REVISIONS, WEIGHTS, ContextReader, decisions, probabilities, render
from training import calls, evaluate, transfer
from training.data import REPLICATION, load
from training.represent import fusion_digests, grounding_digests, input_digests, replication_digests

BENCH = Path("benchmarks/contrast")
FOLLOWUP = Path("benchmarks/replication")
GROUNDED = FOLLOWUP / "grounded"
FUSION = Path("benchmarks/fusion")
PANEL = "contrast/panel"
DIALOGUE = (PANEL, "contrast/confirmation_dev", "test", "stress", "spoken", "dictated", "casual")
CALLS = ("contrast/calls", "contrast/history")
CONTROLS = (CACHE / "mean.onnx", CACHE / "reader.onnx")


def frozen(folder=BENCH):
    selection = json.loads((folder / "selection.json").read_text())
    plan = selection["recipe"]
    if selection["revision"] != REVISIONS[plan["size"]] or selection["upstream_sha256"] != FILES[plan["size"]]:
        raise ValueError("Decoder revision differs from the selection record")
    digests = {BENCH: input_digests, FOLLOWUP: replication_digests, GROUNDED: grounding_digests, FUSION: fusion_digests}
    if selection["inputs_sha256"] != digests[folder]():
        raise ValueError("Benchmark files differ from the selection record")
    if [run["seed"] for run in selection["fits"]] != [42, 43, 44, 45, 46]:
        raise ValueError("Expected the five frozen fits in seed order")
    models = {}
    for run in selection["fits"]:
        seed = run["seed"]
        path = WEIGHTS if folder == FOLLOWUP and seed == 42 else folder / "seeds" / f"{seed}.npz"
        verify(path, run["reader_sha256"])
        with np.load(path, allow_pickle=False) as weights:
            if str(weights["size"]) != plan["size"] or any(
                weights[f"{task}_{key}"].tolist() != plan[task][key]
                for task in ("intent", "call") for key in ("form", "layers")
            ):
                raise ValueError(f"Mismatch between fitted and selected model: {path}")
            models[seed] = (run["reader_sha256"], dict(weights))
    return models


def predict(reader, task):
    # Every unique input runs alone, exactly as in read() and call(). Reuse its
    # state across the five heads, never across suites or in the public reader.
    cache = {}

    def classify(turns, weights):
        for key in dict.fromkeys(turns):
            if key not in cache:
                cache[key] = reader.features(*key, task, weights)
                if len(cache) % 100 == 0:
                    print(task, len(cache), "unique inputs", flush=True)
        features = np.concatenate([cache[key] for key in turns])
        scores = probabilities(features, weights, task)
        selected = decisions(scores) if task == "intent" else scores[:, 1] > scores[:, 0]
        return selected, scores, None

    return classify


def responses(split):
    if split in REPLICATION and split != "replication/calls":
        return []
    directory = FOLLOWUP / "answers" if split in REPLICATION else BENCH / "answers" / Path(split).name
    return sorted(directory.glob("*.txt"))


def matched_judge(encoder, turns):
    """Read the same final token twice: Qwen's own next letter and a fixed classifier."""
    import mlx.core as mx

    judge = json.loads((FOLLOWUP / "selection.json").read_text())["judge"]
    path = FOLLOWUP / "seeds/judge-42.npz"
    verify(path, judge["sha256"])
    if judge["spec"]["form"] != "judge" or judge["spec"]["layers"] != [len(encoder.text.layers)]:
        raise ValueError("The matched classifier must use the final block of the J/S prompt")
    with np.load(path, allow_pickle=False) as data:
        weights = dict(data)
    (j,), (s,) = [encoder.tokenizer.encode(c, add_special_tokens=False).ids for c in "JS"]
    margins, states = [], []
    for text, previous in turns:
        prompt = render(text, previous, "judge")
        ids = encoder.tokenizer.encode(prompt, add_special_tokens=False).ids
        if len(ids) > 512:
            raise ValueError("The J/S prompt exceeds 512 tokens")
        last = encoder.text(mx.array([ids]))[:, -1:, :]
        # Apply the native vocabulary projection before normalizing the classifier input.
        logits = encoder.language.lm_head(last)[0, 0].astype(mx.float32)
        margins.append((logits[j] - logits[s]).item())
        h = last[:, 0].astype(mx.float32)
        states.append(np.asarray(h / mx.linalg.norm(h, axis=-1, keepdims=True)))
    scores = probabilities(np.concatenate(states), weights, "call")[:, 1]
    return {
        "judge/native": {"revision": REVISIONS["9B"], "j_minus_s": margins, "decisions": np.array(margins) > 0},
        "judge/fitted": {"sha256": judge["sha256"], "playful_probability": scores.tolist(), "decisions": scores > 0.5},
    }


def conversations(reader, split, rows, models, controls, first=None, grounded=None):
    classify = predict(reader, "call")
    results = {}
    for mode, turns in calls.conditions(rows):
        for seed, (sha, weights) in models.items():
            if seed != 42 and mode != "full":
                continue
            name = mode if seed == 42 else f"seed-{seed}"
            selected, scores, _ = classify(turns, weights)
            results[f"socialite/{name}"] = {"sha256": sha, "decisions": selected,
                                           "playful_probability": scores[:, 1].tolist()}
    # The dedicated call head is the primary comparison. Also report how the
    # eleven-way head does under the same forced choice as the older readers.
    full = [(r.text, r.previous) for r in rows]
    sha, weights = models[42]
    _, probs, _ = predict(reader, "intent")(full, weights)
    results["socialite/intent"] = {"sha256": sha, "decisions": calls.binary(probs)}
    if first is not None:
        # The two classifiers need separate state caches because their inputs can differ.
        sha, weights = first
        selected, scores, _ = predict(reader, "call")(full, weights)
        results["first-9b/full"] = {"sha256": sha, "decisions": selected, "playful_probability": scores[:, 1].tolist()}
        results.update(matched_judge(reader.encoder, full))
    if grounded is not None:
        classify = predict(reader, "call")
        for seed, (sha, weights) in grounded.items():
            selected, scores, _ = classify(full, weights)
            name = "full" if seed == 42 else f"seed-{seed}"
            results[f"grounded/{name}"] = {"sha256": sha, "decisions": selected,
                                         "playful_probability": scores[:, 1].tolist()}
    return calls.score(split, rows, {**results, **controls}, responses(split))


def write(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Wrote", path, flush=True)


def verify_controls():
    original = json.loads(Path("benchmarks/selection.json").read_text())
    verify(CONTROLS[0], original["reference"][0]["reader_sha256"])
    verify(CONTROLS[1], original["finalists"][original["selected"]]["fits"][0]["reader_sha256"])


def replay(directory, out, suites, replication):
    first = frozen()[42] if replication else None
    grounded = frozen(GROUNDED) if replication else None
    models = frozen(FOLLOWUP if replication else BENCH)
    verify_controls()
    controls = {}
    # Release the CPU sessions before loading the larger decoder.
    for split in suites:
        if split in (*CALLS, *REPLICATION):
            controls[split] = calls.compact(calls.ordered(split), CONTROLS)
        elif split == "transfer" and not replication:
            for path in CONTROLS:
                write(out / f"transfer-{path.stem}.json", transfer.evaluate(path))
        elif split in DIALOGUE:
            rows = load(split)
            controls[split] = [evaluate.evaluate(path, rows) for path in CONTROLS]
    reader = ContextReader(directory)
    out.mkdir(parents=True, exist_ok=True)
    for split in suites:
        folder = out / "regression" if replication and split in CALLS else out
        destination = folder / f"{Path(split).name}.json"
        print("Reading", split, flush=True)
        if split in (*CALLS, *REPLICATION):
            write(destination, conversations(reader, split, calls.ordered(split), models, controls[split], first, grounded))
            continue
        classify = predict(reader, "intent")
        if split == "transfer":
            sha, weights = models[42]
            call = partial(predict(reader, "call"), weights=weights)
            write(destination, transfer.measure(partial(classify, weights=weights), sha, call))
            continue
        rows = load(split)
        reference, original = controls[split]
        for seed, (sha, weights) in models.items():
            if seed != 42 and split != PANEL:
                continue
            run = evaluate.measure(rows, partial(classify, weights=weights), sha)
            readings = out / "readings.json" if split == PANEL and seed == 42 else None
            result = evaluate.report(split, rows, run, reference, readings, original)
            write(destination if seed == 42 else out / "seeds" / f"{seed}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--replication", action="store_true", help="Replay the new calls and first-round regressions")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    suites = (*(REPLICATION if args.replication else DIALOGUE), *CALLS, "transfer")
    if args.only and not set(args.only).issubset(suites):
        parser.error(f"Choose among {', '.join(suites)} for this round")
    out = args.out or CACHE / ("replication" if args.replication else "replay")
    replay(args.directory, out, args.only or suites, args.replication)
