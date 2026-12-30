"""Freeze the combined call classifier and replay it separately from its development screen."""

import argparse
import json
from pathlib import Path

import numpy as np

from socialite.assets import CACHE, digest
from socialite.context import ContextReader, probabilities
from training import calls
from training.data import FUSION_TESTS, groups, load
from training.replay import BENCH, CONTROLS, FOLLOWUP, FUSION, GROUNDED, frozen, responses, verify_controls, write
from training.represent import STATES, fusion_digests


def package(out):
    import torch
    from training import matched, refine

    torch.set_num_threads(2)
    inputs = fusion_digests()
    path = matched.OUT / "fusion.json"
    screen = json.loads(path.read_text())
    best = max(screen["trials"], key=lambda trial: trial["mean"])
    share = best["recipe"]["caption_share"]
    if not screen["advance"] or not all(screen["checks"].values()) or best["recipe"] != screen["best"]:
        raise ValueError("No combined reader passed the development screen")
    if not isinstance(share, float) or not 0 < share < 1:
        raise ValueError("Expected a split regularization budget")
    base = matched.SPEC
    spec = dict(form=base["form"] + ["caption"] * len(matched.CAPTION), layers=base["layers"] + matched.CAPTION,
                loss=dict(base["loss"], caption_share=share))
    original = json.loads((BENCH / "selection.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    record = refine.package(STATES, out, original, spec)
    if inputs != fusion_digests():
        raise ValueError("Inputs changed during fitting")
    record.update(inputs_sha256=inputs, screen_sha256=digest(path))
    write(out / "selection.json", record)


def scenario_comparison(correct, reference):
    # The complete scenario is the observation, not a mean over its individual calls.
    delta = correct.astype(int) - reference.astype(int)
    draws = np.random.default_rng(907).choice(delta, size=(10_000, len(delta)))
    interval = np.quantile(100 * draws.mean(1), [0.025, 0.975])
    return dict(gained=int((delta > 0).sum()), lost=int((delta < 0).sum()),
                difference_pp=round(100 * float(delta.mean()), 2), paired_95_pp=interval.round(2).tolist())


def report(split, rows, results):
    record = calls.score(split, rows, results, [])
    units = np.array(groups(rows))
    writers = np.array([rows[i].group.split("-")[0] for i in units[:, 0]])
    gold = np.array([r.intent != "literal" for r in rows])
    for name, model in record["models"].items():
        answer = np.array(list(model["decisions"])) == "J"
        complete = (gold == answer)[units].all(1)
        model["complete"] = int(complete.sum())
        if name == record["primary"]:
            primary = complete
        elif units.shape[1] > 1:
            model["complete_reader_minus_model"] = scenario_comparison(primary, complete)
        # Each writer has balanced classes, so a single-call fraction is also balanced accuracy.
        model["writers"] = {w: dict(units=int((writers == w).sum()), correct=int(complete[writers == w].sum()),
                                    without=float(complete[writers != w].mean())) for w in sorted(set(writers))}
    return record


def predict(reader, rows, models, direct, note, first=None):
    combined = []
    earlier = []
    for i, row in enumerate(rows, 1):
        combined.append(reader.features(row.text, row.previous, "call", models[42][1]))
        if first is not None:
            earlier.append(reader.features(row.text, row.previous, "call", first[1]))
        if i % 16 == 0:
            print(i, "of", len(rows), flush=True)
    combined = np.concatenate(combined)
    results = {}

    def add(name, features, model):
        sha, weights = model
        p = probabilities(features, weights, "call")[:, 1]
        results[name] = dict(sha256=sha, decisions=p > 0.5, playful_probability=p.tolist())

    for seed, model in models.items():
        add("combined/full" if seed == 42 else f"combined/seed-{seed}", combined, model)
    # The two published inputs precede the caption. Reuse those exact states, never the combined logits.
    size = direct[1]["call_weight"].shape[0]
    add("socialite/full", combined[:, :size], direct)
    add("grounded/full", combined[:, size:], note)
    if first is not None:
        add("first-9b/full", np.concatenate(earlier), first)
    return results


def replay(directory, out, split):
    models, direct, note = frozen(FUSION), frozen(FOLLOWUP)[42], frozen(GROUNDED)[42]
    forms = direct[1]["call_form"].tolist() + [note[1]["call_form"].item()] * len(note[1]["call_layers"])
    layers = direct[1]["call_layers"].tolist() + note[1]["call_layers"].tolist()
    np.testing.assert_array_equal(models[42][1]["call_form"], forms)
    np.testing.assert_array_equal(models[42][1]["call_layers"], layers)
    if split in FUSION_TESTS:
        rows = load(split)
        verify_controls()
        controls = calls.compact(rows, CONTROLS)
    else:
        rows = calls.ordered(split)
    reader = ContextReader(directory, FUSION / "seeds/42.npz")
    results = predict(reader, rows, models, direct, note, frozen()[42] if split in FUSION_TESTS else None)
    if split in FUSION_TESTS:
        results.update({name: run for name, run in controls.items() if name.endswith("/full")})
        write(out / f"{Path(split).name}.json", report(split, rows, results))
    else:
        previous = FOLLOWUP if split == "replication/calls" else FOLLOWUP / "regression"
        saved = json.loads((previous / "calls.json").read_text())
        if saved["cases"] != [vars(r) for r in rows]:
            raise ValueError("Regression calls do not match the earlier order")
        for key in ("socialite/full", "grounded/full"):
            np.testing.assert_array_equal(results[key]["playful_probability"], saved["models"][key]["playful_probability"])
        write(out / "regression" / f"{Path(split).parent.name}.json",
              calls.score(split, rows, results, responses(split)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("fit", *FUSION_TESTS, "replication/calls", "contrast/calls"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--out", type=Path, default=CACHE / "fusion")
    args = parser.parse_args()
    if args.step == "fit":
        package(args.out)
    else:
        replay(args.directory, args.out, args.step)
