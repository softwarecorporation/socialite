"""Reproduce matched development experiments without loading call-test answers."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from tokenizers import Tokenizer

from socialite.assets import CACHE
from socialite.context import Encoder, REVISIONS, probabilities, render
from training import axes, readings, routing, sessions
from training.contrasts import references
from training.data import CONTRAST_TRAINING, TRAINING, groups, load, mirror_sources, switches
from training.replay import FOLLOWUP, write
from training.represent import DEV, STATES, TRAIN, extract, read_states

OUT = CACHE / "matched"
SPEC = json.loads((FOLLOWUP / "selection.json").read_text())["recipe"]["call"]
CAPTION = [20, 24]


def examples(study):
    if study == "pairs":
        tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
        _, _, tone = next(references(tokenizer, ["tone"]))
        pairs = [(a, b) for a, b in tone if a[0] == b[0]]
        short = []
        for name in (*TRAINING, *CONTRAST_TRAINING):
            if name in TRAIN["call"]:
                continue
            rows = load(name)
            for i, j in switches(rows):
                a, b = rows[i], rows[j]
                if a.intent == "literal":
                    a, b = b, a
                if a.intent in ("joke", "sarcasm") and b.intent == "literal" and a.previous and b.previous:
                    short.append(((a.text, a.previous), (b.text, b.previous)))
        if (len(pairs), len(short)) != (575, 1103):
            raise ValueError("Unexpected number of same-reply training pairs")
        for source, items in (("tone", pairs), ("short", short)):
            yield source, [turn for pair in items for turn in pair]
        return

    extra = load("matched/dev")
    yield "full", [(r.text, r.previous) for r in extra]
    if study in ("fusion", "readings", "sessions", "routing", "axes"):
        return
    if study in ("endings", "strength", "mirrors"):
        source = "endings" if study == "strength" else study
        yield source, [(r.text, r.previous) for r in load(f"matched/{source}")]
    else:
        rows = [r for split in (*TRAIN["call"], *DEV["call"]) for r in load(split)] + extra
        yield "target", [(r.text, "") for r in rows]
        yield "history", [("I see.", r.previous) for r in rows]


def features(study, encoder=None):
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    for source, turns in examples(study):
        unique = dict.fromkeys(turns)
        index = {turn: i for i, turn in enumerate(unique)}
        blocks = []
        for form, layer in zip(SPEC["form"], SPEC["layers"], strict=True):
            prompts = [render(*turn, form) for turn in unique]
            key = json.dumps([REVISIONS["9B"], "single", source, form, prompts], ensure_ascii=False)
            signature = hashlib.sha256(key.encode()).hexdigest()
            file = OUT / f"{source}-{form}.npz"
            if encoder is not None and not file.exists():
                states = []
                for i, prompt in enumerate(prompts, 1):
                    states.append(encoder.encode([prompt], [layer], form=form))
                    if i % 100 == 0:
                        print(source, form, i, "of", len(prompts), flush=True)
                tmp = file.with_suffix(".tmp.npz")
                np.savez(tmp, signature=signature, layer=layer, states=np.concatenate(states))
                tmp.replace(file)
            values = read_states(file, signature, layer)
            if values.shape != (len(prompts), 4096):
                raise ValueError(f"Incomplete 9B states: {file}")
            blocks.append(values[[index[t] for t in turns]])
        result[source] = np.concatenate(blocks, axis=1)
    return result


def settings(study):
    if study == "readings":
        for kind in readings.RECIPES:
            yield {"reading": kind}
    elif study == "sessions":
        for kind in sessions.CONDITIONS:
            yield {"offsets": kind}
    elif study == "routing":
        for kind in routing.CONDITIONS:
            yield {"retrieval": kind}
    elif study == "axes":
        for kind in axes.CONDITIONS:
            yield {"directions": kind}
    elif study == "fusion":
        for share in ("direct", "plain", 0.125, 0.25, 0.5, 0.75, 0.875, "caption"):
            yield {"caption_share": share}
    elif study == "pairs":
        yield {"sources": [], "ranking": 0}
        for sources in (["tone"], ["short"], ["tone", "short"]):
            for weight in (0.1, 0.35, 1.0):
                yield {"sources": sources, "ranking": weight}
    elif study == "subtract":
        for a, b in itertools.product((0, 0.25, 0.5, 1), repeat=2):
            yield {"target": a, "history": b}
    elif study == "bias":
        yield {"kind": None, "amount": 0}
        for kind, amount in itertools.product(("midpoint", "all", "shared"), (0.003, 0.03, 0.3)):
            yield {"kind": kind, "amount": amount}
    elif study == "strength":
        for copies, regularization in itertools.product((0, 1), (0.6, 2, 6, 20, 60)):
            yield {"copies": copies, "regularization": regularization}
    else:
        yield {"copies": 0, "ranking": 0}
        for weight, copies in itertools.product((0, 0.3), (1, 2, 4)):
            yield {"copies": copies, "ranking": weight}


def shared_cue_penalty(train, rows, data, kind, amount):
    import torch

    edges, centered = [], []
    scale = train.std(0).clamp_min(1e-7)
    for field, source in (("text", "target"), ("previous", "history")):
        matches = [(i, j) for unit in groups(rows) for i, j in itertools.combinations(unit, 2)
                   if getattr(rows[i], field) == getattr(rows[j], field)]
        if any((rows[i].intent == "literal") == (rows[j].intent == "literal") for i, j in matches):
            raise ValueError("A shared cue must admit opposite readings")
        if kind == "midpoint":
            edges.extend(matches)
            continue
        # Keep only the first occurrence of each cue in this fit, never the omitted writers.
        indices = {}
        for i in range(len(rows)) if kind == "all" else (i for i, _ in matches):
            indices.setdefault(getattr(rows[i], field), i)
        states = data[source][list(indices.values())]
        centered.append((states - states.mean(0)) / scale)

    if kind == "midpoint":
        pairs = torch.tensor(edges)

        def midpoint(logits, _):
            odds = logits[:, 1] - logits[:, 0]
            return amount * odds[pairs].mean(1).square().mean()

        return midpoint

    def variance(_, weights):
        direction = weights[:, 1] - weights[:, 0]
        return amount * (sum((part @ direction).square().mean() for part in centered) / len(centered))

    return variance


def compare(study):
    import torch
    from training.readout import development, fit, matrix, summarize
    from training.select import quality

    torch.set_num_threads(2)
    args = STATES, "9B", SPEC["form"], SPEC["layers"]
    train, rows = matrix(*args, TRAIN["call"])
    dev, validation = matrix(*args, DEV["call"])
    omitted = load("contrast/conversations")
    cut = len(rows) - len(omitted)
    if rows[cut:] != omitted or (cut, len(omitted)) != (1067, 358):
        raise ValueError("Unexpected omitted writers")
    extra = [] if study == "pairs" else load("matched/dev")
    endings = load("matched/endings") if study in ("endings", "strength") else []
    if study == "mirrors":
        mirrors = load("matched/mirrors")
        originals = mirror_sources(rows, mirrors)
    data = {k: torch.from_numpy(v) for k, v in features(study).items()}
    predictions = {}
    if study == "readings":
        proposals = readings.states()
        serious, playful = (proposals[name] for name in readings.VIEWS)
    if study == "sessions":
        heldout, predictions["folds"] = sessions.heldout(train, rows, dev, validation, SPEC["loss"])
        offsets = {n: sessions.bases(train[:n], rows[:n]) for n in (len(rows), cut)}
    if study == "routing":
        routes = routing.states()
    if study == "fusion":
        captions = []
        for splits, expected in ((TRAIN["call"], rows), (DEV["call"], validation), (["matched/dev"], extra)):
            states, turns = matrix(STATES, "9B", "caption", CAPTION, splits)
            if turns != expected:
                raise ValueError("The caption and direct views must describe the same calls")
            captions.append(states)
        combined = [torch.cat((direct, note), dim=1)
                    for direct, note in zip((train, dev, data["full"]), captions, strict=True)]
    trials = []
    for recipe in settings(study):
        x, calibration, screen = train, dev, data.get("full")
        loss = dict(SPEC["loss"], ranking=recipe.get("ranking", 0))
        if study == "subtract":
            full = torch.cat((train, dev, screen))
            adjusted = full - recipe["target"] * data["target"] - recipe["history"] * data["history"]
            x, calibration, screen = adjusted.split((len(rows), len(validation), len(extra)))
        elif study == "fusion" and recipe["caption_share"] != "direct":
            share = recipe["caption_share"]
            x, calibration, screen = captions if share == "caption" else combined
            if isinstance(share, float):
                loss["caption_share"] = share
        elif study == "readings" and recipe["reading"] != "direct":
            full = torch.from_numpy(readings.design(recipe["reading"], serious, playful))
            x, calibration, screen = full.split((len(rows), len(validation), len(extra)))
        elif study == "routing" and recipe["retrieval"] != "direct":
            supplement = torch.from_numpy(routes[recipe["retrieval"]])
            parts = supplement.split((len(rows), len(validation), len(extra)))
            x, calibration, screen = (torch.cat((original, part), dim=1)
                                      for original, part in zip((train, dev, screen), parts, strict=True))
        elif study == "axes" and recipe["directions"] != "direct":
            # Only the 95 grids shared by both fits can determine the projection.
            projection = axes.project(train[:cut].numpy(), rows[:cut], shuffled=recipe["directions"] == "shuffled")
            x, calibration, screen = (torch.from_numpy(axes.expand(block.numpy(), projection))
                                      for block in (train, dev, screen))
        relative = {s: data[s][::2] - data[s][1::2] for s in recipe.get("sources", [])}
        copies = recipe.get("copies", 0)
        if "regularization" in recipe:
            loss["regularization"] = recipe["regularization"]
        if endings and loss["ranking"]:
            # Twice the centered playful logit is the log odds. Each sincere reply comes first.
            relative["endings"] = 2 * (data["endings"][1::2] - data["endings"][::2])

        def run(n, seed):
            inputs, labels, ranking = x[:n], rows[:n], relative
            if copies and study == "mirrors":
                # Withhold the new history whenever the original writer is held out.
                keep = [j for j, i in enumerate(originals) if i < n]
                first = [originals[j] for j in keep]
                old, new = x[first], data["mirrors"][keep]
                before, after = [rows[i] for i in first], [mirrors[j] for j in keep]
                inputs = torch.cat([inputs, new] + [old, new] * (copies - 1))
                labels += after + (before + after) * (copies - 1)
                if loss["ranking"]:
                    sign = torch.tensor([1 if r.intent == "literal" else -1 for r in before])[:, None]
                    ranking = {"mirrors": 2 * (new - old) * sign}
            elif copies:
                inputs = torch.cat([inputs] + [data["endings"]] * copies)
                labels += endings * copies
            penalty = shared_cue_penalty(inputs, labels, data, **recipe) if recipe.get("kind") else None
            if study == "sessions":
                penalty = sessions.penalty(offsets[n][recipe["offsets"]])
            return fit("call", inputs, labels, calibration, validation, seed, relative=ranking, penalty=penalty, **loss)

        fits = []
        for seed in (42, 43, 44):
            params, temp, probs = run(len(rows), seed)
            dev_stats = development("call", probs, temp)
            reduced, _, reduced_dev = run(cut, seed)
            scores = omitted_scores = probabilities(x[cut:].numpy(), reduced, "call")
            unseen = summarize("call", omitted, scores)
            balance = (unseen["jokes_caught"] / 178 + unseen["serious_correct"] / 180) / 2
            base = 0.65 * quality("call", dev_stats) + 0.35 * (balance - 0.1 * unseen["log_loss"])
            score, panel = base, unseen
            if extra:
                scores = probabilities(screen.numpy(), params, "call")
                panel = summarize("call", extra, scores)
                score = 0.6 * base + 0.4 * (panel["correct"] / len(extra) - 0.1 * panel["log_loss"])
            if study in ("readings", "sessions", "routing", "axes"):
                kind, = recipe.values()
                for split, values in (("dev", probs), ("omitted", omitted_scores), ("screen", scores)):
                    predictions[f"{kind}-{seed}-{split}"] = values
                if kind in ("shared", "change"):
                    for start, fit_params in ((len(rows), params), (cut, reduced)):
                        readings.check_projection(kind, serious[start:], playful[start:], fit_params)
                if kind == "routed":
                    routing.intervene(predictions, seed, params, routes, dev, validation)
                if study == "axes":
                    predictions[f"{kind}-{seed}-reduced-dev"] = reduced_dev
                    predictions[f"{kind}-{seed}-reduced-screen"] = probabilities(screen.numpy(), reduced, "call")
            caught = sum(int(p[1] > p[0]) for p, r in zip(scores, extra or omitted, strict=True) if r.intent == "sarcasm")
            single, pair, grid = (dev_stats[k] for k in DEV["call"])
            fits.append(dict(seed=seed, score=score, original=base, singles=single["correct"],
                             pairs=pair["switch_both"], swaps=grid["crossed_all_four"], sarcasm=caught,
                             serious=panel["serious_correct"], screen=panel["correct"] if extra else None))
        trials.append(dict(recipe=recipe, mean=mean(f["score"] for f in fits), fits=fits))
        print(recipe, trials[-1]["mean"], flush=True)
        if predictions and len(trials) == 1:
            control = json.loads(Path("benchmarks/matched/fusion.json").read_text())["trials"][0]
            if fits != control["fits"]:
                raise ValueError("The direct control did not reproduce the published fits")

    baseline = trials[0]
    if study in ("sessions", "routing", "axes"):
        _, shuffled, best = trials  # The middle fit is a negative control, never a candidate.
    else:
        best = max(trials[1:] if study == "readings" else trials, key=lambda t: t["mean"])
    matched = list(zip(best["fits"], baseline["fits"], strict=True))

    def gain(name):
        return sum(b[name] - a[name] for b, a in matched)

    checks = dict(score=best["mean"] >= baseline["mean"] + 0.005,
                  seeds=sum(b["score"] > a["score"] for b, a in matched) >= 2)
    if study == "pairs":
        checks.update(sarcasm=gain("sarcasm") > 0, serious=gain("serious") >= -0.01 * 3 * 180,
                      development=min(gain(k) for k in ("singles", "pairs", "swaps")) >= -3)
    else:
        checks.update(history=gain("pairs") + gain("swaps") >= (3 if study == "endings" else 6),
                      screen=gain("screen") >= (6 if study == "endings" else 0), serious=gain("serious") >= -3)
    if predictions:
        checks.update(sarcasm=gain("sarcasm") >= 0, singles=gain("singles") >= -3)
        np.savez(OUT / f"{study}.npz", **predictions)
    if study == "sessions":
        checks.update(heldout["checks"], shuffled=best["mean"] > shuffled["mean"])
        return dict(candidate=best["recipe"], advance=all(checks.values()), checks=checks, trials=trials,
                    omitted_writers=heldout)
    if study == "routing":
        effects = routing.interventions(predictions, trials, checks)
        return dict(candidate=best["recipe"], advance=all(checks.values()), checks=checks, trials=trials,
                    interventions=effects)
    if study == "axes":
        sizes = axes.compare(predictions, trials, checks)
        return dict(candidate=best["recipe"], advance=all(checks.values()), checks=checks, trials=trials, sizes=sizes)
    return dict(best=best["recipe"], advance=all(checks.values()), checks=checks, trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "compare"))
    parser.add_argument("study", choices=("pairs", "subtract", "endings", "bias", "strength", "fusion", "mirrors",
                                          "readings", "sessions", "routing", "axes"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.step == "extract":
        encoder = Encoder(args.directory, "9B")
        features(args.study, encoder)
        if args.study == "fusion":
            extract(encoder, STATES, "9B", "caption", CAPTION, "matched/dev")
        elif args.study == "readings":
            readings.states(encoder)
        elif args.study == "routing":
            routing.states(encoder)
    else:
        write(OUT / f"{args.study}.json", compare(args.study))
