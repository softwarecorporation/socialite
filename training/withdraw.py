"""Test whether two negative decisions can remove extra claims without losing supported ones."""

import argparse
from hashlib import sha256
from pathlib import Path

from socialite import signals
from socialite.assets import digest, verify
from training import attribution, components, fields, presence, recover
from training.additional import load
from training.replay import write
from training.signal_comparison import unmatched
from training.signals import cases, person, score

BENCH = Path("benchmarks/affect")
OUTPUT = presence.ROOT.parent / "withdraw"
PANELS = {"dev": ("development", recover.ORIGINAL), "control": ("earlier", components.CONTROL)}


def roles():
    selection = load(BENCH / "presence/selection.json")
    verify(presence.ROOT / "fit.json", selection["fit"])
    record = dict(fit=selection["fit"])
    for panel, (name, source) in PANELS.items():
        path = fields.SPLITS[panel]
        previous = selection["panels"][name]
        if presence.compare(name, path, source) != previous:
            raise ValueError("The published six-question results changed")
        rows = cases(path)
        x = presence.states(name, rows)
        if sha256(x.tobytes()).hexdigest() != previous["states"]:
            raise ValueError("Changed role features")
        record[panel] = dict(zip(rows, presence.predict(x)["both"].tolist(), strict=True))
    write(OUTPUT / "roles.json", record)


def withdraw(answer, other, roles):
    """Withhold only where every active check rejects the claim. An abstention is not a rejection."""
    if other is not None and other["status"] != "ok":
        return answer
    present = {(s["kind"], person(s["person"])) for s in other["signals"]} if other else set()
    kept = []
    for item in answer["signals"]:
        kind, who = item["kind"], item["person"]
        slot = 2 * signals.KINDS.index(kind) + (who != "speaker")
        if (kind, person(who)) in present or (roles is not None and roles[slot]):
            kept.append(item)
    return answer | {"signals": kept}


def limit(answer, expected):
    remaining = dict(expected)
    kept = []
    for item in answer["signals"]:
        key = item["kind"], person(item["person"])
        if key in remaining:
            basis, cue = remaining[key]
            if item["basis"] == basis and len(signals.mentions(item["evidence"], cue)) == 1:
                kept.append(item)
                del remaining[key]
    return answer | {"signals": kept}


def compare(path):
    decisions = load(path)
    verify(BENCH / "presence/fit.json", decisions["fit"])
    panels = {}
    checks = []
    for panel, (name, source) in PANELS.items():
        old = load(source)
        data = fields.SPLITS[panel]
        rows = cases(data)
        earlier = load(BENCH / "presence/selection.json")["panels"][name]
        verify(source, earlier["original"])
        verify(data, earlier["split"])
        original = old["answers"]
        flags = decisions[panel]
        if (score(rows, original) != old["results"] or flags.keys() != rows.keys()
                or any(type(v) is not list or len(v) != 6 or any(type(x) is not bool for x in v) for v in flags.values())):
            raise ValueError("Invalid original answers or missing role decisions")

        def measure(start, rule):
            answers, removed = {}, {}
            for key, answer in start.items():
                result = rule(key, answer)
                missing = [i for i, item in enumerate(answer["signals"]) if item not in result["signals"]]
                remaining = [item for i, item in enumerate(answer["signals"]) if i not in missing]
                if answer | {"signals": remaining} != result:
                    raise ValueError("The check rewrote an answer")
                if missing:
                    removed[key] = missing
                answers[key] = result
            return score(rows, answers) | dict(removed=removed)

        def bound(key, answer):
            return limit(answer, rows[key][2])

        seeds = {}
        panels[panel] = dict(original=old["results"] | dict(removed={}), limit=measure(original, bound), seeds=seeds)
        for seed in (42, 43, 44):
            fields.checked(BENCH / "fields", "retain", seed, panel)
            trained = load(BENCH / f"fields/retain-{seed}/{panel}.json")["answers"]
            results = dict(
                trained=score(rows, trained) | dict(removed={}), limit=measure(trained, bound),
                original_only=measure(trained, lambda k, a: withdraw(a, original[k], None)),
                roles_only=measure(trained, lambda k, a: withdraw(a, None, flags[k])),
                both=measure(trained, lambda k, a: withdraw(a, original[k], flags[k])),
                reverse=measure(original, lambda k, a: withdraw(a, trained[k], flags[k])),
            )
            seeds[str(seed)] = results
            base, new = results["trained"], results["both"]
            checks.append(attribution.improves(old["results"], new) if panel == "dev" else attribution.retains_controls(new))
            checks.append(new["correct"] >= base["correct"] and new["both_correct"] >= base["both_correct"]
                          and all(new["items"][k]["matched"] >= base["items"][k]["matched"] for k in signals.KINDS))
        if panel == "dev":
            checks.append(seeds["42"]["both"]["correct"] > seeds["42"]["trained"]["correct"])
            checks.append(sum(unmatched(r["both"]) - unmatched(r["trained"]) for r in seeds.values()) < 0)
            for omit in {None, *(key[:-2] for key in rows)}:
                net = sum((k in r["trained"]["misses"]) - (k in r["both"]["misses"])
                          for r in seeds.values() for k in rows if k[:-2] != omit)
                checks.append(net > 0 if omit is None else net >= 0)
    return dict(roles=digest(path), panels=panels, qualified=all(checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("roles", "compare"))
    parser.add_argument("--roles", type=Path, default=BENCH / "withdraw/roles.json")
    args = parser.parse_args()
    if args.action == "roles":
        roles()
    else:
        result = compare(args.roles)
        write(OUTPUT / "comparison.json", result)
        for split, panel in result["panels"].items():
            for seed, studies in panel["seeds"].items():
                print(split, seed, {k: (r["correct"], r["both_correct"], unmatched(r)) for k, r in studies.items()})
        print("Qualified:", result["qualified"])
