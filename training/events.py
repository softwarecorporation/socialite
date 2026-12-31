"""Test the frozen paired-comment maps on two people at one shared event."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from socialite.assets import CACHE, digest, verify
from socialite.context import Encoder
from training import mixed_roles, scene, together
from training.replay import write

WRITING = Path("data/affect/events.tsv")
ROOT = scene.ROOT / "events"
OUTSIDE = ("glm-5.3", "gpt-6-luna", "gpt-6.2-astra", "haiku-5.5", "kimi-k3.1-pro", "opus-5.5")


def compare(rows, predictions):
    report = together.compare(rows, predictions, "mixed")
    checks, results = {}, report["readers"]
    mixed = results["mixed"]
    for name in ("direct", "paired", "opposite"):
        gap, other = report["gaps"][name], results[name]
        checks[name] = (gap["simultaneous"][0] > 0 and gap["omit_writer"][0] > 0
                        and all(mixed[k] >= other[k] for k in ("same", "opposite")))
    checks["forced_opposites"] = all(mixed["forced_opposites"] < results[name]["forced_opposites"]
                                    for name in ("paired", "opposite"))
    return {**report, "checks": checks, "qualifies": all(checks.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("questions", "extract", "compare"))
    parser.add_argument("--batch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--fit", help="SHA-256 of the two frozen comment fits")
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--answers", type=Path, default=Path("benchmarks/affect/events/answers"))
    args = parser.parse_args()
    rows = together.writing(WRITING)
    if args.action == "questions":
        print(together.questions(rows, args.batch - 1), end="")
    else:
        if not args.fit:
            parser.error("Supply the frozen fit digest")
        record = json.loads(verify(mixed_roles.FIT, args.fit).read_bytes())
        scene.frozen(record["selection"])
        verify(mixed_roles.WEIGHTS, record["weights"])
        if args.action == "extract":
            scene.states("events", rows, Encoder(args.directory, "9B"))
        else:
            x = scene.states("events", rows)
            decisions = mixed_roles.predict(x)
            sources = dict(states=sha256(x.tobytes()).hexdigest(), writing=digest(WRITING), fit=args.fit,
                           selection=record["selection"],
                           requests=[sha256(together.questions(rows, i).encode()).hexdigest() for i in (0, 1)])
            for name in OUTSIDE:
                folder = args.answers / name
                decisions[name] = together.outside(rows, folder)
                sources[name] = [digest(folder / f"{i}.txt") for i in (1, 2)]
            report = compare(rows, decisions)
            write(ROOT / "comparison.json", dict(sha256=sources, **report))
            for name, result in report["readers"].items():
                print(name, *(result[k] for k in ("correct", "pairs", "same", "opposite", "forced_opposites")))
            print(report["checks"])
