"""Replay the fixed evidence checks on the fourth retention checkpoint."""

import argparse
import json
from pathlib import Path

from socialite.assets import CACHE, digest
from socialite.context import ContextReader
from training import attribution, projection
from training.replay import write
from training.signal_comparison import unmatched
from training.tune_signals import OUTPUT

STUDY = Path("benchmarks/affect/projection.json")
DEVELOPMENT = STUDY.parent / "attribution/dev/retain-42-4.json"
FOLDER = OUTPUT / "composition/42"


def evaluate(folder, records):
    study = json.loads(STUDY.read_bytes())
    policy = study["selected"]
    original = study["results"]["original-none"]
    first = study["results"][policy]
    adapter = json.loads(DEVELOPMENT.read_bytes())["adapter_sha256"]
    results = {}
    for label, data, source in (("dev", projection.DEV, DEVELOPMENT),
                                ("control", attribution.ORIGINAL, folder / "control.json")):
        if json.loads(source.read_bytes())["adapter_sha256"] != adapter:
            raise ValueError("Mismatched retention checkpoint")
        scores = projection.evaluate(data, source, records[label], study["guard"])
        results[label] = dict(record=records[label], results=scores)
    dev = results["dev"]["results"][policy]
    control = results["control"]["results"][policy]
    passed = (attribution.improves(original, dev) and attribution.retains_controls(control)
              and dev["correct"] > first["correct"] and dev["both_correct"] > first["both_correct"]
              and dev["items"]["implied"]["matched"] >= first["items"]["implied"]["matched"]
              and unmatched(dev) <= unmatched(first))
    return dict(seed=42, study_sha256=digest(STUDY), evidence_sha256=study["reader_sha256"],
                adapter_sha256=adapter, **results, qualifies=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    study = json.loads(STUDY.read_bytes())
    weights, guard, sha = projection.parameters()
    if study["selected"] != "projected-conservative" or guard != study["guard"] or sha != study["reader_sha256"]:
        raise ValueError("Evidence fit or policy changed")
    reader, adapter = attribution.checkpoint(ContextReader(args.directory), "retain", 42, 4)
    if adapter != json.loads(DEVELOPMENT.read_bytes())["adapter_sha256"]:
        raise ValueError("Retention checkpoint changed")
    dev = projection.collect(reader, weights, projection.DEV, DEVELOPMENT)
    write(FOLDER / "control.json", attribution.read_dev(reader, attribution.ORIGINAL, adapter))
    control = projection.collect(reader, weights, attribution.ORIGINAL, FOLDER / "control.json")
    write(FOLDER / "selection.json", evaluate(FOLDER, dict(dev=dev, control=control)))
