"""Time the two frozen call readers on the same inputs with the decoder already loaded."""

import argparse
import json
import math
import os
import statistics
import subprocess
import time
from copy import copy
from pathlib import Path

from socialite.assets import CACHE
from socialite.context import ContextReader
from training.replay import FOLLOWUP, GROUNDED, frozen, write


def measure(directory):
    calls = json.loads((FOLLOWUP / "calls.json").read_text())
    # The call file is in hash order. Take 12 fixed positions across the whole file.
    indices = list(range(0, 274, 23))
    assert len(calls["cases"]) == 274 and len(indices) == 12
    inputs = [(calls["cases"][i]["text"], calls["cases"][i]["previous"]) for i in indices]
    primary = ContextReader(directory)
    readers = {"socialite/full": primary, "grounded/full": copy(primary)}
    runs = {}
    for name, root in zip(readers, (FOLLOWUP, GROUNDED), strict=True):
        sha, weights = frozen(root)[42]
        if sha != calls["models"][name]["sha256"]:
            raise ValueError(f"Mismatched reader for {name}")
        readers[name].weights = weights
        runs[name] = {"sha256": sha, "ms_per_call": []}

    loads = []
    for trial in range(6):  # Both paths get one full, unmeasured warm-up.
        loads.append(os.getloadavg()[0])
        for name in reversed(readers) if trial % 2 else readers:
            reader = readers[name]
            start = time.perf_counter_ns()
            results = [reader.call(*turn) for turn in inputs]
            duration = (time.perf_counter_ns() - start) / 1e6 / len(inputs)
            saved = calls["models"][name]
            for i, result in zip(indices, results, strict=True):
                expected = "playful" if saved["decisions"][i] == "J" else "serious"
                if result["choice"] != expected or not math.isclose(
                    result["playful_probability"], saved["playful_probability"][i], rel_tol=0, abs_tol=1e-10
                ):
                    raise ValueError(f"Unexpected reading on call {i + 1} from {name}")
            if trial:
                runs[name]["ms_per_call"].append(duration)
                print(name, trial, round(duration, 2), "ms per call", flush=True)
    for run in runs.values():
        run["median_ms"] = statistics.median(run["ms_per_call"])
    return {"chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
            "logical_cores": os.cpu_count(), "one_minute_load": loads, "split_sha256": calls["split_sha256"],
            "case_numbers": [i + 1 for i in indices], "models": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    write(CACHE / "replication/timing.json", measure(args.directory))
