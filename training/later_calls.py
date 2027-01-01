"""Score later answers on the published scripts without changing either original run."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from socialite.assets import digest
from socialite.context import WEIGHTS
from training import calls, replay

ROOT = Path("benchmarks/later")
PACKETS = {
    "contrast": "bc52c35609a208e4e4dd484c09a59678828fae70d992005b1bcb2955d2f1162f",
    "replication": "60ec003f15064c59075b8c9458496d6d845d7f3a1afb3d8bb0a8f9df648cbab0",
}
ROUTES = {"grok-4.7", "muse-wonder-1.0", "deepseek-v4.1-flash"}


def original(round_name):
    folder = replay.FOLLOWUP if round_name == "replication" else replay.FOLLOWUP / "regression"
    path = folder / "calls.json"
    record = json.loads(path.read_bytes())
    split = f"{round_name}/calls"
    rows = calls.ordered(split)
    packet = (calls.QUESTION + "\n\n\n" + calls.questions(rows)).encode()
    if (len(rows) != 274 or record["cases"] != [vars(row) for row in rows]
            or record["split"] != split or record["split_sha256"] != digest(Path(f"data/{split}.tsv"))
            or record["question"] != calls.QUESTION or sha256(packet).hexdigest() != PACKETS[round_name]
            or record["primary"] != "socialite/full" or record["models"][record["primary"]]["sha256"] != digest(WEIGHTS)):
        raise ValueError(f"The {round_name} questions or local reader have changed")
    return path, rows, record, packet


def compare(round_name):
    path, rows, record, packet = original(round_name)
    requested = ROUTES | ({"gemini-4-neon", "gemini-4-hydrogen"} if round_name == "replication" else set())
    responses = sorted((ROOT / "answers" / round_name).glob("*.txt"))
    completed = {p.stem for p in responses}
    if not completed or not completed <= requested or requested.intersection(record["models"]):
        raise ValueError(f"Expected new answers only for previously missing {round_name} readers")
    key = record["primary"]
    base = record["models"][key]
    answers = np.asarray(list(base["decisions"]))
    if answers.shape != (274,) or not np.isin(answers, ["J", "S"]).all():
        raise ValueError("Incomplete local decisions")
    runs = calls.score(record["split"], rows, {key: {"decisions": answers == "J"}}, responses)["models"]
    if any(base[k] != v for k, v in runs.pop(key).items()):
        raise ValueError("The saved local scores disagree with the answers")

    # Share each draw across readers. Treat identical decisions as identical evidence.
    readers = {}
    for file in replay.responses(record["split"]):
        saved = record["models"][file.stem]
        if digest(file) != saved["sha256"]:
            raise ValueError("Original answer file changed")
        readers[file.stem] = saved
    readers.update(runs)
    if len(readers) + len(requested - completed) != 12:
        raise ValueError("Incomplete list of requested readers")
    gold = np.array(["S" if row.intent == "literal" else "J" for row in rows])
    others = np.array([list(r["decisions"]) for r in readers.values()]).T
    delta = (answers == gold).astype(int)[:, None] - (others == gold[:, None])
    rng = np.random.default_rng(907)
    draws = np.zeros((10000, len(readers)))
    for label in ("J", "S"):
        subset = delta[gold == label]
        for start in range(0, len(draws), 100):
            sample = rng.integers(len(subset), size=(100, len(subset)))
            draws[start:start + 100] += 50 * subset[sample].mean(1)
    gaps = 50 * (delta[gold == "J"].mean(0) + delta[gold == "S"].mean(0))
    radius = np.quantile(np.max(np.abs(draws - gaps), axis=1), .95)
    writers = np.array([row.group.split("-")[0] for row in rows])
    if len(np.unique(writers)) != 6:
        raise ValueError("Expected six writing sessions")
    without = {}
    for writer in np.unique(writers):
        # Omission changes the class mix. Recompute both rates on the remaining calls.
        gap = 50 * sum(delta[(writers != writer) & (gold == label)].mean(0) for label in ("J", "S"))
        without[str(writer)] = dict(zip(readers, gap.round(2).tolist(), strict=True))
    intervals = {}
    for j, (name, reader) in enumerate(readers.items()):
        if reader["reader_minus_model"]["paired_95_pp"] != np.quantile(draws[:, j], [.025, .975]).round(2).tolist():
            raise ValueError(f"Unmatched bootstrap samples for {name}")
        intervals[name] = [round(float(gaps[j] + sign * radius), 2) for sign in (-1, 1)]
    return dict(original=digest(path), packet=sha256(packet).hexdigest(),
                missing=sorted(requested - completed), models=runs, simultaneous_95_pp=intervals,
                without_writer_pp=without)


if __name__ == "__main__":
    replay.write(ROOT / "scores.json", {name: compare(name) for name in PACKETS})
