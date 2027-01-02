"""Compare what readers make of the same news after two different openings."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import sys

WRITING = Path("data/affect/stakes.tsv")
ROOT = Path(".cache/affect/stakes")
BENCH = Path("benchmarks/affect/stakes")
LABELS = ("relief", "gratitude", "pride", "worry", "disappointment", "anger")
EVENTS = "abcd"
FIELDS = ("id", "name", "opening_a", "opening_b", "ending", *EVENTS,
          "emotion_a", "emotion_b", "cause_a", "cause_b")
TYPES = ("cause", "emotion", "both")
SYSTEM = ("Read the story from the named person's point of view. Select the one best answer. "
          "Give only its lowercase letter, without an explanation.")


def writing(path=WRITING):
    with path.open(encoding="utf-8", newline="") as f:
        raw = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        if tuple(raw.fieldnames or []) != FIELDS:
            raise ValueError("Unexpected story fields")
        rows = list(raw)
    if [r["id"] for r in rows] != [f"{w}{j:02}" for w in "ABCDEFGH" for j in range(1, 7)]:
        raise ValueError("Expected six ordered pairs in each of eight batches")
    scenes = set()
    for i, row in enumerate(rows):
        if (None in row or any(not s or s != s.strip() for s in row.values())
                or len({row[k].casefold() for k in EVENTS}) != 4):
            raise ValueError(f"Incomplete story or duplicate event in {row['id']}")
        for side in "ab":
            opening = row[f"opening_{side}"]
            text = " ".join((opening + " " + row["ending"]).casefold().split())
            if (row["name"] not in opening or not 30 <= len(text.split()) <= 85 or text in scenes
                    or row[f"cause_{side}"] not in tuple(EVENTS)):
                raise ValueError(f"Invalid story, name or key in {row['id']} {side}")
            scenes.add(text)
            if i % 6 == 5 and Counter(r[f"emotion_{side}"] for r in rows[i-5:i+1]) != Counter(LABELS):
                raise ValueError("Unbalanced feelings within a writing session")
        changes = (row["emotion_a"] != row["emotion_b"], row["cause_a"] != row["cause_b"])
        if changes != ((False, True), (True, False), (True, True))[i % 6 // 2]:
            raise ValueError(f"Unexpected change in {row['id']}")
    return rows


def shuffle(key, items):
    return sorted(items, key=lambda item: sha256(f"stakes:{key}:{item}".encode()).digest())


def orders(row):
    emotions = shuffle(row["id"], LABELS)
    causes = [row[k] for k in shuffle(row["id"], EVENTS)]
    return [(emotions[j:] + emotions[:j], causes[j:] + causes[:j]) for j in range(4)]


def question(scene, name, options, *, emotion=None, event=None, reverse=False):
    if reverse:
        ask = (f"Which event matters most to {name} given their goal or circumstances?" if event is None else
               f"Considering this event in particular, how would {name} most likely feel? Event: {event}")
    else:
        ask = (f"How would {name} most likely feel at the end?" if emotion is None else
               f"Which event best explains {name}'s feeling of {emotion}?")
    lines = "\n".join(f"({key}) {s}" for key, s in zip("abcdef", options))
    return f"Story: {scene}\nQuestion: {ask}\n{lines}"


def packet(rows, number):
    selected = []
    for i, row in enumerate(rows):
        side = shuffle(row["id"] + ":side", "ab")[number - 1]
        selected.append(2 * i + "ab".index(side))
    return shuffle(f"packet{number}", selected)


def parse(text, count, alphabet):
    from training.emobench_score import letter

    values = [-1] * count
    seen = set()
    for line in text.splitlines():
        number, _, value = line.strip().partition(" ")
        if not (number.isascii() and number.isdigit() and len(number) == 3 and 1 <= int(number) <= count):
            raise ValueError(f"Unknown item {number!r}")
        k = int(number) - 1
        values[k] = letter(value, len(alphabet)) if k not in seen else -1
        seen.add(k)
    return values


def questions(rows, number, choices=None):
    indices = packet(rows, number)
    first = parse(choices, len(indices), "abcdef") if choices is not None else None
    parts = [SYSTEM + " Each item stands alone. Give the three-digit number, a space and the answer letter, "
             "one item per line."]
    for j, i in enumerate(indices):
        r = rows[i // 2]
        scene = r["opening_a" if i % 2 == 0 else "opening_b"] + " " + r["ending"]
        feelings, events = orders(r)[0]
        if first is not None and first[j] == -1:
            continue
        emotion = None if first is None else feelings[first[j]]
        q = question(scene, r["name"], feelings if first is None else events, emotion=emotion)
        parts.append(f"{j + 1:03} {q}")
    return "\n\n".join(parts) + "\n"


def outside(rows, path):
    from socialite.assets import digest

    answers = [None] * (len(rows) * 2)
    questions_sent, answers_received = {}, {}
    for n in (1, 2):
        indices = packet(rows, n)
        first = (path / f"emotion-{n}.txt").read_text(encoding="utf-8")
        second = (path / f"cause-{n}.txt").read_text(encoding="utf-8")
        for field, text in (("emotion", None), ("cause", first)):
            key = f"{field}-{n}"
            questions_sent[key] = sha256(questions(rows, n, text).encode()).hexdigest()
            answers_received[key] = digest(path / f"{key}.txt")
        feelings = parse(first, len(rows), "abcdef")
        events = parse(second, len(rows), EVENTS)
        for i, e, c in zip(indices, feelings, events, strict=True):
            answers[i] = (e, c if e >= 0 else -1)
    return answers, questions_sent, answers_received


def measure(gold, choices):
    import numpy as np

    pred = np.asarray(choices)
    if pred.shape != gold.shape or pred.dtype.kind != "i" or np.any((pred < -1) | (pred >= [6, 4])):
        raise ValueError("Expected two letter decisions per story")
    exact = pred == gold
    solved = exact.all(1).reshape(-1, 2).all(1)
    fixed = gold[::2] == gold[1::2]
    changed = (pred[::2] != pred[1::2]) & (pred[::2] >= 0) & (pred[1::2] >= 0)
    result = dict(pairs=int(solved.sum()), stories=int(exact.all(1).sum()), emotion=int(exact[:, 0].sum()),
                  cause=int(exact[:, 1].sum()), invalid=(pred == -1).sum(0).tolist(),
                  changed_fixed_field=(fixed & changed).sum(0).tolist(),
                  sessions=solved.reshape(-1, 6).sum(1).tolist(),
                  by_change={label: int(solved[(np.arange(len(solved)) % 6 // 2) == i].sum())
                             for i, label in enumerate(TYPES)})
    return result, solved.astype(float)


def compare(rows, local, folders):
    import numpy as np
    from socialite.assets import digest
    from training import emobench_score as score

    keys, readers, prompts, answers = [], dict(local), {}, {}
    displays = []
    for r in rows:
        emotions, events = orders(r)[0]
        displays.append((emotions, [next(k for k in EVENTS if r[k] == value) for value in events]))
        for side in "ab":
            cause = r[f"cause_{side}"]
            keys.append([emotions.index(r[f"emotion_{side}"]), events.index(r[cause])])
    for path in folders:
        k = "outside/" + path.name
        readers[k], prompts[k], answers[k] = outside(rows, path)
    groups = [r["id"][0] for r in rows]
    results, hits = {}, {}
    for name, choices in readers.items():
        results[name], hits[name] = measure(np.array(keys), choices)
        # Report the original story keys, regardless of the order in a reader's packet.
        results[name]["decisions"] = [[displays[i // 2][j][k] if k >= 0 else None for j, k in enumerate(pair)]
                                      for i, pair in enumerate(choices)]
    if results["ending"]["pairs"] or any(a != b for a, b in zip(readers["ending"][::2], readers["ending"][1::2])):
        raise ValueError("Answers changed even though the opening was hidden")
    controls = {name: v for name, v in hits.items() if name not in prompts and name != "combined"}
    gaps = score.gaps(groups, hits["combined"], controls)
    return dict(writing=digest(WRITING), questions=prompts, answers=answers, results=results,
                free_gaps=score.gaps(groups, hits["free"], {k: hits[k] for k in prompts}) if prompts else {},
                combined_gaps=gaps, improved=all(v["simultaneous"][0] > 0 for v in gaps.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("questions", "check", "read", "compare"))
    parser.add_argument("--directory", type=Path, default=Path(".cache/context"))
    parser.add_argument("--answers", type=Path, default=BENCH / "answers")
    parser.add_argument("--packet", type=int, choices=(1, 2))
    parser.add_argument("--emotion-file", type=Path)
    args = parser.parse_args()
    rows = writing()
    if args.action == "questions":
        if not args.packet:
            parser.error("Choose packet 1 or 2")
        prior = args.emotion_file.read_text(encoding="utf-8") if args.emotion_file else None
        sys.stdout.write(questions(rows, args.packet, prior))
    else:
        from socialite.assets import digest
        from training import stakes_reader
        from training.replay import write

        if args.action == "compare":
            local = stakes_reader.replay(rows, args.answers / "local.jsonl")
            folders = sorted(p for p in args.answers.iterdir() if p.is_dir())
            result = compare(rows, local, folders)
            result["local"] = digest(args.answers / "local.jsonl")
            write(ROOT / "comparison.json", result)
            for k, v in result["results"].items():
                print(f"{k}: {v['pairs']} pairs, {v['stories']} stories")
        else:
            print(stakes_reader.check(rows, args.directory), flush=True)
            if args.action == "read":
                stakes_reader.read(rows, args.directory)
