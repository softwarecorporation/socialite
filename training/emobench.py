"""Matched English emotion and cause questions and archived choices from EmoBench."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import string
import tempfile

import numpy as np
from tokenizers import Tokenizer

from socialite import query
from socialite.assets import CACHE, digest, download, verify
from socialite.context import Encoder, FILES, REVISIONS
from training import emobench_score as score
from training.replay import write

ROOT = CACHE / "affect/emobench"
DATA = "https://huggingface.co/datasets/SahandSab/EmoBench/resolve/c8a29302139a01cddff1bff90b5434d9b46bd372/"
ARCHIVE = "https://raw.githubusercontent.com/Sahandfer/EmoBench/ffa5e58dcdd37a74f2541bbf0ddb5e9104bdaf64/"
PINS = Path(__file__).with_suffix(".json")
PROTOCOL = Path(__file__).with_suffix(".md")
LETTERS = string.ascii_lowercase
LIMIT = 16


def fetch():
    for path, pin in json.loads(PINS.read_bytes()).items():
        url = DATA if path == "EU.jsonl" else ARCHIVE
        download(url + path, ROOT / path, pin)


def normalize(text):
    return " ".join(text.casefold().split())


def source_rows():
    paths = {key: verify(ROOT / key, sha) for key, sha in json.loads(PINS.read_bytes()).items()}
    prompts = json.loads(paths["data/dicts.json"].read_bytes())["Prompts"]
    latest = [json.loads(line) for line in paths["EU.jsonl"].read_bytes().splitlines()]
    english = [(r["scenario"], r["subject"], tuple(r["emotion_choices"]), tuple(r["cause_choices"]),
                r["emotion_label"], r["cause_label"]) for r in latest if r["language"] == "en"]
    if (len(english) != 200 or len({r[:2] for r in english}) != 200
            or len({normalize(r[0]) for r in english}) != 140):
        raise ValueError("Unexpected set of English scenarios and subjects")
    for order in range(4):
        suffix = f"_permute_{order}" if order else ""
        raw = json.loads(paths[f"data/EU/data{suffix}.json"].read_bytes())
        for item, source in zip(raw, english, strict=True):
            if (item["Scenario"]["en"], item["Subject"]["en"]) != source[:2]:
                raise ValueError("Mismatched scenarios or subjects")
            for k, field in enumerate(("Emotion", "Cause")):
                opts = tuple(item[field]["Choices"]["en"])
                if ((not order and opts != source[k + 2]) or sorted(opts) != sorted(source[k + 2])
                        or len(set(map(normalize, opts))) != len(opts) or item[field]["Label"]["en"] != source[k + 4]
                        or source[k + 4] not in opts):
                    raise ValueError("Changed reference or set of options in the JSON release")
    return english, prompts, paths


def archive(english, paths, *, responses=False):
    models = sorted({p.parent.name for p in paths.values() if p.suffix == ".csv"})
    if len(models) != 13 or "random" not in models:
        raise ValueError("Incomplete archive")
    orders, targets, trials = [], [], defaultdict(list)
    for i in range(4):
        for model in models:
            path = paths[f"data/EU/Results/{model}/{model}-en{i or ''}.csv"]
            options, keys, answers = [], [], []
            with path.open(encoding="utf-8", newline="") as file:
                for row in csv.DictReader(file):
                    fields = ("Emo", "Cause")
                    lists = tuple(tuple(ast.literal_eval(row[f"{k} Choices"])) for k in fields)
                    label = tuple(int(row[f"{k} Label"]) for k in fields)
                    if (len(lists[0]) != 6 or len(lists[1]) not in (4, 6)
                            or any(len(set(map(normalize, opts))) != len(opts) or not 0 <= n < len(opts)
                                   for n, opts in zip(label, lists))):
                        raise ValueError(f"Invalid recorded choices or reference in {path}")
                    options.append(lists)
                    keys.append(tuple(opts[n] for n, opts in zip(label, lists)))
                    if responses:
                        answers.append([tuple(int(row[f"{k} Pred {j}"]) for k in fields) for j in range(1, 6)])
            if model == models[0]:
                if i == 0:
                    targets = keys
                orders.append(options)
            if options != orders[i] or keys != targets:
                raise ValueError(f"Archive readers disagree on the questions in {path}")
            if responses:
                trials[model].append(answers)
    exact, gold = [], []
    source = [tuple(map(set, r[2:4])) for r in english]
    if len(set(tuple(map(frozenset, opts)) for opts in source)) != len(source):
        raise ValueError("Source choices do not uniquely identify the question")
    for index, (order, target, row) in enumerate(zip(zip(*orders, strict=True), targets, english, strict=True)):
        opts = tuple(map(set, order[0]))
        if any(tuple(map(set, other)) != opts for other in order[1:]):
            raise ValueError("Options changed across archived orderings")
        same = opts == source[index]
        if same and target != row[4:]:
            raise ValueError("Mismatched key on identical options")
        if not same:
            possible = [i for i, other in enumerate(source)
                        if all(len(a) == len(b) and len(a - b) <= 1 for a, b in zip(opts, other))]
            if possible != [index]:
                raise ValueError("Ambiguous source for edited choices")
        exact.append(same)
        gold.append(tuple(v.index(key) for v, key in zip(order[0], target)))
    if sum(exact) != 193 or sum(t != row[4:] for t, row in zip(targets, english)) != 2:
        raise ValueError("Unexpected change in the matched set")
    return orders, exact, gold, trials


def questions(prompts, scene, subject, choices):
    emotions, causes = choices
    for i, emotion in enumerate((None, *emotions)):
        field = "Cause" if i else "Emotion"
        options = causes if i else emotions
        lines = "\n".join(f"({LETTERS[k]}) {v.strip()}" for k, v in enumerate(options))
        content = prompts["EU"][field]["en"].format(scenario=scene, subject=subject, choices=lines, emotions=emotion)
        content += prompts["no_cot"]["en"]
        if any(s in content for s in ("<|", "|>", "<think>", "</think>")):
            raise ValueError("Control marker in source question")
        text = (f"<|im_start|>system\n{prompts['System']['en']}<|im_end|>\n<|im_start|>user\n{content}"
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        yield text, LETTERS[:len(options)]


def answer(encoder, question):
    text, letters = question
    tokens, _ = query.tokens(encoder.tokenizer, text, letters)
    size = len(tokens)
    if not encoder.complete([tokens], LIMIT):
        return -1, LIMIT
    reply = encoder.tokenizer.decode(tokens[size:], skip_special_tokens=False)
    return score.letter(reply, len(letters)), len(tokens) - size + 1


def predict(encoder, batch, *, check=False):
    emotion, n = answer(encoder, batch[0])
    cause, m = answer(encoder, batch[1 + emotion]) if emotion >= 0 else (-1, 0)
    scores = [query.features(encoder, text, letters, check=check and i == 0)[1].tolist()
              for i, (text, letters) in enumerate(batch)]
    return dict(free=[emotion, cause], tokens=[n, m], emotion=scores[0], cause=scores[1:])


def checksum(data):
    return sha256(json.dumps(data, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def inference(questions_only, orders, prompts, encoder=None):
    root = ROOT / "local"
    root.mkdir(exist_ok=True)
    records = defaultdict(list)
    version = dict(protocol=digest(PROTOCOL), pins=digest(PINS), revision=REVISIONS["9B"], limit=LIMIT)
    for index, (scene, subject) in enumerate(questions_only):
        groups = [[list(questions(prompts, text, subject, order[index])) for order in orders]
                  for text in (scene, "")]
        signature = checksum([version, groups])
        path = root / f"{index:03}.json"
        if encoder is not None and not path.exists():
            data = [[predict(encoder, batch, check=(index % 20 == 0 and j == 0))
                     for j, batch in enumerate(group)] for group in groups]
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / path.name
                stage.write_text(json.dumps(dict(signature=signature, answers=data, digest=checksum(data)),
                                            allow_nan=False), encoding="utf-8")
                stage.replace(path)
            print("Checked", index + 1, "of", len(questions_only), flush=True)
        record = json.loads(path.read_bytes())
        if record["signature"] != signature or record["digest"] != checksum(record["answers"]):
            raise ValueError(f"Cached inputs or answers changed: {path}")
        for key, data in zip(("full", "blank"), record["answers"], strict=True):
            for entry in data:
                n, m = entry["tokens"]
                if not (1 <= n <= LIMIT and 0 <= m <= LIMIT and (m == 0) == (entry["free"][0] < 0)):
                    raise ValueError("Inconsistent free response status")
            records[key].append(data)
    return version | dict(decisions=checksum(records)), records


def inputs(directory, rows, orders, prompts):
    tokenizer = Tokenizer.from_file(str(verify(directory / "tokenizer.json", FILES["9B"]["tokenizer.json"])))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    scenes = {normalize(scene) for scene, _ in rows}
    for path in Path("data").rglob("*.tsv"):
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
                fields = ("previous", "text", "scene_a", "scene_b", "context", "remark", "reply")
                values = [row[k] for k in fields if row.get(k)]
                if row.get("previous") and row.get("text"):
                    values.append(row["previous"] + " " + row["text"])
                if any(normalize(v) in scenes for v in values):
                    raise ValueError(f"Scenario matches earlier writing in {path}")
    keys = []
    longest = 0
    for order in orders:
        for (scene, subject), choices in zip(rows, order, strict=True):
            for question in (scene, ""):
                for text, letters in questions(prompts, question, subject, choices):
                    tokens, _ = query.tokens(tokenizer, text, letters)
                    longest = max(longest, len(tokens))
                    keys.append(sha256(text.encode()).hexdigest())
    return dict(count=len(keys), longest=longest, prompts=sha256("".join(keys).encode()).hexdigest())


def historical(orders, trials, indices):
    first, voted = [], []
    audit = Counter(unpaired=0, orphan_causes=0, outside_list=0, parse_failures=0)
    for k in indices:
        single, majority = [], []
        for options, values in zip(orders, trials, strict=True):
            lists = options[k]
            attempts = values[k]
            winner = tuple(score.vote(col) for col in zip(*attempts, strict=True))
            audit["unpaired"] += winner not in attempts
            for e, c in attempts:
                if not (-1 <= e < 6 and -1 <= c < 6):
                    raise ValueError("Unknown archived answer code")
                audit["orphan_causes"] += e < 0 and 0 <= c < len(lists[1])
                audit["outside_list"] += c >= len(lists[1])
                audit["parse_failures"] += int(e == -1) + int(c == -1)
            for result, pair in ((single, attempts[0]), (majority, winner)):
                result.append(tuple(initial.index(opts[i]) if 0 <= i < len(opts) else -1
                                    for initial, opts, i in zip(orders[0][k], lists, pair, strict=True)))
        first.append(single)
        voted.append(majority)
    return first, voted, dict(audit)


def compare(rows, orders, gold, trials, records, indices, *, intervals):
    outcomes = defaultdict(list)
    audit = {}
    for k in indices:
        for condition, saved in records.items():
            for method, selected in score.predictions([order[k] for order in orders], saved[k]).items():
                if condition == "full" or method in ("free", "pooled_joint"):
                    outcomes[method if condition == "full" else f"blank/{method}"].append(selected)
    for name, saved in trials.items():
        outcomes[f"first/{name}"], outcomes[f"vote/{name}"], audit[name] = historical(orders, saved, indices)
    key = [gold[k] for k in indices]
    scenes = [normalize(rows[k][0]) for k in indices]
    measures, right = {}, {}
    for name, pairs in outcomes.items():
        measures[name], right[name] = score.summary(pairs, key)
    result = dict(targets=len(key), scenarios=len(set(scenes)), by_reader=measures, archive=audit)
    if intervals:
        archived = {k: v for k, v in right.items() if k.startswith(("first/", "vote/")) and not k.endswith("/random")}
        controls = ("greedy", "joint", "pooled_greedy", "pair_vote", "free", "blank/pooled_joint")
        result["free_gaps"] = score.gaps(scenes, right["free"], archived | {"blank/free": right["blank/free"]})
        result["pooled_gaps"] = score.gaps(scenes, right["pooled_joint"], {k: right[k] for k in controls})
        result["improved"] = all(r["simultaneous"][0] > 0 for r in result["pooled_gaps"].values())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "check", "read", "compare"))
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.action == "fetch":
        fetch()
    english, prompts, paths = source_rows()
    orders, exact, gold, trials = archive(english, paths, responses=args.action == "compare")
    rows = [r[:2] for r in english]
    print(sum(exact), "exact matches of", len(rows), "targets in four orders")
    if args.action != "fetch":
        verified = inputs(args.directory, rows, orders, prompts)
        print(verified, flush=True)
    if args.action == "read":
        inference(rows, orders, prompts, Encoder(args.directory, "9B"))
    elif args.action == "compare":
        version, data = inference(rows, orders, prompts)
        args = rows, orders, gold, trials, data
        matched = compare(*args, np.flatnonzero(exact), intervals=True)
        all_rows = compare(*args, range(len(rows)), intervals=False)
        write(ROOT / "comparison.json", dict(**version, inputs=verified, matched=matched, reconstruction=all_rows))
        for reader, result in matched["by_reader"].items():
            print(reader, result["correct"], "of", result["attempts"])
        print("Pooled joint decision passed:", matched["improved"])
