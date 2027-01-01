"""Ask about the reaction first and, independently, about the event first."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
from tokenizers import Tokenizer

from socialite import query
from socialite.assets import verify
from socialite.context import Encoder, FILES, REVISIONS
from training import emobench as eu, emobench_score as score, stakes


def inputs(rows):
    for row in rows:
        orders = stakes.orders(row)
        for field in ("opening_a", "opening_b", "ending"):
            text = row["ending"] if field == "ending" else row[field] + " " + row["ending"]
            batches = []
            for emotions, events in orders:
                forward = [stakes.question(text, row["name"], emotions)]
                forward.extend(stakes.question(text, row["name"], events, emotion=e) for e in emotions)
                reverse = [stakes.question(text, row["name"], events, reverse=True)]
                reverse.extend(stakes.question(text, row["name"], emotions, reverse=True, event=c) for c in events)
                groups = []
                for questions, n, m in ((forward, 6, 4), (reverse, 4, 6)):
                    group = []
                    for i, content in enumerate(questions):
                        if any(s in content for s in ("<|", "|>", "<think>", "</think>")):
                            raise ValueError("Unexpected control marker in fictional input")
                        prompt = (f"<|im_start|>system\n{stakes.SYSTEM}<|im_end|>\n<|im_start|>user\n{content}"
                                  "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
                        group.append((prompt, eu.LETTERS[:m if i else n]))
                    groups.append(group)
                batches.append(groups)
            key = eu.checksum([REVISIONS["9B"], eu.LIMIT, batches])
            yield row["id"], field, orders, batches, key


def check(rows, directory):
    tokenizer = Tokenizer.from_file(str(verify(directory / "tokenizer.json", FILES["9B"]["tokenizer.json"])))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    scenes = {eu.normalize(r[k] + " " + r["ending"]) for r in rows for k in ("opening_a", "opening_b")}
    for path in Path("data").rglob("*.tsv"):
        if path == stakes.WRITING:
            continue
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                values = [s for s in row.values() if s]
                if row.get("previous") and row.get("text"):
                    values.append(row["previous"] + " " + row["text"])
                if any(eu.normalize(s) in scenes for s in values):
                    raise ValueError(f"Story found in earlier data: {path}")
    count = longest = 0
    h = sha256()
    for _, _, _, batches, key in inputs(rows):
        h.update(key.encode())
        for groups in batches:
            for batch in groups:
                for text, alphabet in batch:
                    tokens, _ = query.tokens(tokenizer, text, alphabet)
                    count += 1
                    longest = max(longest, len(tokens))
    return dict(count=count, longest=longest, inputs=h.hexdigest())


def read(rows, directory):
    root = stakes.ROOT
    root.mkdir(parents=True, exist_ok=True)
    encoder = Encoder(directory, "9B")
    lines = []
    for i, (name, field, _, batches, key) in enumerate(inputs(rows)):
        path = root / f"{name}-{field}.json"
        if not path.exists():
            data = []
            for j, (forward, reverse) in enumerate(batches):
                check = i % 24 == 0 and j == 0
                answers = eu.predict(encoder, forward, check=check)
                answers["reverse"] = [query.features(encoder, text, letters, check=check and k == 0)[1].tolist()
                                      for k, (text, letters) in enumerate(reverse)]
                data.append(answers)
            record = dict(inputs=key, answers=data, digest=eu.checksum(data))
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                temp = Path(tmp) / path.name
                temp.write_text(json.dumps(record, allow_nan=False, separators=(",", ":")), encoding="utf-8")
                temp.replace(path)
            print("Read", i + 1, "of", len(rows) * 3, flush=True)
        line = path.read_text(encoding="utf-8")
        obj = json.loads(line)
        if obj["inputs"] != key or obj["digest"] != eu.checksum(obj["answers"]):
            raise ValueError(f"Different questions or damaged answers in {path}")
        lines.append(line)
    (root / "local.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def decisions(orders, replies):
    controls = score.predictions(orders, replies)
    picks = {name: answers[0] for name, answers in controls.items()}
    forward, reverse = [], []
    for i, ((emotions, events), entry) in enumerate(zip(orders, replies, strict=True)):
        n, m = entry["tokens"]
        if not (1 <= n <= eu.LIMIT and 0 <= m <= eu.LIMIT and (m == 0) == (entry["free"][0] < 0)):
            raise ValueError("Invalid free answer length")
        first, *given_event = entry["reverse"]
        if np.shape(first) != (4,) or np.shape(given_event) != (4, 6):
            raise ValueError("Missing event-first scores")
        a = score.probability(entry["emotion"])[:, None] * score.probability(entry["cause"])
        b = score.probability(first)[:, None] * score.probability(given_event)
        if not i:
            cause = int(np.argmax(first))
            picks["reverse_greedy"] = (int(np.argmax(given_event[cause])), cause)
        idx = np.ix_([emotions.index(e) for e in orders[0][0]], [events.index(c) for c in orders[0][1]])
        forward.append(a[idx])
        reverse.append(b.T[idx])
    left = np.mean(forward, axis=0)
    right = np.mean(reverse, axis=0)
    if score.pair(left) != picks["pooled_joint"]:
        raise ValueError("Forward table disagrees with the matched baseline")
    picks["reverse"] = score.pair(right)
    picks["combined"] = score.pair((left + right) / 2)
    return picks


def replay(rows, path):
    methods = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for (_, field, orders, _, key), line in zip(inputs(rows), f, strict=True):
            entry = json.loads(line)
            if entry["inputs"] != key or entry["digest"] != eu.checksum(entry["answers"]):
                raise ValueError("Changed local question or answer")
            selected = decisions(orders, entry["answers"])
            if field == "ending":
                methods["ending"].extend([selected["combined"]] * 2)
            else:
                for name, pair in selected.items():
                    methods[name].append(pair)
    return methods
