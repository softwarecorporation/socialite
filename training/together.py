"""Change one outcome and check whether the reader leaves the other person's reaction alone."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from socialite import affect
from socialite.assets import CACHE, digest
from socialite.context import Encoder, REVISIONS
from training import scene
from training.scene_score import LABELS, POSITIVE, normalized, targets
from training.replay import write

WRITING = Path("data/affect/together.tsv")
FIELDS = ("id", "fixed", "changing", "constant", "first", "second", "scene_a", "scene_b")
ROOT = scene.ROOT / "together"
LETTERS = "ABCDEFGHIJ"


def writing(path=WRITING):
    with path.open(encoding="utf-8", newline="") as f:
        table = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        if tuple(table.fieldnames or []) != FIELDS:
            raise ValueError("Incorrect scene columns")
        pairs = sorted(table, key=lambda r: r["id"])
    writers = {r["id"][:-2] for r in pairs}
    if (len(writers) != 8 or len(pairs) != 40
            or {r["id"] for r in pairs} != {f"{w}{j:02}" for w in writers for j in range(1, 6)}):
        raise ValueError("Expected five pairs per writing session")
    fixed, changed, rows = Counter(), Counter(), []
    for r in pairs:
        a, b, c = r["constant"], r["first"], r["second"]
        if (None in r or len({a, b, c}) != 3 or (b in POSITIVE) == (c in POSITIVE)
                or normalized(r["fixed"]) == normalized(r["changing"])):
            raise ValueError(f"Inconsistent roles or emotions: {r['id']}")
        fixed[a] += 1
        changed.update([b, c])
        for sentence, label in ((r["scene_a"], b), (r["scene_b"], c)):
            if any(not r[k].strip() or r[k] not in sentence for k in ("fixed", "changing")):
                raise ValueError(f"Missing person in scene {r['id']}")
            rows.append(dict(id=r["id"], sentence=sentence, agent_a_role=r["fixed"], agent_b_role=r["changing"],
                             human_gold_a=a, human_gold_b=label))
    if (fixed != Counter(LABELS * 4) or changed != Counter(LABELS * 8)
            or len({normalized(r["sentence"]) for r in rows}) != 80):
        raise ValueError("Expected 80 distinct scenes and balanced roles")
    return rows


def order(rows, packet):
    # Both people in one version stay in one packet. Hide which person changes.
    def key(i):
        return sha256(f"together:{rows[i // 2]['id']}:{i % 4}".encode()).digest()

    indices = []
    for start in range(0, len(rows), 2):
        first = sha256(f"packet:{rows[start]['id']}".encode()).digest()[0] % 2
        version = start if packet == first else start + 1
        indices.extend((2 * version, 2 * version + 1))
    return sorted(indices, key=key)


def questions(rows, packet):
    header = (f"{scene.ASK} Each numbered question stands alone. Return each three-digit number, a space "
              "and one letter. Give one answer per line.\n\n")
    lines = []
    for j, i in enumerate(order(rows, packet), 1):
        r = rows[i // 2]
        a, b = ("a", "b") if i % 2 == 0 else ("b", "a")
        data = dict(scene=r["sentence"], target=r[f"agent_{a}_role"], other=r[f"agent_{b}_role"])
        lines.append(f"{j:03} {json.dumps(data, ensure_ascii=False)}\n")
    return header + "".join(lines)


def outside(rows, folder):
    result = np.full(len(rows) * 2, -1, int)
    for packet in range(2):
        keys = order(rows, packet)
        answers = (folder / f"{packet + 1}.txt").read_text().splitlines()
        for answer in answers:
            number, choice = answer.split()
            if (len(number) != 3 or not number.isascii() or not number.isdigit() or not 1 <= int(number) <= len(keys)
                    or len(choice) != 1 or choice not in LETTERS):
                raise ValueError(f"Invalid answer in {folder}")
            i = keys[int(number) - 1]
            if result[i] >= 0:
                raise ValueError(f"Duplicate answer in {folder}")
            result[i] = LETTERS.index(choice)
    if (result < 0).any():
        raise ValueError(f"Incomplete answers in {folder}")
    return result


def local(rows, encoder=None):
    x = scene.states("together", rows, encoder)
    original = ROOT / "original.npz"
    if encoder is not None:
        head = affect.load(affect.WEIGHTS, REVISIONS["9B"])
        columns = [affect.LABELS.index(k) for k in LABELS]
        values = np.concatenate([affect.predict(encoder, [r["sentence"]], head) for r in rows])[:, columns]
        np.savez(original, scores=values, source=digest(WRITING), weights=digest(affect.WEIGHTS))
    with np.load(original, allow_pickle=False) as data:
        if str(data["source"]) != digest(WRITING) or str(data["weights"]) != digest(affect.WEIGHTS):
            raise ValueError("Changed scenes or original classifier")
        scores = dict(original=np.repeat(data["scores"], 2, axis=0), direct=x[:, -10:])
    with np.load(scene.WEIGHTS, allow_pickle=False) as w:
        for k in scene.WIDTHS:
            scores[k] = np.einsum("ij,jk->ik", scene.view(k, x), w[k]) + w[k + "_bias"]
    if any(a.shape != (160, 10) or not np.isfinite(a).all() for a in scores.values()):
        raise ValueError("Missing local scores")
    return {k: v.argmax(1) for k, v in scores.items()}, sha256(x.tobytes()).hexdigest()


def compare(rows, readers, selected):
    gold = targets(rows).reshape(40, 2, 2)
    sign = np.array([label in POSITIVE for label in LABELS])
    same = sign[gold[:, :, 0]] == sign[gold[:, :, 1]]
    if not np.all(same.sum(1) == 1):
        raise ValueError("Expected exactly one same-sign scene in every pair")
    results, pairs = {}, {}
    for name, pred in readers.items():
        if pred.shape != (160,) or (pred < 0).any() or (pred >= 10).any():
            raise ValueError(f"Incomplete answers: {name}")
        answer = pred.reshape(gold.shape)
        hit = answer == gold
        complete = hit.all(2)
        pairs[name] = complete.all(1).astype(int)
        opposite = sign[answer[:, :, 0]] != sign[answer[:, :, 1]]
        results[name] = dict(correct=int(hit.sum()), same=int(complete[same].sum()),
                             opposite=int(complete[~same].sum()), pairs=int(pairs[name].sum()),
                             fixed=int(hit[:, :, 0].all(1).sum()), changing=int(hit[:, :, 1].all(1).sum()),
                             unstable=int((answer[:, 0, 0] != answer[:, 1, 0]).sum()),
                             forced_opposites=int(opposite[same].sum()), decisions="".join(LETTERS[i] for i in pred))
    draws = np.random.default_rng(1776).integers(0, 8, (10000, 8))
    tail = .025 / (len(readers) - 1)
    gaps = {}
    for name, hit in pairs.items():
        if name == selected:
            continue
        by_writer = (pairs[selected] - hit).reshape(8, 5).sum(1)
        samples = by_writer[draws].sum(1) / 40
        omit = (by_writer.sum() - by_writer) / 35
        gaps[name] = dict(delta=float(by_writer.sum() / 40), writers=by_writer.tolist(),
                          interval=np.quantile(samples, [.025, .975]).tolist(),
                          simultaneous=np.quantile(samples, [tail, 1 - tail]).tolist(),
                          omit_writer=[float(omit.min()), float(omit.max())])
    gap = gaps["direct"]
    checks = {k: results[selected][k] >= results["direct"][k] for k in ("same", "opposite")}
    checks.update(interval=gap["interval"][0] > 0, omit_writer=gap["omit_writer"][0] > 0)
    return dict(labels=list(LABELS), selected=selected, readers=results, gaps=gaps,
                checks=checks, qualifies=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("questions", "extract", "compare"))
    parser.add_argument("--selection")
    parser.add_argument("--batch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--directory", type=Path, default=CACHE / "context")
    parser.add_argument("--answers", type=Path, default=Path("benchmarks/affect/together/answers"))
    args = parser.parse_args()
    rows = writing()
    if args.action == "questions":
        print(questions(rows, args.batch - 1), end="")
    else:
        if not args.selection:
            parser.error("Supply the frozen CHIARO --selection SHA-256")
        record = scene.frozen(args.selection)
        if args.action == "extract":
            local(rows, Encoder(args.directory, "9B"))
        else:
            decisions, states = local(rows)
            sources = dict(states=states, writing=digest(WRITING), selection=args.selection,
                           requests=[sha256(questions(rows, i).encode()).hexdigest() for i in (0, 1)])
            for folder in sorted(args.answers.iterdir()):
                if not folder.is_dir():
                    continue
                if folder.name in decisions or folder.name in sources:
                    raise ValueError(f"Repeated reader: {folder.name}")
                decisions[folder.name] = outside(rows, folder)
                sources[folder.name] = [digest(folder / f"{i}.txt") for i in (1, 2)]
            report = compare(rows, decisions, record["selected"])
            write(ROOT / "comparison.json", dict(sha256=sources, **report))
            for k, r in report["readers"].items():
                print(k, r["correct"], r["pairs"], r["same"], r["opposite"], r["unstable"])
            print(report["checks"])
