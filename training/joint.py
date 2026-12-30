"""Export anonymous questions and recount the two local readers and complete outside comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

from socialite import signals
from socialite.assets import CACHE, digest
from socialite.context import FILES, REVISIONS, ContextReader
from training import exam, interpretations, projection
from training.replay import write
from training.signals import cases, compare, run, score

PASSAGES = Path("data/affect/test.tsv")
PUBLISHED = Path("benchmarks/affect/passages")
READERS = ("original", "socialite")
OUTPUT = CACHE / "affect/passages"


def predict(name, directory):
    reader = ContextReader(directory)
    if name == "socialite":
        reader = projection.ProjectedReader(reader)
        study = json.loads((PUBLISHED.parent / "projection.json").read_bytes())
        if (study["selected"] != "projected-conservative" or reader.guard != study["guard"]
                or reader.digest != study["reader_sha256"]):
            raise ValueError("The selected evidence reader changed")
    record = run(reader, PASSAGES)
    if name == "socialite":
        record.update(evidence_sha256=reader.digest, guard=reader.guard)
    write(OUTPUT / f"{name}.json", record)


def local(directory):
    rows = cases(PASSAGES)
    records = {}
    for name in READERS:
        record = json.loads((directory / f"{name}.json").read_text())
        if (record["revision"] != REVISIONS["9B"] or record["upstream_sha256"] != FILES["9B"]
                or record["instructions"] != signals.INSTRUCTIONS or record["limit"] != signals.LIMIT
                or record["split_sha256"] != digest(PASSAGES)):
            raise ValueError(f"Changed model, passages or instructions: {name}")
        checked = compare(rows, record["answers"], record["repeated_without_previous"])
        for key, result in checked.items():
            if record[key] != result:
                raise ValueError(f"Changed scores: {name}, {key}")
        records[name] = record
    return rows, records


def compare_readings(rows, records, outside):
    groups = list(exam.batches(rows))
    questions = [hashlib.sha256(exam.questions(rows, batch).encode()).hexdigest() for batch in groups]
    summary = {name: record["results"] for name, record in records.items()}
    without_previous = {name: record["without_previous"] for name, record in records.items()}
    manifest = {}
    for folder in sorted(d for d in outside.iterdir() if d.is_dir()):
        paths = [folder / f"{i}.txt" for i in range(1, len(groups) + 1)]
        if folder.name in summary or set(folder.glob("*.txt")) != set(paths):
            raise ValueError(f"Duplicate or incomplete outside response: {folder.name}")
        answers = {}
        for path, group in zip(paths, groups, strict=True):
            answers.update(exam.responses(rows, group, path.read_text(encoding="utf-8")))
        summary[folder.name] = score(rows, answers)
        manifest[folder.name] = [digest(path) for path in paths]
    differences = exam.gaps(rows, summary)
    return dict(questions_sha256=questions, responses_sha256=manifest, results=summary,
                without_previous=without_previous, gaps=differences,
                structural_advance=exam.advances(summary, differences))


def check_interpretations(rows, records, directory):
    entries, first, second = {}, {}, {}
    readings = {name: section["answers"] for name, section in records.items()}
    hashes = []
    for i, (packet, body) in enumerate(interpretations.packets(rows, readings), 1):
        hashes.append(hashlib.sha256(body.encode()).hexdigest())
        entries.update(packet)
        for dest, tag in ((first, "a"), (second, "b")):
            raw = (directory / f"{i}-{tag}.tsv").read_text(encoding="utf-8")
            dest.update(interpretations.parse(packet, raw))
    disputes = {k: entries[k] for k in entries if first[k][0] != second[k][0]}
    resolved = interpretations.parse(disputes, (directory / "resolved.tsv").read_text(encoding="utf-8"))
    return dict(packets_sha256=hashes, **interpretations.summarize(entries, first, second, resolved))


def replay(directory):
    rows, records = local(directory)
    counts = compare_readings(rows, records, directory / "answers")
    audit = check_interpretations(rows, records, directory / "reviews")
    return dict(split_sha256=digest(PASSAGES), **counts, interpretation_review=audit,
                qualifies=counts["structural_advance"] and not audit["added"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*READERS, "questions", "claims", "replay"))
    parser.add_argument("--batch", type=int)
    parser.add_argument("--directory", type=Path, default=PUBLISHED)
    parser.add_argument("--decoder", type=Path, default=CACHE / "context")
    args = parser.parse_args()
    if args.action in READERS:
        predict(args.action, args.decoder)
    elif args.action == "replay":
        write(OUTPUT / "comparison.json", replay(args.directory))
    else:
        if args.action == "questions":
            rows = cases(PASSAGES)
            packets = [exam.questions(rows, batch) for batch in exam.batches(rows)]
        else:
            rows, records = local(args.directory)
            readings = {name: record["answers"] for name, record in records.items()}
            packets = [content for _, content in interpretations.packets(rows, readings)]
        if args.batch is None or not 1 <= args.batch <= len(packets):
            parser.error(f"Supply a --batch number from 1 to {len(packets)}")
        print(packets[args.batch - 1], end="")
