"""Prepare Google's fixed splits and training-only rater fractions for local use."""

import csv
import hashlib
import tempfile
from pathlib import Path

import numpy as np

from socialite.affect import LABELS
from socialite.assets import CACHE, download, verify

ROOT = CACHE / "goemotions"
REVISION = "7951440944924ac61b6e2f9a2a3c715834005c40"
CONSENSUS = "4ba084dc24ff7af434d45bd9ccb86bc5639a05706c8d9081e5020ff541bd135a"
DISPUTED = "bbf0614b8cf2e23112c51b292c4153730501db390b6bf416fe961e95290f941d"
SPLITS = {"train": 43410, "dev": 5426, "test": 5427}
FILES = {
    "emotions.txt": "45c3ef86782d2a4d7fedcd6d8c111aa0d0e94720689bd164fac94fefb4495a89",
    "train.tsv": "1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5",
    "dev.tsv": "575489c079c9de1097062a01738f998590d6b7ead66dd1c9fd1d2ba01fd8bc62",
    "test.tsv": "0587b2dd8b27b97352adbfc3fb083d46005c8946657fdc2b1ca8b1cc7f1f8be4",
}
RATINGS = (
    (1593104334878780, "cac049036bad5d68d1081f72b65f2cc51e4df82af05e3e22cfa747051cac1af3"),
    (1593104334401872, "f699ecc5aa425c1720c1d02475f1e41815244b680bd75b282eb770d2c76cd84d"),
    (1593104334999779, "467f1e7191af00f2e76cc7f425885c2dc304bea8aff284b10e8c460d22f2e1af"),
)


def rows(split):
    name = f"{split}.tsv"
    path = verify(ROOT / name, FILES[name])
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.reader(stream, delimiter="\t")


def fingerprint(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).digest()


def examples(split):
    """Keep every test row. Remove repeated text from the earlier partitions, never the later one."""
    following = {"train": ("dev", "test"), "dev": ("test",), "test": ()}
    later = {fingerprint(text) for other in following[split] for text, _, _ in rows(other)}
    kept = (row for row in rows(split) if fingerprint(row[0]) not in later)
    texts, labels, ids = zip(*kept)
    targets = np.zeros((len(texts), len(LABELS)), dtype=bool)
    for target, encoded in zip(targets, labels, strict=True):
        target[[int(i) for i in encoded.split(",")]] = True
    return texts, ids, targets


def disputed():
    """Comments outside all three official splits. No label received two votes."""
    with np.load(verify(ROOT / "disputed.npz", DISPUTED), allow_pickle=False) as data:
        return data["texts"].tolist(), data["votes"] / data["counts"][:, None]


def count_votes(split):
    """Reconstruct one split at a time. Only training can use comments outside all splits."""
    texts, ids, hard = examples(split)
    index = {key: i for i, key in enumerate(ids)}
    votes = np.zeros(hard.shape, dtype=np.int16)
    counts = np.zeros(len(ids), dtype=np.int16)
    seen, official = set(), set()
    for name, size in SPLITS.items():
        keys = set()
        for text, _, key in rows(name):
            if key in seen or key in keys:
                raise ValueError(f"Repeated comment ID: {name}")
            keys.add(key)
            official.add(fingerprint(text))
        if len(keys) != size:
            raise ValueError(f"Unexpected comment count: {name}")
        seen.update(keys)
    other = {}
    raw = "https://storage.googleapis.com/gresearch/goemotions/data/full_dataset"
    for part, (generation, sha) in enumerate(RATINGS, 1):
        # Each original file also contains account metadata. Never retain it or join it to a reading.
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = download(f"{raw}/goemotions_{part}.csv?generation={generation}", Path(tmp) / "votes.csv", sha)
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader)
                if header[9:] != list(LABELS) or header[1] != "id" or header[8] != "example_very_unclear":
                    raise ValueError("Unexpected original annotation schema")
                for row in reader:
                    text, key = row[:2]
                    if row[8].lower() == "true" or (key not in index and (split != "train" or key in seen)):
                        continue
                    rating = np.array(row[9:], dtype=np.int16)
                    if not rating.any():
                        continue
                    if key not in seen:
                        if fingerprint(text) not in official:
                            other.setdefault((key, text), []).append(rating)
                        continue
                    i = index[key]
                    if text != texts[i]:
                        raise ValueError(f"Raw and filtered comments differ at {split} row {i}")
                    votes[i] += rating
                    counts[i] += 1
    if not np.array_equal(votes >= 2, hard) or np.any(counts < 2) or np.any(votes > counts[:, None]):
        raise ValueError(f"Rater agreement does not reproduce the official {split} labels")
    return votes, counts, other


def prepare():
    url = f"https://raw.githubusercontent.com/google-research/google-research/{REVISION}/goemotions/data"
    for name, sha in FILES.items():
        download(f"{url}/{name}", ROOT / name, sha)
    if (ROOT / "emotions.txt").read_text().splitlines() != list(LABELS):
        raise ValueError("GoEmotions labels do not match the reader")
    votes, counts, other = count_votes("train")
    np.savez(ROOT / "ratings.npz", votes=votes, counts=counts)
    extra = [(text, np.sum(rs, axis=0), len(rs)) for (_, text), rs in sorted(other.items()) if len(rs) >= 2]
    extra_text, extra_votes, extra_counts = zip(*(row for row in extra if row[1].max() == 1))
    np.savez(ROOT / "disputed.npz", texts=extra_text, votes=extra_votes, counts=extra_counts)
    print(len(counts), "training comments with", int(counts.sum()), "ratings;", len(examples("dev")[0]), "development")
    print(len(extra_text), "additional training comments with", sum(extra_counts), "ratings without consensus")


if __name__ == "__main__":
    prepare()
