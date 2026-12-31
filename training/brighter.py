"""Measure transfer to a second set of English judgments. Never fit on these examples."""

from collections import Counter

import numpy as np

from socialite.affect import LABELS
from socialite.assets import download, verify
from training.goemotions import ROOT, SPLITS, disputed, fingerprint, rows

REVISION = "419566ac8f46f951b51584be36c13e5363008144"
BASE = f"https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories/resolve/{REVISION}/eng"
FILES = {
    "train": (2764, "b6d668f4bc0081c22e5b4be0679498709676acbf6288a2d81037ab01ac1e28f8"),
    "dev": (230, "82e6a08eebef0c1cf2b6fc30497b746b38566686e1468e1ff03c052c52c037ca"),
    "test": (5528, "d2ffa29d9f55227c4630a6287f1ac76325047abf2c21d7431e04190cc22c3548"),
}
# Google's GoEmotions ekman_mapping.json, excluding neutral.
GROUPS = {
    "anger": ("anger", "annoyance", "disapproval"),
    "disgust": ("disgust",),
    "fear": ("fear", "nervousness"),
    "joy": ("joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism", "relief", "pride",
            "admiration", "desire", "caring"),
    "sadness": ("sadness", "disappointment", "embarrassment", "grief", "remorse"),
    "surprise": ("surprise", "realization", "confusion", "curiosity"),
}


def table(split, columns):
    import pyarrow.parquet as parquet

    count, sha = FILES[split]
    path = verify(ROOT / "brighter" / f"{split}.parquet", sha)
    data = parquet.read_table(path, columns=columns, use_threads=False)
    if split in ("train", "dev"):
        # English leaves unannotated categories such as disgust entirely blank.
        data = data.drop([name for name in columns if name in GROUPS and data[name].null_count == count])
    if len(data) != count or any(c.null_count for c in data.columns):
        raise ValueError(f"Invalid BRIGHTER {split} split")
    return data.to_pydict()


def inputs():
    """Drop verbatim GoEmotions overlaps using text alone, before any predictions."""
    known = {fingerprint(t) for split in SPLITS for t, _, _ in rows(split)}
    known.update(map(fingerprint, disputed()[0]))
    texts = table("test", ["text"])["text"]
    keep = np.array([fingerprint(t) not in known for t in texts])
    return [text for text, ok in zip(texts, keep, strict=True) if ok], keep


def targets(keep):
    # Determine the annotated categories from the source training split, not test performance.
    train = table("train", list(GROUPS))
    names = [name for name, values in train.items() if set(values) == {0, 1}]
    data = table("test", names)
    values = np.array([data[name] for name in names]).T
    if not names or not np.isin(values, [0, 1]).all():
        raise ValueError("Unexpected BRIGHTER emotion annotations")
    return names, values[keep].astype(bool)


def collapse(values, names):
    """A group is present if any of its fine labels is present; rank by the largest score."""
    return np.stack([values[:, [LABELS.index(fine) for fine in GROUPS[name]]].max(axis=1) for name in names], axis=1)


if __name__ == "__main__":
    for name, (_, sha) in FILES.items():
        download(f"{BASE}/{name}-00000-of-00001.parquet", ROOT / "brighter" / f"{name}.parquet", sha)
    for name in ("train", "dev"):
        print(name, {label: dict(Counter(values)) for label, values in table(name, list(GROUPS)).items()})
    texts, kept = inputs()
    print(len(texts), "transfer examples;", int((~kept).sum()), "overlaps removed")
