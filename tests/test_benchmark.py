import json
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from socialite import INTENTS
from socialite.assets import ADAPTER, CACHE, FILES, assemble, digest
from training.data import Turn
from training.evaluate import compare, summarize, utility


class BenchmarkTests(unittest.TestCase):
    def test_published_weights_follow_the_frozen_development_choice(self):
        manifest = json.loads(Path("benchmarks/selection.json").read_text())
        self.assertEqual(manifest["protocol_sha256"], digest(Path("training/protocol.md")))
        self.assertEqual(manifest["upstream_sha256"], FILES)
        self.assertEqual(manifest["data_sha256"], {str(p): digest(p) for p in Path("data").glob("*.tsv")})
        finalists = manifest["finalists"]
        for name, trial in finalists.items():
            fits = trial["fits"]
            self.assertEqual([r["seed"] for r in fits], [42, 43, 44], name)
            self.assertEqual(trial["mean_score"], round(statistics.mean(utility(r) for r in fits), 4), name)
        winner = min(finalists, key=lambda k: (-finalists[k]["mean_score"], finalists[k]["graph_bytes"]))
        self.assertEqual(manifest["selected"], winner)
        self.assertEqual(manifest["package_seed"], 42)
        self.assertEqual(finalists[winner]["fits"][0]["branch_sha256"], digest(ADAPTER))
        self.assertEqual(manifest["reference"][0]["seed"], 42)
        self.assertEqual(manifest["reference"][0]["branch_sha256"], digest(Path("benchmarks/mean.onnx")))

    def test_published_comparison_replays_on_cpu(self):
        public = Path("benchmarks")
        with tempfile.TemporaryDirectory() as tmp:
            graph = Path(tmp) / "mean.onnx"
            cases = Path(tmp) / "readings.json"
            assemble(CACHE, public / "mean.onnx", graph)
            run = subprocess.run([sys.executable, "-m", "training.evaluate", "--reference", graph,
                                  "--readings", cases], stdout=subprocess.PIPE, check=True)
            actual = json.loads(cases.read_text(encoding="utf-8"))

        published = json.loads((public / "readings.json").read_text(encoding="utf-8"))
        for row, expected in zip(actual.pop("cases"), published.pop("cases"), strict=True):
            self.assertEqual(row, expected)
        self.assertEqual(actual, published)  # source and graph digests

        result = json.loads(run.stdout)
        summary = json.loads((public / "test.json").read_text(encoding="utf-8"))
        self.assertEqual(result["comparison"], summary["comparison"])
        for reader in ("reader", "reference"):
            for key in ("context_effect", "masked_reply_switch_both", "solved_only_with_reply", "by_label"):
                self.assertEqual(result[reader][key], summary[reader][key], (reader, key))

    def test_resampling_keeps_both_switches_together_and_notes_are_not_questions(self):
        rows = [
            Turn("cross-1", "Which repair can you do?", "I can patch a tyre.", "literal"),
            Turn("cross-1", "Any tricks for a tired drummer?", "I can patch a tyre.", "joke"),
            Turn("cross-1", "Which repair can you do?", "I can keep a beat.", "joke"),
            Turn("cross-1", "Any tricks for a tired drummer?", "I can keep a beat.", "literal"),
            Turn("notes-1", "", "My last exam is tomorrow.", "literal"),
            Turn("notes-1", "", "I'm anxious about my last exam.", "emotion"),
        ]
        direct, joke, feeling = map(INTENTS.index, ("literal", "joke", "emotion"))
        new = np.array([direct, joke, direct, direct, -1, feeling])
        old = np.array([joke, joke, joke, joke, direct, feeling])
        summary = summarize(rows, new, np.array([-1, direct]))
        self.assertEqual((summary["switch_both"], summary["switch_pairs"]), (1, 2))
        self.assertEqual(summary["reply_pairs"], 0)
        self.assertEqual((summary["correct"], summary["wrong"], summary["unknown"]), (4, 1, 1))
        self.assertEqual(utility(summary), 4.5)

        # Each source contains just one scenario. Resampling individual rows
        # instead would produce a spread and split the two switches apart.
        comparison = compare(rows, new, old)
        self.assertEqual((comparison["gained"], comparison["lost"]), (2, 2))
        self.assertEqual(comparison["paired_95_pp"], [0, 0])
        self.assertEqual(comparison["switch_both_95_counts"], [1, 1])
        self.assertEqual(comparison["false_literal_95_counts"], [1, 1])
