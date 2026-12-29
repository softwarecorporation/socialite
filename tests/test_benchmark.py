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
from training.calls import answers, binary, metrics, ordered
from training.data import Turn
from training.evaluate import compare, summarize, utility


class BenchmarkTests(unittest.TestCase):
    def test_binary_call_comparison_weights_classes_equally_and_requires_every_answer(self):
        gold = np.array([True, False, False, False])
        # Neither joke nor sarcasm wins on its own in the first example.
        probabilities = np.zeros((4, len(INTENTS)))
        probabilities[:, :3] = [[0.45, 0.23, 0.32], [0.6, 0.3, 0.1], [0.4, 0.55, 0.05], [0.9, 0.05, 0.05]]
        calls = binary(probabilities)
        np.testing.assert_array_equal(calls, [True, False, True, False])
        reference = answers("003 S\n004 S\n001 J\n002 S\n", 4)
        result = metrics(gold, calls, reference)
        self.assertAlmostEqual(result["balanced"], 5 / 6)
        self.assertEqual((result["gained"], result["lost"], result["difference_pp"]), (0, 1, -16.67))
        self.assertEqual(metrics(gold, ~gold, reference)["paired_95_pp"], [-100, -100])
        for bad in ("001 S", "001 J\n001 S", "001 S\n002 ?", "002 J\n003 S"):
            with self.assertRaises(ValueError):
                answers(bad, 2)

    def test_history_sessions_hide_the_other_reading_and_resample_whole_pairs(self):
        rows = ordered("contrast/history")
        half = len(rows) // 2
        self.assertEqual(len({r.text for r in rows[:half]}), 80)
        self.assertEqual({r.text for r in rows[:half]}, {r.text for r in rows[half:]})
        gold = np.array([True, False, False, True])
        pairs = np.array([[0, 2], [1, 3]])
        # Two wins and two losses, but the systems tie on each whole scenario.
        result = metrics(gold, np.ones(4, bool), np.zeros(4, bool), pairs)
        self.assertEqual(result["paired_95_pp"], [0, 0])
        self.assertEqual(result["both_correct"], 0)
        self.assertEqual(metrics(gold, gold, pairs=pairs)["both_correct"], 2)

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
