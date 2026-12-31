import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from socialite import affect
from socialite.affect import LABELS
from socialite.assets import digest
from socialite.context import REVISIONS
from training import choice_fusion, choice_replay, eight
from training.affect import average_precision, calibrate, comparison, decisions
from training.brighter import GROUPS, collapse
from training.specialists import MODELS, load, save


class EmotionTests(unittest.TestCase):
    def test_published_cutoffs_match_the_local_reader(self):
        calibration = json.loads(Path("benchmarks/affect/calibration.json").read_bytes())
        revisions = {name: meta[1] for name, meta in MODELS.items()} | {"socialite": digest(affect.WEIGHTS)}
        self.assertEqual({k: v["revision"] for k, v in calibration.items()}, revisions)
        head = affect.load(affect.WEIGHTS, REVISIONS["9B"])
        np.testing.assert_array_equal(head["thresholds"], calibration["socialite"]["thresholds"])

    def test_eight_choices_replay_from_writing_and_first_answers(self):
        directory = Path("benchmarks/affect")
        report = json.loads((directory / "eight-eight.json").read_bytes())
        sources = report.pop("sha256")
        rows = eight.writing()
        questions = eight.questions([row["text"] for row in rows])
        self.assertEqual(digest(eight.FICTION), sources["writing"])
        self.assertEqual(hashlib.sha256(questions.encode()).hexdigest(), sources["questions"])

        choices = {}
        for name in ("tone", "qwen", *MODELS, "socialite"):
            codes = report["readers"][name]["decisions"]
            choices[name] = np.array([eight.LETTERS.index(c) for c in codes])
        for path in sorted((directory / "answers").glob("*.txt")):
            self.assertNotIn(path.stem, choices)
            self.assertEqual(digest(path), sources[path.stem])
            choices[path.stem] = eight.answers(path.read_text(), len(rows))
        expected = np.array([eight.CHOICES.index(row["label"]) for row in rows])
        writers = [row["id"][:-2] for row in rows]
        forms = np.array([row["form"] for row in rows])
        self.assertEqual(eight.summarize(expected, writers, choices, forms), report)

        followup = directory / "choice-fusion"
        fit = json.loads((followup / "selection.json").read_bytes())
        trial = json.loads((followup / "eight.json").read_bytes())
        self.assertTrue(fit["qualifies"] and all(fit["criteria"].values()))
        self.assertEqual(trial["sha256"], dict(sources, selection=digest(followup / "selection.json")))
        for name in fit["fits"]:
            self.assertNotIn(name, choices)
            choices[name] = np.array([eight.LETTERS.index(c) for c in trial["readers"][name]["decisions"]])
        self.assertEqual(eight.summarize(expected, writers, choices, forms)["readers"], trial["readers"])
        self.assertEqual(choice_replay.paired(expected, writers, choices), trial["gaps"])

    def test_choice_calibration_can_combine_weak_clues_despite_a_frequent_answer(self):
        # One reading identifies a pair of labels. The other picks a side of each pair.
        labels = np.arange(8)
        pairs = labels[:, None] // 2 == labels // 2
        sides = labels[:, None] % 2 == labels % 2
        views = np.stack((100 * pairs, 0.02 * sides), axis=-1)
        gold = np.repeat(labels, [1, 1, 1, 1, 1, 1, 12, 1])
        weighted = choice_fusion.optimize(views[gold], gold, balanced=True)
        ordinary = choice_fusion.optimize(views[gold], gold, balanced=False)
        weak = 0.01 * views[[5, 2, 1]]
        np.testing.assert_array_equal(choice_fusion.apply(weak, weighted), [5, 2, 1])
        np.testing.assert_array_equal(choice_fusion.apply(weak, ordinary), [6, 6, 6])

    def test_transfer_counts_any_member_but_never_neutral(self):
        self.assertCountEqual([k for group in GROUPS.values() for k in group], LABELS[:-1])
        scores = np.zeros((2, len(LABELS)))
        scores[0, LABELS.index("neutral")] = 1
        scores[1, LABELS.index("sadness")] = 0.2
        scores[1, LABELS.index("grief")] = 0.7
        scores[1, LABELS.index("annoyance")] = 0.45
        names = ["sadness", "anger", "joy"]
        np.testing.assert_array_equal(collapse(scores, names), [[0, 0, 0], [0.7, 0.45, 0]])
        np.testing.assert_array_equal(collapse(scores >= 0.5, names), [[0, 0, 0], [1, 0, 0]])

    def test_tied_scores_keep_both_comments_at_the_cutoff(self):
        truth = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=bool)
        scores = np.array([[0.9, 0.1], [0.6, 0.35], [0.6, 0.2], [0.4, 0.05]])
        chosen = scores >= calibrate(truth, scores)
        np.testing.assert_array_equal(chosen, [[1, 0], [1, 1], [1, 1], [0, 0]])
        np.testing.assert_allclose(average_precision(truth, scores), [1 / 2 + 1 / 3, 1])
        report = decisions(truth, chosen)
        self.assertAlmostEqual(report["macro"], 0.9)
        self.assertAlmostEqual(report["micro"], 8 / 9)
        self.assertEqual(report["exact"], 3)

    def test_paired_gaps_keep_duplicate_comments_together(self):
        # One repeated input with two different annotations. Sampling the rows apart widens the interval.
        gold = np.array([[True], [False]])
        readers = {"other": np.zeros_like(gold), "socialite": np.ones_like(gold)}
        result = comparison(["How nice!", " how NICE! "], gold, readers, draws=200)["other"]
        self.assertEqual(result["delta"], 2 / 3)
        self.assertEqual(result["interval"], [2 / 3, 2 / 3])

    def test_replay_refuses_misaligned_or_invalid_probabilities(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.npz"
            texts = ("I wish I could!", "I'm so relieved.")
            values = np.zeros((2, len(LABELS)), dtype=np.float32)
            values[1, LABELS.index("relief")] = 0.75
            save(path, texts, "first", values)
            np.testing.assert_array_equal(load(path, texts, "first"), values)
            for comments, revision in [(texts[::-1], "first"), (texts, "second")]:
                with self.assertRaises(ValueError):
                    load(path, comments, revision)
            values[0, 0] = np.nan
            save(path, texts, "first", values)
            with self.assertRaises(ValueError):
                load(path, texts, "first")
