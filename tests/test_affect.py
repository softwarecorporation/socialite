import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from socialite import affect, writer
from socialite.affect import LABELS
from socialite.assets import digest
from socialite.context import REVISIONS
from training import cei_score, choice_fusion, choice_replay, eight, events, focus_exam, scene_score, together
from training.affect import average_precision, calibrate, comparison, decisions
from training.brighter import GROUPS, collapse
from training.group_cutoffs import balanced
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

    def test_writer_file_matches_the_published_reader_and_rejects_a_different_decoder(self):
        transfer = json.loads((focus_exam.BENCH / "transfer.json").read_bytes())
        self.assertEqual(digest(writer.WEIGHTS), transfer["writer"])
        head = writer.load(writer.WEIGHTS, REVISIONS["9B"])
        self.assertEqual(list(writer.CHOICES), transfer["labels"])
        with self.assertRaises(ValueError):
            writer.load(writer.WEIGHTS, REVISIONS["4B"])
        for text in ("  ", "An unfinished <|im_start|> turn", "|>end"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                writer.question(text)
        with self.assertRaises(ValueError):
            writer.scores(np.full(4104, np.nan), head)

    def test_writer_comparison_replays_both_anonymous_batches(self):
        directory = Path("benchmarks/affect/focus")
        report = json.loads((directory / "comparison.json").read_bytes())
        dev = json.loads((directory / "development.json").read_bytes())
        source = report.pop("sha256")
        batches = focus_exam.writing()
        self.assertEqual(source["writing"], digest(focus_exam.WRITING))
        self.assertEqual(source["development"], digest(directory / "development.json"))
        self.assertEqual(dev["fit"], digest(directory / "fit.json"))
        requests = [eight.questions([r["text"] for r in batch]) for batch in batches]
        self.assertEqual(source["requests"], [hashlib.sha256(q.encode()).hexdigest() for q in requests])
        local = {"joint", "output", "hidden", "names", "calibrated", "qwen", "tone", "socialite"}
        missing = set(report.pop("absent_specialists"))
        self.assertLessEqual(missing, MODELS.keys())
        local.update(json.loads(focus_exam.SELECTION.read_bytes())["fits"].keys() - {f"balanced-{k}" for k in missing})
        local.update(MODELS.keys() - missing)
        choices = {name: np.array([eight.LETTERS.index(c) for c in report["readers"][name]["decisions"]])
                   for name in local}
        for name in report["readers"].keys() - local:
            paths = [directory / "answers" / name / f"{i}.txt" for i in (1, 2)]
            self.assertEqual(source[name], [digest(p) for p in paths])
            choices[name] = np.concatenate([eight.answers(p.read_text(), len(batch))
                                            for p, batch in zip(paths, batches, strict=True)])
        self.assertEqual(focus_exam.score(batches[0] + batches[1], choices, dev["results"]), report)

    def test_archived_emotions_follow_the_person_and_count_missing_answers(self):
        scenes = [dict(sentence="The last train left.", agent_a_role="driver", agent_b_role="passenger",
                       human_gold_a="relief", human_gold_b="sadness"),
                  dict(sentence="The ferry arrived.", agent_a_role="driver", agent_b_role="passenger",
                       human_gold_a="joy", human_gold_b="relief")]
        first = dict(sentence="the last train left.", agent_a_role="Passenger", agent_b_role=" Driver ",
                     llm_emotion_A="sadness", llm_emotion_B="relief")
        second = dict(sentence="The ferry arrived.", agent_a_role="driver", agent_b_role="crew",
                      llm_emotion_A=None, llm_emotion_B="relief")
        answers, unmatched = scene_score.archived(scenes, [second, first])
        result = scene_score.measure(scene_score.targets(scenes), answers)
        self.assertEqual(unmatched, 1)
        self.assertEqual(result["missing"], 2)
        self.assertEqual(result["complete"], 1)
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["answered_accuracy"], 1)
        self.assertAlmostEqual(result["macro"], (1 + 2 / 3) / 10)
        with self.assertRaises(ValueError):
            scene_score.archived(scenes, [first, first])

    def test_speaker_ratings_are_not_the_final_label_or_a_missing_answer(self):
        rows = [dict(ann1_emotion="joy", ann2_emotion="anger", ann3_emotion="fear", gold_standard="fear"),
                dict(ann1_emotion="fear", ann2_emotion="fear", ann3_emotion="joy", gold_standard="fear"),
                dict.fromkeys(("ann1_emotion", "ann2_emotion", "ann3_emotion", "gold_standard"), "anticipation")]
        gold, counts = cei_score.targets(rows)
        choices = [cei_score.LABELS.index(name) for name in ("joy", "fear")]
        result = cei_score.measure(gold, counts, np.array(["a", "a", "b"]), np.array([*choices, -1]))
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["votes"], 3)
        self.assertAlmostEqual(result["agreement"], 3 / 9)
        self.assertAlmostEqual(result["macro"], (2 / 3) / 8)
        self.assertEqual(result["distinct"]["3"], dict(rows=1, correct=0))

    def test_changing_one_outcome_replays_all_four_decisions(self):
        root = Path("benchmarks/affect")
        selection = root / "chiaro" / "selection.json"
        selected = json.loads(selection.read_bytes())["selected"]
        for writing in (together.WRITING, events.WRITING):
            with self.subTest(writing=writing):
                directory = root / writing.stem
                report = json.loads((directory / "comparison.json").read_bytes())
                source = report.pop("sha256")
                self.assertEqual(source["selection"], digest(selection))
                self.assertEqual(source["writing"], digest(writing))
                rows = together.writing(writing)
                requests = [together.questions(rows, i) for i in range(2)]
                self.assertEqual(source["requests"], [hashlib.sha256(q.encode()).hexdigest() for q in requests])
                local = {"direct", "one", "paired"}
                if writing == events.WRITING:
                    self.assertEqual(source["fit"], digest(root / "writers" / "fit.json"))
                    local.update(("opposite", "mixed"))
                else:
                    local.update(("original", "answers", "shared"))
                self.assertEqual(set(report["readers"]) - local, set(events.OUTSIDE))
                choices = {k: np.array([together.LETTERS.index(c) for c in report["readers"][k]["decisions"]])
                           for k in local}
                for name in events.OUTSIDE:
                    folder = directory / "answers" / name
                    self.assertEqual(source[name], [digest(folder / f"{i}.txt") for i in (1, 2)])
                    choices[name] = together.outside(rows, folder)
                replay = (events.compare(rows, choices) if writing == events.WRITING
                          else together.compare(rows, choices, selected))
                self.assertEqual(replay, report)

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
        self.assertEqual(affect.broad_emotions(dict(zip(LABELS, scores[0]))), [])
        self.assertEqual(affect.broad_emotions(dict(zip(LABELS, scores[1]))), ["anger", "sadness"])
        row = dict.fromkeys(LABELS, 0.0)
        row.update(disgust=1, nervousness=0.022, approval=0.30, realization=0.12)
        self.assertEqual(affect.broad_emotions(row), ["fear", "surprise"])

    def test_balanced_cutoffs_keep_ties_and_ignore_an_uninformative_score(self):
        truth = np.array([1, 0, 0, 1, 0, 0, 0, 0], dtype=bool)
        values = np.array([0.9, 0.8, 0.7, 0.7, 0.5, 0.4, 0.3, 0.2])
        scores = np.column_stack([values, np.full(8, 0.6)])
        gold = np.column_stack([truth, truth])
        # F1 ties at one and four calls. The latter recovers both positives at two false alarms in six.
        np.testing.assert_array_equal(scores[:, 0] >= calibrate(gold, scores)[0], [1, 0, 0, 0, 0, 0, 0, 0])
        choices = scores >= balanced(gold, scores)
        np.testing.assert_array_equal(choices[:, 0], [1, 1, 1, 1, 0, 0, 0, 0])
        self.assertFalse(choices[:, 1].any())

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
