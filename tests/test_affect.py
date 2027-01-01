import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

from socialite import affect, preference, query, writer
from socialite.affect import LABELS
from socialite.assets import digest
from socialite.context import REVISIONS
from training import (bridge, cei_score, choice_fusion, choice_replay, conditions, consider, current, direction, eight, emobench_score,
                      events, focus_exam, fortunes, frames, holder, masked_score, meaning, opinion, preferences, priority, reaction_rank,
                      reactions, replies, reprise, roles, routes, scene_score, sharing, stakes, stakes_reader, strength, together,
                      try_preference, voices, within_group)
from training.affect import average_precision, calibrate, comparison, decisions
from training.brighter import GROUPS, collapse
from training.group_cutoffs import balanced
from training.specialists import MODELS, load, save


class EmotionTests(unittest.TestCase):
    def test_long_question_keeps_the_last_word_only_with_a_larger_budget(self):
        tokenizer = Tokenizer(models.WordLevel({"word": 0, "end": 1, "A": 2, "B": 3}))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        answers = (" A", " B")
        text = "word " * 511 + "end"
        self.assertEqual(query.tokens(tokenizer, text, answers), ([0] * 511 + [1], [2, 3]))
        with self.assertRaises(ValueError):
            query.tokens(tokenizer, "word " + text, answers)
        self.assertEqual(query.tokens(tokenizer, "word " + text, answers, max_tokens=1024),
                         ([0] * 512 + [1], [2, 3]))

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

    def test_writer_multiple_can_return_two_or_no_groups_and_leaves_ties_open(self):
        logits = np.zeros((10, 2))
        self.assertEqual(writer.multiple(logits), [])
        logits[0:2] = [[5, 1], [7, 2]]  # The stronger reversed No overturns the first Yes.
        logits[2:4] = [[0, 1], [1, 4]]
        logits[4:6] = [[3, 0], [2, 1]]
        logits[6:8] = [[3, 0], [4, 1]]  # Equal and opposite.
        self.assertEqual(writer.multiple(logits), ["fear", "joy"])
        with self.assertRaises(ValueError):
            writer.multiple(logits[:-1])
        for text in (" ", "<|im_start|>", "a </think> turn"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                list(writer.questions(text))

    def test_writer_multiple_replays_separated_pairs_and_the_published_readings(self):
        texts, gold = voices.writing()
        packets = [voices.packet(i) for i in (1, 2)]
        self.assertEqual(sorted(sum(packets, [])), list(range(160)))
        for packet in packets:
            self.assertEqual(sorted(i // 2 for i in packet), list(range(80)))
        report, readings = voices.compare(texts, gold, voices.BENCH / "answers")
        self.assertEqual(report, json.loads((voices.BENCH / "comparison.json").read_bytes()))
        self.assertEqual(readings, json.loads((voices.BENCH / "readings.json").read_bytes()))
        saved = json.loads((voices.BENCH / "answers/local.json").read_bytes())
        for logits, bits in zip(saved["logits"], readings["question"], strict=True):
            labels = [k for k, bit in zip(writer.GROUPS, bits, strict=True) if bit == "1"]
            self.assertEqual(writer.multiple(np.reshape(logits, (10, 2))), labels)

    def test_shared_feelings_replay_keeps_pair_versions_and_calibration_apart(self):
        train, labels = sharing.calibration(sharing.CALIBRATION)
        texts, gold = voices.writing(sharing.DATA)
        self.assertEqual(len({" ".join(t.casefold().split()) for t in train + texts}), 220)
        seen = []
        for number in (1, 2):
            rows = sharing.packet(texts, number).strip().split("\n\n")[1:]
            indices = [texts.index(json.loads(row[4:])) for row in rows]
            self.assertEqual(sorted(i // 2 for i in indices), list(range(80)))
            seen.extend(indices)
        self.assertEqual(sorted(seen), list(range(160)))
        report, readings = sharing.compare(train, labels, texts, gold, sharing.BENCH / "answers")
        self.assertEqual(report, json.loads((sharing.BENCH / "comparison.json").read_bytes()))
        self.assertEqual(readings, json.loads((sharing.BENCH / "readings.json").read_bytes()))

    def test_holder_replay_separates_all_four_versions_and_refits_from_calibration(self):
        for study in ("holder", "quoted", "stance"):
            with self.subTest(study=study):
                messages = holder.writing(study)
                seen = []
                for n in range(1, 5):
                    rows = holder.packet(study, messages, n).strip().split("\n\n")[1:]
                    ids = []
                    for line in rows:
                        group, quote = line[4:].split(": ", 1)
                        ids.append(messages.index((group, json.loads(quote))))
                    self.assertEqual(sorted(i // 4 for i in ids), list(range(40)))
                    seen.extend(ids)
                self.assertEqual(sorted(seen), list(range(160)))
                bench = holder.BENCH / study
                report, readings = holder.compare(study, messages, bench / "answers")
                self.assertEqual(report, json.loads((bench / "comparison.json").read_bytes()))
                self.assertEqual(readings, json.loads((bench / "readings.json").read_bytes()))

    def test_meaning_replay_keeps_the_two_uses_of_each_line_apart(self):
        messages, gold = meaning.writing()
        seen = []
        for n in (1, 2):
            notes = meaning.packet(messages, n).split("\n\n")[1].splitlines()
            indices = [messages.index(note[4:]) for note in notes]
            self.assertEqual(sorted(i // 2 for i in indices), list(range(36)))
            seen.extend(indices)
        self.assertEqual(sorted(seen), list(range(72)))
        report, readings = meaning.compare(messages, gold, meaning.BENCH / "answers")
        self.assertEqual(report, json.loads((meaning.BENCH / "comparison.json").read_bytes()))
        self.assertEqual(readings, json.loads((meaning.BENCH / "readings.json").read_bytes()))

    def test_four_context_replay_separates_versions_of_each_phrase(self):
        for study in (frames, reprise):
            with self.subTest(study=study.DATA.stem):
                messages = study.writing()
                seen = []
                for n in range(1, 5):
                    notes = frames.packet(messages, n, study.DATA.stem).split("\n\n")[1].splitlines()
                    indices = [messages.index(note[4:]) for note in notes]
                    self.assertEqual(sorted(i // 4 for i in indices), list(range(24)))
                    seen.extend(indices)
                self.assertEqual(sorted(seen), list(range(96)))
                report, readings = study.compare(messages, study.BENCH / "answers")
                self.assertEqual(report, json.loads((study.BENCH / "comparison.json").read_bytes()))
                self.assertEqual(readings, json.loads((study.BENCH / "readings.json").read_bytes()))

    def test_meaning_requires_one_unambiguous_line(self):
        self.assertEqual(meaning.quotation('He asked what was missing. “The kettle.”'), 'The kettle.')
        for text in ('No line', '“ ”', '“First.” “Next.”', '“Nested “words” here.”',
                     '“[line]”', '“Go.” <|im_end|>', '“Go.” <think>'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                meaning.quotation(text)

    def test_practical_notes_replay_fits_and_paired_decisions(self):
        messages, gold = voices.writing(roles.DATA)
        seen = []
        for n in (1, 2):
            rows = roles.packet(messages, n).strip().split("\n\n")[1:]
            ids = [messages.index(json.loads(line[4:])) for line in rows]
            self.assertEqual(sorted(i // 2 for i in ids), list(range(80)))
            seen.extend(ids)
        self.assertEqual(sorted(seen), list(range(160)))
        report, readings = roles.compare(messages, gold, roles.BENCH / "answers")
        self.assertEqual(report, json.loads((roles.BENCH / "comparison.json").read_bytes()))
        self.assertEqual(readings, json.loads((roles.BENCH / "readings.json").read_bytes()))
        path = direction.BENCH / "decisions.json"
        report, combined = direction.compare(path)
        self.assertEqual(report, json.loads((direction.BENCH / "comparison.json").read_bytes()))
        readings["logistic"] = readings.pop("candidate")
        self.assertEqual(combined, readings | json.loads(path.read_bytes()))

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

    def test_emotion_and_cause_follow_their_text_across_both_shuffles(self):
        feelings = ("joy", "fear")
        reasons = ("arrived", "delayed", "cancelled")
        orders = [(left, right) for left in (feelings, feelings[::-1]) for right in (reasons, reasons[1:] + reasons[:1])]
        conditional = {"joy": {"arrived": 51, "delayed": 29, "cancelled": 20},
                       "fear": {"arrived": 4, "delayed": 6, "cancelled": 90}}
        answers = []
        for left, right in orders:
            emotion = [55 if f == "joy" else 45 for f in left]
            cause = [[conditional[f][c] for c in right] for f in left]
            answers.append(dict(free=[left.index("fear"), right.index("cancelled")],
                                emotion=np.log(emotion), cause=np.log(cause)))
        result = emobench_score.predictions(orders, answers)
        self.assertEqual(result["free"], [(1, 2)] * 4)
        self.assertEqual(result["greedy"], [(0, 0)] * 4)
        self.assertEqual(result["pooled_greedy"], [(0, 0)])
        # Joy wins alone, but 45% × 90% beats 55% × 51% for the pair.
        self.assertEqual(result["joint"], [(1, 2)] * 4)
        self.assertEqual(result["pooled_joint"], [(1, 2)])

    def test_stakes_followup_uses_only_the_readers_own_answers(self):
        rows = stakes.writing()
        first = stakes.questions(rows, 1)
        displayed = first.split("\n\n")[1].splitlines()[-1].removeprefix("(f) ")
        second = stakes.questions(rows, 1, "001 f\n002 a\n002 c\n003 z\n")
        self.assertIn(f"feeling of {displayed}?", second)
        self.assertEqual(second.count(" Story: "), 1)
        self.assertIn(first.split("\n\n")[1].splitlines()[0], second)

    def test_stakes_replays_each_readers_answers_in_story_order(self):
        report = json.loads((stakes.BENCH / "comparison.json").read_bytes())
        rows = stakes.writing()
        source = stakes.BENCH / "answers"
        self.assertEqual(report.pop("local"), digest(source / "local.jsonl"))
        local = stakes_reader.replay(rows, source / "local.jsonl")
        folders = sorted(p for p in source.iterdir() if p.is_dir())
        self.assertTrue(folders)
        self.assertEqual(stakes.compare(rows, local, folders), report)

    def test_reaction_orders_replay_the_selected_events_including_mistakes(self):
        folder = stakes.BENCH / "reactions"
        record = json.loads((folder / "answers.json").read_bytes())
        report = json.loads((folder / "comparison.json").read_bytes())
        self.assertEqual(report.pop("answers"), digest(folder / "answers.json"))
        self.assertEqual(report.pop("source"), record["source"])
        rows = stakes.writing()
        tasks = list(reactions.inputs(rows))
        self.assertEqual(reactions.compare(rows, tasks, record["scores"]), report)
        original = report["results"]["reverse_greedy"]
        self.assertLess(original["cause"], len(rows) * 2)
        events = [p[1] for p in original["decisions"]]
        for name in ("names", "descriptions", "both", "first", "no_hint"):
            self.assertEqual([p[1] for p in report["results"][name]["decisions"]], events)

    def test_ranker_uses_separate_stories_and_keeps_the_event_it_chose(self):
        train, test = reaction_rank.panels()
        folder = reaction_rank.BENCH
        report = json.loads(json.dumps(reaction_rank.compare(test, folder), allow_nan=False))
        self.assertEqual(report, json.loads((folder / "comparison.json").read_bytes()))
        original = report["results"]["reverse_greedy"]["decisions"]
        trained = report["results"]["rank"]
        self.assertEqual([p[1] for p in original], [p[1] for p in trained["decisions"]])
        self.assertLessEqual(trained["pairs"], report["ceiling"])
        self.assertLess(report["ceiling"], len(test))
        for field in ("opening_a", "opening_b", "ending"):
            self.assertTrue({r[field] for r in train}.isdisjoint(r[field] for r in test))

    def test_necessity_can_change_independently_of_preference(self):
        gold = np.array([(i, j) for i in range(3) for j in range(3)])
        decisions = gold.copy()
        decisions[4, 1] = 0  # A disliked but optional step is called essential.
        decisions[5, 1] = 0  # Its necessity was left open.
        result, _ = conditions.measure(gold, decisions)
        self.assertEqual(result["constraint_triples"], 2)
        self.assertEqual(result["preference_triples"], 1)
        self.assertEqual(result["preference"]["changed_fixed"], 0)
        self.assertEqual(result["requirement"]["changed_fixed"], 2)
        self.assertEqual(result["requirement"]["unsupported"], 2)
        self.assertEqual(result["requirement"]["missed"], 0)

    def test_one_dissent_about_a_substitute_leaves_the_requirement_open(self):
        # The working alternative moves from B to C, A, A, C and B.
        votes = np.eye(3)[[1, 2, 0, 0, 2, 1]]
        dissent = votes.copy()
        dissent[-1] = [0, 0, 1]  # C in the last order says this action is essential.
        choices, _ = routes.decide(np.stack([votes, dissent]))
        self.assertEqual(choices["mean"].tolist(), [1, 1])
        self.assertEqual(choices["agree"].tolist(), [1, 2])

    def test_requirement_ranking_replays_the_cutoff_for_each_held_out_writer(self):
        folder = Path("benchmarks/affect/conditions")
        earlier = folder / "routes/comparison.json"
        report = json.loads((folder / "priority/comparison.json").read_bytes())
        self.assertEqual(report["prior"], digest(earlier))
        self.assertEqual(report["plan"], digest(priority.PLAN))
        previous = json.loads(earlier.read_bytes())["results"]
        choices = {name: np.array(previous[name]["decisions"]) for name in priority.CONTROLS}
        alternative = np.where(choices["random_cut"] == 1, 1, 2)
        writers = np.repeat(list("ABCDEFGH"), 54)
        for name, scores in report["raw_scores"].items():
            cuts = [report["boundaries"][w][name] for w in writers]
            choices[name] = np.where(np.array(scores) > cuts, 0, alternative)
        _, target = conditions.situations(conditions.DATA)
        for key, value in priority.compare(target[:, 1], choices, writers).items():
            self.assertEqual(report[key], value)

    def test_requirement_followup_changes_only_the_claims_it_checked(self):
        folder = bridge.SOURCE / "bridge"
        record = json.loads((folder / "answers.json").read_bytes())
        _, source, target, controls = bridge.inputs()
        self.assertEqual({key: record[key] for key in source}, source)
        report = bridge.compare(record, target, controls)
        published = json.loads((folder / "comparison.json").read_bytes())
        self.assertEqual(published.pop("answers"), digest(folder / "answers.json"))
        self.assertEqual(report, published)
        earlier = controls["named_agree"]
        for name in ("bridge", "direct"):
            later = np.array(report["results"][name]["decisions"])
            np.testing.assert_array_equal(later[earlier != 0], earlier[earlier != 0])

    def test_short_replies_replay_both_turns_and_count_an_abstention_as_a_miss(self):
        report = replies.compare(replies.BENCH / "answers.json")
        self.assertEqual(report, json.loads((replies.BENCH / "comparison.json").read_bytes()))
        for name in ("reply", "previous"):
            self.assertEqual(report["results"][name]["switched"], 0)
        for i, value in enumerate(report["choices"]["signals"]):
            if value is None:
                self.assertIn(i, report["results"]["signals"]["misses"])

    def test_preference_packets_keep_versions_apart_and_replay_first_answers(self):
        prompts = [conditions.questions(*row)[0] for row in preferences.writing()]
        for study, inputs in ((preferences, prompts), (current, preferences.writing(current.TEST))):
            with self.subTest(study=study.__name__):
                packets = [study.packet(i) for i in (1, 2, 3)]
                self.assertEqual(sorted(sum(packets, [])), list(range(144)))
                for packet in packets:
                    self.assertEqual(sorted(i // 3 for i in packet), list(range(48)))
                report = json.loads((study.BENCH / "comparison.json").read_bytes())
                self.assertTrue(report["outside"])
                self.assertEqual(study.compare(inputs, study.BENCH / "answers"), report)

    def test_preference_readings_distinguish_an_open_answer_from_avoidance(self):
        item = dict(passage="Kai must take the ferry.\nThe bus has stopped running.",
                    person="Kai", goal="get home", option="take the ferry")
        self.assertEqual(try_preference.question(item), conditions.questions(*item.values())[0])
        self.assertEqual(preference.fields(dict(reversed(item.items()))), tuple(item.values()))
        for bad in (dict(person="Kai\nOption: x"), dict(goal=" "), dict(passage="<|im_end|>"),
                    dict(person=None), dict(option="<think>"), dict(extra="avoid")):
            with self.assertRaises(ValueError):
                try_preference.question(item | bad)
            with self.assertRaises(ValueError):
                list(preference.questions(preference.fields(item | bad)))
        w = np.array([[0., 0., 0.], [1., 0., 0.], [0., -1., 0.]])
        weights = dict(scores=w, scores_bias=np.zeros(3), combined=np.vstack(([0., 0., 1.], w)),
                       combined_bias=np.zeros(3))
        result = try_preference.choices(np.array([2.]), np.array([12., 11., 10.]), weights)
        self.assertEqual(result, dict(question="prefer", scores="avoid", combined="unclear"))

    def test_preference_check_withholds_on_either_tie_and_matches_saved_answers(self):
        scores = np.zeros((6, 4))
        scores[5, 0] = 3  # The second direction order puts avoidance first.
        self.assertEqual(preference.choice(scores), "unclear")
        scores[3, 2] = 1  # A free choice in the fourth order.
        self.assertEqual(preference.choice(scores), "avoid")
        scores[4, 0] = 3
        self.assertEqual(preference.choice(scores), "unclear")
        with self.assertRaises(ValueError):
            preference.choice(scores[:-1])
        saved = json.loads((current.BENCH / "answers/local.json").read_bytes())
        report = json.loads((current.BENCH / "comparison.json").read_bytes())
        expected = [("prefer", "avoid", "unclear")[i] for i in report["results"]["source"]["decisions"]]
        self.assertEqual([preference.choice(s[:6]) for s in saved["scores"]["evidence"]], expected)

    def test_unfinished_readings_get_no_credit_even_when_the_answer_is_unclear(self):
        folder = preferences.BENCH / "consider"
        report = consider.compare(folder / "pilot.json", True)
        self.assertEqual(report, json.loads((folder / "pilot-results.json").read_bytes()))
        longer = report["results"]["longer"]
        self.assertEqual(longer["confusion"][2], [0, 0, 1, 7])
        self.assertEqual(longer["correct"], 7)
        self.assertFalse(report["qualified"])

    def test_preference_transfer_keeps_the_two_test_panels_separate(self):
        report = json.loads((current.BENCH / "strength/comparison.json").read_bytes())
        self.assertEqual(report.pop("plan"), digest(strength.PLAN))
        self.assertEqual(report.pop("inputs"), {str(p): digest(p) for p in strength.FILES})
        panels = report.pop("panels")
        for test, (_, _, controls) in strength.inputs().items():
            panel = panels[test]
            self.assertEqual(set(panels), {test, panel["training"]})
            decisions = {k: np.array(v["decisions"]) for k, v in panel["results"].items()}
            results, gaps = strength.compare({**decisions, **controls})
            self.assertEqual(results, panel["results"])
            self.assertEqual(gaps, panel["gaps"])
        self.assertEqual(report, strength.summary(panels))

    def test_reversing_the_question_reverses_yes_and_no_but_not_unknown(self):
        scores = np.array([[[2, 4, 1], [6, 3, 1]], [[1, 4, 0], [1, 3, 0]], [[0, 2, 5], [0, 1, 6]]])
        choices = opinion.readings(scores)
        self.assertEqual(choices["agree"].tolist(), [1, 2, 2])
        self.assertEqual(choices["mean"].tolist(), [1, 1, 2])

    def test_reversing_a_feeling_is_not_enough_when_the_story_leaves_it_open(self):
        gold = np.tile([0, 1, 1, 0, 6, 6], 6)
        choices = gold.copy()
        choices[4] = 1  # Guessed worry with no evidence of the person's stakes.
        choices[6] = 6  # Withheld a supported feeling in a different story.
        choices[13] = 0  # Failed to notice the change in the news.
        result, complete = fortunes.measure(gold, choices)
        self.assertEqual(result["reversals"], 4)
        self.assertEqual(result["false_feelings"], 1)
        self.assertEqual(result["missed"], 1)
        self.assertEqual(complete.tolist(), [0, 0, 0, 1, 1, 1])

    def test_specialist_sets_keep_ties_and_fall_back_only_when_empty(self):
        scores = [[0., 1., -2.], [-2., -1., -3.], [0., -4., 1.]]
        calls = masked_score.decisions(scores, [.5, .6, .85])
        np.testing.assert_array_equal(calls, [[1, 1, 0], [0, 1, 0], [1, 0, 0]])
        np.testing.assert_array_equal(masked_score.decisions(scores).argmax(1), [1, 1, 2])
        result = masked_score.measure(np.array([0, 1, 2]), calls, ["joy", "anger", "none"])
        self.assertEqual(result["correct"], 1)  # One exact answer, despite two hits.
        self.assertEqual(result["extra"], 2)
        self.assertEqual(result["false_feelings"], 1)
        self.assertAlmostEqual(result["macro"], 4 / 9)

    def test_masked_scores_replay_from_public_counts_without_the_accounts(self):
        folder = Path("benchmarks/affect/masked")
        fit = folder / "selection.json"
        selected = json.loads(fit.read_bytes())
        report = json.loads((folder / "comparison.json").read_bytes())
        self.assertEqual(report["fit"], digest(fit))
        self.assertEqual(report["twelve"]["counts"], selected["source"]["counts"]["test"])
        for task, labels in (("twelve", masked_score.LABELS), ("seven", masked_score.SHARED)):
            table = report[task]
            self.assertEqual(table["labels"], list(labels))
            self.assertEqual(table["selected"], selected["selected"])
            self.assertTrue({"deberta", "xlmr", "question"} <= table["results"].keys())
            for name, result in table["results"].items():
                with self.subTest(task=task, reader=name):
                    counts = np.array(result["confusion"])
                    np.testing.assert_array_equal(counts.sum(1), table["counts"])
                    self.assertEqual(counts[:, -1].sum(), result["rejected"])
                    self.assertEqual(counts.trace(), result["correct"])
                    f1 = 2 * counts.diagonal() / (counts.sum(1) + counts[:, :-1].sum(0))
                    self.assertAlmostEqual(f1.mean(), result["macro"])
                    if name != table["selected"]:
                        reference = table["results"][table["selected"]]
                        self.assertAlmostEqual(reference["macro"] - f1.mean(), table["gaps"][name]["delta"])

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

    def test_related_scores_can_reverse_the_order_of_two_comments(self):
        scores = np.zeros((2, len(LABELS)))
        scores[:, LABELS.index("fear")] = [0.4, 0.2]
        scores[:, LABELS.index("nervousness")] = [0, 0.3]
        scores[0, LABELS.index("neutral")] = scores[1, LABELS.index("disgust")] = 1
        readings = within_group.readings(scores)
        np.testing.assert_allclose(readings["maximum"][:, 1], [0.4, 0.3])
        np.testing.assert_allclose(readings["direct"][:, 1], [0.4, 0.2])
        np.testing.assert_allclose(readings["mean"][:, 1], [0.2, 0.25])
        np.testing.assert_allclose(readings["noisy_or"], [[0, 0.4, 0, 0, 0], [0, 0.44, 0, 0, 0]])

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
