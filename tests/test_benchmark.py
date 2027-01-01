import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from socialite import INTENTS, context, signals
from socialite.assets import ADAPTER, CACHE, FILES, assemble, digest
from training import (attribution, components, composition, directness, fields, hard_side, joint, later_calls,
                      mean_update, projection, quotes, signal_comparison, withdraw)
from training import signals as attributed
from training.calls import answers, binary, conditions, metrics, ordered, score
from training.data import FUSION_TESTS, REPLICATION, Turn, load
from training.evaluate import compare, measure, summarize, utility
from training.flips import contrasts
from training.fusion import report, scenario_comparison
from training.replay import BENCH, CALLS, DIALOGUE, FOLLOWUP, FUSION, GROUNDED, frozen, responses
from training.represent import FORMS, inputs


class BenchmarkTests(unittest.TestCase):
    def test_signal_scores_replay_from_quotes_and_the_writers_labels(self):
        records = Path("benchmarks/signals")
        followup = records / "followup"
        names = (*signal_comparison.PRIMARY, *signal_comparison.EXPLORATORY)
        versions = {name: followup / f"{name}.json" for name in names}
        for record in (records / "dev.json", records / "test.json", *sorted((records / "variants").glob("*.json")),
                       *versions.values()):
            with self.subTest(record=record):
                path = Path("data/signals") / ("test.tsv" if record.name == "test.json" else "dev.tsv")
                saved = json.loads(record.read_text(encoding="utf-8"))
                self.assertEqual(saved["revision"], context.REVISIONS["9B"])
                self.assertEqual(saved["upstream_sha256"], context.FILES["9B"])
                self.assertEqual(saved["limit"], signals.LIMIT)
                self.assertEqual(saved["instructions"] == signals.INSTRUCTIONS, record.parent == records)
                self.assertEqual(saved["split_sha256"], digest(path))
                scores = attributed.compare(attributed.cases(path), saved["answers"], saved["repeated_without_previous"])
                self.assertEqual(scores["results"], saved["results"])
                self.assertEqual(scores["without_previous"], saved["without_previous"])
                self.assertEqual(scores["without_previous"]["both_correct"], 0)

        original = json.loads((records / "dev.json").read_bytes())
        trial = {name: json.loads(path.read_bytes()) for name, path in versions.items()}
        instructions = "\n".join(run["instructions"].strip() for run in trial.values())
        self.assertIn(hashlib.sha256(instructions.encode()).hexdigest(), Path("training/signal_followup.md").read_text())
        study = json.loads((followup / "selection.json").read_bytes())
        selected, candidates = signal_comparison.select(attributed.cases(Path("data/signals/dev.tsv")),
                                                       original, trial, study["excluded"])
        self.assertEqual(selected, study["selected"])
        self.assertEqual({name: {k: r[k] for k in ("results", "without_previous")}
                          for name, r in candidates.items() if "+" in name}, study["pairs"])
        for name, counts in study["agreement"].items():
            left, right = (trial[n] for n in name.split("+"))
            for key, field in (("with_context", "answers"), ("repeated_alone", "repeated_without_previous")):
                n = sum(signal_comparison.agree(answer, right[field][i]) for i, answer in left[field].items())
                self.assertEqual(n, counts[key])

    def test_signal_adapter_selection_replays_from_every_development_reading(self):
        records = Path("benchmarks/affect/attribution")
        for name, recipes in (("selection", attribution.RECIPES), ("retention", attribution.RETENTION)):
            with self.subTest(study=name):
                saved = json.loads((records / f"{name}.json").read_bytes())
                self.assertEqual(attribution.replay(records, recipes), saved)

    def test_evidence_checks_replay_without_changing_the_original_quotes(self):
        records = Path("benchmarks/affect")
        original = records / "attribution/dev/original.json"
        answers = json.loads(original.read_bytes())["answers"]
        saved = json.loads((records / "components/selection.json").read_bytes())["development"]
        self.assertEqual(saved["original_sha256"], digest(original))
        rows = attributed.cases(Path("data/affect/dev.tsv"))
        for policy in components.TRIALS:
            scores = components.revise(rows, answers, saved["margins"], policy)
            self.assertEqual(scores, saved["results"][policy])
        self.assertEqual(answers, json.loads(original.read_bytes())["answers"])

    def test_projected_quotes_replay_the_development_selection(self):
        records = Path("benchmarks/affect")
        original = records / "attribution/dev/original.json"
        study = json.loads((records / "projection.json").read_bytes())
        fit = json.loads((records / "components/fit.json").read_bytes())
        self.assertEqual(study["reader_sha256"], fit["reader_sha256"])
        guard = projection.protection(fit)
        self.assertEqual(guard, study["guard"])
        scores = projection.evaluate(projection.DEV, original, study["dev"], guard)
        self.assertEqual(scores, study["results"])
        controls = projection.evaluate(attribution.ORIGINAL, components.CONTROL, study["control"], guard)
        baseline = scores["original-none"]
        checks = {name: controls[name] for name, score in scores.items() if attribution.improves(baseline, score)}
        self.assertEqual(checks, study["checks"])
        self.assertEqual(attribution.choose(baseline, scores, checks), study["selected"])

        update = records / "composition"
        saved = json.loads((update / "selection.json").read_bytes())
        readings = {k: saved[k]["record"] for k in ("dev", "control")}
        self.assertEqual(composition.evaluate(update, readings), saved)

    def test_reply_only_check_reproduces_the_selected_readings_and_training_repeats(self):
        study = json.loads(composition.STUDY.read_bytes())
        combined = json.loads((directness.ROOT / "composition/selection.json").read_bytes())
        folder = directness.ROOT / "directness"
        fit = json.loads((folder / "fit.json").read_bytes())
        saved = json.loads((folder / "selection.json").read_bytes())
        self.assertEqual(projection.protection(fit), saved["guard"])
        selected = saved["results"]["retain"]
        self.assertEqual(directness.qualifies(study, **selected), saved["qualifies"])
        adapters = set()
        for seed in (42, 43, 44):
            train = json.loads((folder / str(seed) / "training.json").read_bytes())
            self.assertEqual(train["train_sha256"], digest(attribution.DATA / "train.tsv"))
            self.assertEqual(train["seed"], seed)
            adapter = train["epochs"][3]["sha256"]
            adapters.add(adapter)
            for split, path in (("dev", projection.DEV), ("control", attribution.ORIGINAL)):
                rows = attributed.cases(path)
                record = json.loads((folder / str(seed) / f"{split}.json").read_bytes())
                self.assertEqual(record["adapter_sha256"], adapter)
                self.assertEqual(record["evidence_sha256"], fit["reader_sha256"])
                self.assertEqual(record["split_sha256"], digest(path))
                self.assertEqual(attributed.score(rows, record["answers"]), record["results"])
                if seed == 42:
                    source = composition.DEVELOPMENT if split == "dev" else directness.ROOT / "composition/control.json"
                    proposed, old = directness.proposed(rows, source, combined[split]["record"])
                    margins = selected[split]["margins"]
                    self.assertEqual({k: v[0] for k, v in old.items()}, {k: v[0] for k, v in margins.items()})
                    self.assertEqual(directness.apply(proposed, margins, saved["guard"]), record["answers"])
                    self.assertEqual(selected[split]["results"], record["results"])
        self.assertEqual(len(adapters), 3)

        merged = directness.ROOT / "mean-update/42"
        model = json.loads((merged / "model.json").read_bytes())
        self.assertEqual({entry["sha256"] for entry in model["inputs"]}, adapters)
        reports = {}
        for split, path in (("dev", projection.DEV), ("control", attribution.ORIGINAL)):
            reports[split] = json.loads((merged / f"{split}.json").read_bytes())
            self.assertEqual(reports[split]["adapter_sha256"], model["sha256"])
            self.assertEqual(reports[split]["split_sha256"], digest(path))
            self.assertEqual(reports[split]["evidence_sha256"], fit["reader_sha256"])
        self.assertEqual(mean_update.summarize(**reports), json.loads((merged / "selection.json").read_bytes()))

    def test_weighted_fields_replay_each_seed_against_the_matching_control(self):
        folder = directness.ROOT / "fields"
        self.assertEqual(fields.compare(folder), json.loads((folder / "comparison.json").read_bytes()))
        self.assertEqual(hard_side.compare(folder), json.loads((folder / "hard.json").read_bytes()))
        folder = directness.ROOT / "withdraw"
        self.assertEqual(withdraw.compare(folder / "roles.json"), json.loads((folder / "comparison.json").read_bytes()))

    def test_additional_writing_uses_the_same_training_budget_as_repetition(self):
        folder = directness.ROOT / "additional"
        original = (attribution.DATA / "train.tsv").read_bytes()
        extra = (attribution.DATA / "additional.tsv").read_bytes().split(b"\n", 1)[1]
        earlier = json.loads((directness.ROOT / "directness/42/training.json").read_bytes())
        report = json.loads((folder / "primary.json").read_bytes())
        results = report["results"]["42"]
        for arm, source in (("passes", original), ("writing", original.rstrip(b"\n") + b"\n" + extra)):
            run = folder / arm / "retain-42"
            log = json.loads((run / "training.json").read_bytes())
            self.assertEqual(log["train_sha256"], hashlib.sha256(source).hexdigest())
            if arm == "passes":
                self.assertEqual(log["epochs"][:4], earlier["epochs"])
            budget = json.loads((run / "budget.json").read_bytes())
            self.assertEqual(len(log["epochs"]) * (len(source.splitlines()) - 1), budget["passages"])
            self.assertEqual((budget["passages"], budget["updates"]), (2560, 320))
            for split, path in (("dev", projection.DEV), ("control", attribution.ORIGINAL)):
                record = json.loads((folder / arm / "42" / f"{split}.json").read_bytes())
                self.assertEqual(record["adapter_sha256"], log["epochs"][-1]["sha256"])
                self.assertEqual(record["split_sha256"], digest(path))
                result = attributed.score(attributed.cases(path), record["answers"])
                self.assertEqual(result, record["results"])
                self.assertEqual(result["correct"], results[arm]["complete" if split == "dev" else "controls"])
                if split == "dev":
                    self.assertEqual(result["both_correct"], results[arm]["pairs"])
                    self.assertEqual(result["items"]["implied"]["matched"], results[arm]["implied"])
        differences = [results["writing"][k] - results["passes"][k] for k in ("complete", "pairs", "implied")]
        self.assertEqual(report["checks"]["matched"], min(differences) >= 0 and max(differences) > 0)
        self.assertEqual(report["qualifies"], all(report["checks"].values()))

    def test_passage_comparison_replays_from_first_answers_and_blind_judgments(self):
        study = json.loads((joint.PUBLISHED.parent / "projection.json").read_bytes())
        candidate = json.loads((joint.PUBLISHED / "socialite.json").read_bytes())
        self.assertEqual(candidate["evidence_sha256"], study["reader_sha256"])
        self.assertEqual(candidate["guard"], study["guard"])
        order = json.loads((joint.PUBLISHED / "order.json").read_bytes())
        self.assertEqual(order, list(joint.exam.batches(attributed.cases(joint.PASSAGES))))
        saved = json.loads((joint.PUBLISHED / "comparison.json").read_bytes())
        self.assertEqual(joint.replay(joint.PUBLISHED), saved)
        for result in saved["without_previous"].values():
            self.assertEqual(result["both_correct"], 0)
        if saved["interpretation_review"]["added"]:
            self.assertFalse(saved["qualifies"])

    def test_quote_review_replays_from_all_three_choice_orders(self):
        saved = json.loads(Path("benchmarks/signals/quotes.json").read_bytes())
        original = json.loads(quotes.BASELINE.read_bytes())
        self.assertEqual(saved["original_sha256"], digest(quotes.BASELINE))
        self.assertEqual(saved["split_sha256"], digest(quotes.INPUT))
        self.assertEqual(saved["revision"], original["revision"])
        count = sum(len(answer["signals"]) for field in quotes.FIELDS for answer in original[field].values())
        self.assertEqual(saved["passes"], 3 * count)
        self.assertEqual(len(saved["lengths"]), saved["passes"])
        self.assertEqual(sum(saved["lengths"]), saved["input_tokens"])
        replay = quotes.review(attributed.cases(quotes.INPUT), original, saved["logits"])
        for key in ("answers", "repeated_without_previous", "results", "without_previous", "checks", "corrected", "spoiled"):
            self.assertEqual(replay[key], saved[key], key)

    def test_praise_needs_both_readings_not_just_a_higher_score(self):
        primary = np.array([[.9, .2], [.5, .4], [.15, .98], [.6, .5], [.6, .6]])
        other = np.array([[.8, .6], [.8, .5], [.55, .2], [.7, .5], [.5, .4]])
        r = contrasts({"socialite": primary, "other": other}, list("aabcc"), list("abcde"))
        self.assertEqual(r["readers"]["socialite"], dict(opposite_correct=3, meant_correct=3,
                                                       both_correct=2, ranked=3, ties=1))
        delta = r["readers"]["other"]["socialite_minus_model"]
        self.assertEqual((delta["gained"], delta["lost"], delta["difference_pp"]), (1, 2, -20))
        # The gain and one loss belong to the same family and cancel in every family draw.
        self.assertEqual(delta["family_95_pp"], [-100, 0])
        self.assertGreater(delta["reply_95_pp"][1], 0)

    def test_fitting_excludes_replay_sets_even_when_the_task_matches(self):
        for form, task in FORMS.items():
            split = "contrast/history_dev" if task == "call" else "contrast/panel_dev"
            rows, prompts, _ = inputs(split, "4B", form)
            self.assertEqual(len(prompts), len(rows))
            self.assertIn(rows[0].text, prompts[0])
            for withheld in (*CALLS, *DIALOGUE, *REPLICATION, *FUSION_TESTS):
                with self.subTest(form=form, split=withheld), self.assertRaises(ValueError):
                    inputs(withheld, "4B", form)

    def test_complete_scenarios_count_gains_and_losses_separately(self):
        earlier = np.array([True, False, False, True, False])
        later = np.array([False, True, True, True, False])
        self.assertEqual(scenario_comparison(later, earlier),
                         dict(gained=2, lost=1, difference_pp=20.0, paired_95_pp=[-40.0, 80.0]))

    def test_replayed_question_order_matches_the_blind_sessions(self):
        # The answers contain numbers, not transcripts. Reordering the input would
        # silently score a different conversation against each saved answer.
        for flags in ([], ["--split", "history", "--half", "1"], ["--split", "history", "--half", "2"],
                      ["--split", "replication/calls"]):
            with self.subTest(flags=flags):
                dataset = "replication" if "replication/calls" in flags else "contrast"
                record = Path(f"benchmarks/{dataset}/answers/README.md").read_text(encoding="utf-8")
                data = subprocess.check_output([sys.executable, "-m", "training.calls", "--questions", *flags])
                self.assertIn(hashlib.sha256(data).hexdigest(), record)

    def test_later_answers_only_fill_gaps_in_the_original_call_tests(self):
        saved = json.loads((later_calls.ROOT / "scores.json").read_bytes())
        for name, folder in (("contrast", FOLLOWUP / "regression"), ("replication", FOLLOWUP)):
            result = later_calls.compare(name)
            self.assertEqual(result, saved[name])
            original = json.loads((folder / "calls.json").read_bytes())
            self.assertFalse(result["models"].keys() & original["models"].keys())
            self.assertNotIn("socialite/full", result["models"])
            for run in result["models"].values():
                local = original["models"]["socialite/full"]["decisions"]
                disagreements = sum(a != b for a, b in zip(local, run["decisions"], strict=True))
                gap = run["reader_minus_model"]
                self.assertEqual(gap["gained"] + gap["lost"], disagreements)

    def test_call_scores_replay_from_saved_probabilities_and_blind_answers(self):
        # A CPU-only checkout can verify the comparisons without generating new responses.
        first, current, grounded = frozen(), frozen(FOLLOWUP), frozen(GROUNDED)
        release = json.loads(Path("benchmarks/selection.json").read_text())
        controls = {"reader": release["finalists"][release["selected"]]["fits"][0]["reader_sha256"],
                    "mean": release["reference"][0]["reader_sha256"]}
        selection = json.loads((FOLLOWUP / "selection.json").read_text())
        judge = selection["judge"]
        screened = json.loads((FOLLOWUP / "screen.json").read_text())["trials"]
        control = next(t for t in screened if t["spec"] == judge["spec"])
        self.assertEqual(judge["development"], control["fits"][0]["development"])
        self.assertEqual(judge["sha256"], digest(FOLLOWUP / "seeds/judge-42.npz"))
        for fits in (current, grounded):
            for seed, (_, weights) in fits.items():
                for name in ("intent_form", "intent_layers", "intent_weight", "intent_bias"):
                    np.testing.assert_array_equal(weights[name], first[seed][1][name])
        for folder, splits, fits in ((BENCH, CALLS, first), (FOLLOWUP, REPLICATION, current),
                                     (FOLLOWUP / "regression", CALLS, current)):
            hashes = {"socialite/last": fits[42][0], "socialite/alone": fits[42][0]}
            choices = {f"{key}/{mode}": sha for key, sha in controls.items() for mode in ("full", "last", "alone")}
            choices["socialite/intent"] = fits[42][0]
            readers = {"socialite": fits}
            if folder != BENCH:
                readers["grounded"] = grounded
                hashes.update({"first-9b/full": first[42][0], "judge/fitted": judge["sha256"]})
            for name, seeds in readers.items():
                for seed, (sha, _) in seeds.items():
                    variant = "full" if seed == 42 else f"seed-{seed}"
                    hashes[f"{name}/{variant}"] = sha
            for split in splits:
                path = folder / f"{Path(split).name}.json"
                expected = json.loads(path.read_text())
                saved = expected["models"]
                self.assertEqual({key for key, run in saved.items() if "playful_probability" in run}, hashes.keys())
                if folder != BENCH:
                    self.assertEqual(saved["judge/native"]["revision"], selection["revision"])
                if folder == FOLLOWUP / "regression":
                    original = json.loads((BENCH / path.name).read_text())["models"]
                    for key in choices:
                        self.assertEqual(saved[key]["decisions"], original[key]["decisions"], key)
                    self.assertEqual(saved["first-9b/full"]["playful_probability"], original["socialite/full"]["playful_probability"])
                local = {}
                for key, run in saved.items():
                    if "/" not in key:
                        continue
                    if key == "judge/native":
                        margins = run["j_minus_s"]
                        local[key] = {"revision": selection["revision"], "j_minus_s": margins,
                                      "decisions": np.array(margins) > 0}
                    elif "playful_probability" in run:
                        p = run["playful_probability"]
                        local[key] = {"sha256": hashes[key], "decisions": np.array(p) > 0.5, "playful_probability": p}
                    else:
                        local[key] = {"sha256": choices[key], "decisions": np.array(list(run["decisions"])) == "J"}
                files = responses(split)
                self.assertEqual(len(files), 9 if split in CALLS else 7 if split == "replication/calls" else 0)
                replay = score(split, ordered(split), local, files)
                for key, run in replay["models"].items():
                    if "brier" in run:
                        self.assertAlmostEqual(run.pop("brier"), saved[key].pop("brier"))
                self.assertEqual(replay, expected, str(path))

    def test_call_scores_replay_for_combined_reader_on_fresh_and_prior_scripts(self):
        selected = json.loads((FUSION / "selection.json").read_text())
        screen = FUSION.parent / "matched/fusion.json"
        self.assertEqual(selected["screen_sha256"], digest(screen))
        self.assertEqual(selected["recipe"]["call"]["loss"]["caption_share"],
                         json.loads(screen.read_text())["best"]["caption_share"])
        previous = frozen(FOLLOWUP)
        hashes = {}
        for seed, (sha, weights) in frozen(FUSION).items():
            hashes["combined/full" if seed == 42 else f"combined/seed-{seed}"] = sha
            for key in ("intent_form", "intent_layers", "intent_weight", "intent_bias"):
                np.testing.assert_array_equal(weights[key], previous[seed][1][key])
        hashes.update({"socialite/full": previous[42][0], "grounded/full": frozen(GROUNDED)[42][0]})
        first = frozen()[42][0]
        controls = json.loads((FOLLOWUP / "calls.json").read_text())["models"]
        for split in (*FUSION_TESTS, "replication/calls", "contrast/calls"):
            fresh = split in FUSION_TESTS
            path = (FUSION / f"{Path(split).name}.json" if fresh else
                    FUSION / "regression" / f"{Path(split).parent.name}.json")
            expected = json.loads(path.read_text())
            saved = expected["models"]
            results = {}
            readers = hashes | {"first-9b/full": first} if fresh else hashes
            for key, sha in readers.items():
                p = saved[key]["playful_probability"]
                results[key] = dict(sha256=sha, decisions=np.array(p) > 0.5, playful_probability=p)
            if fresh:
                for key in ("reader/full", "mean/full"):
                    results[key] = dict(sha256=controls[key]["sha256"],
                                        decisions=np.array(list(saved[key]["decisions"])) == "J")
                replay = report(split, load(split), results)
            else:
                folder = FOLLOWUP if split == "replication/calls" else FOLLOWUP / "regression"
                earlier = json.loads((folder / "calls.json").read_text())
                for key in ("socialite/full", "grounded/full"):
                    self.assertEqual(saved[key]["playful_probability"], earlier["models"][key]["playful_probability"])
                replay = score(split, ordered(split), results, responses(split))
            for key in readers:
                self.assertAlmostEqual(results[key].pop("brier"), saved[key].pop("brier"))
            self.assertEqual(replay, expected, split)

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
        # A length-one array broadcasts silently and can look like a complete run.
        with self.assertRaises(ValueError):
            metrics(gold, calls, reference[:1])
        for bad in ("001 S", "001 J\n001 S", "001 S\n002 ?", "002 J\n003 S"):
            with self.assertRaises(ValueError):
                answers(bad, 2)

    def test_call_confidence_counts_serious_answers_and_high_confidence_errors(self):
        rows = [Turn("a", "", "I ordered a pair.", "literal"),
                Turn("b", "", "We're going to need a bigger sky.", "joke"),
                Turn("c", "", "It's on the counter.", "literal")]
        run = {"decisions": np.array([False, False, True]), "playful_probability": [0.1, 0.5, 0.96]}
        readers = {"socialite/full": run, "grounded/full": {"decisions": np.array([False, True, True])},
                   "always-serious": {"decisions": np.zeros(3, dtype=bool)}}
        models = score("contrast/call_dev", rows, readers, [])["models"]
        result = models["socialite/full"]
        self.assertEqual((result["at_least_90"], result["correct_at_least_90"]), (2, 1))
        self.assertAlmostEqual(result["brier"], (0.1**2 + 0.5**2 + 0.96**2) / 3)
        # Both alternatives get two calls right, but the only joke carries half the weight.
        self.assertEqual(models["always-serious"]["reader_minus_model"]["difference_pp"], -25)
        self.assertEqual(models["always-serious"]["grounded_minus_model"]["difference_pp"], 25)
        self.assertEqual(result["grounded_minus_model"]["difference_pp"], 50)

    def test_history_sessions_hide_the_other_reading_and_resample_whole_pairs(self):
        rows = ordered("contrast/history")
        half = len(rows) // 2
        self.assertEqual(len({r.text for r in rows[:half]}), 80)
        self.assertEqual({r.text for r in rows[:half]}, {r.text for r in rows[half:]})
        views = dict(conditions(rows))
        self.assertEqual(len(set(views["full"])), 160)
        self.assertEqual(len(set(views["last"])), 80)
        for line, (target, last) in zip(rows, views["last"], strict=True):
            self.assertEqual((target, last), (line.text, line.previous.split(" | ")[11][3:]))
        self.assertEqual(views["alone"], [(r.text, "") for r in rows])
        gold = np.array([True, False, False, True])
        pairs = np.array([[0, 2], [1, 3]])
        # Two wins and two losses, but the systems tie on each whole scenario.
        result = metrics(gold, np.ones(4, bool), np.zeros(4, bool), pairs)
        self.assertEqual(result["paired_95_pp"], [0, 0])
        self.assertEqual(result["both_correct"], 0)
        self.assertEqual(metrics(gold, gold, units=pairs)["both_correct"], 2)

    def test_crossed_calls_keep_both_switches_in_one_resample(self):
        gold = np.array([True, False, False, True, False, True, True, False])
        grids = np.arange(8).reshape(2, 4)
        # Each reader solves a different reply in both scenarios. Sampling by reply
        # would suggest an advantage for one reader where both scenarios were ties.
        first = np.array([True, False, True, False, False, True, False, True])
        result = metrics(gold, first, ~first, grids)
        self.assertEqual(result["paired_95_pp"], [0, 0])
        self.assertEqual((result["both_correct"], result["crossed_all_four"]), (2, 0))
        first[:4] = gold[:4]
        first[4:] = False
        result = metrics(gold, first, units=grids)
        self.assertEqual((result["both_correct"], result["crossed_all_four"], result["constant_grids"]), (2, 1, 1))
        with self.assertRaises(ValueError):
            metrics(gold, first, units=grids[:, [0, 1, 3, 2]])

    def test_calibration_includes_undecided_examples_and_keeps_their_raw_choices(self):
        rows = [Turn("note-1", "", "Great, another flat tire.", "sarcasm"),
                Turn("note-2", "", "That's my bus.", "literal"),
                Turn("note-3", "", "Just kidding.", "joke")]
        probabilities = np.zeros((3, len(INTENTS)))
        probabilities[:, :3] = [[0.8, 0.1, 0.1], [0.85, 0.1, 0.05], [0.3, 0.3, 0.4]]
        result, _, _ = measure(rows, lambda turns: (np.array([0, 0, -1]), probabilities, None), "sample")
        self.assertEqual((result["correct"], result["head_top1"], result["head_false_literal"]), (1, 2, 1))
        # In the 80% bin one of two is correct, in the 40% bin one of one.
        self.assertAlmostEqual(result["head_ece_10"], (0.65 + 0.6) / 3)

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
