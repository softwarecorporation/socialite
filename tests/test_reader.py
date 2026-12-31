import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from socialite import INTENTS, Reader, decisions, encode, session, source_quotes
from socialite.assets import CACHE, download
from socialite.signals import parse


class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader()

    def test_identical_reply_can_relay_someone_elses_words(self):
        text = "The spare key is under the blue pot."
        direct = self.reader.read(text, "Where did you put the spare key?")
        reported = self.reader.read(text, "What did the caretaker say in the voicemail? Repeat it word for word.")
        self.assertEqual(direct["intent"], "literal")
        self.assertEqual(reported["intent"], "reported")
        self.assertEqual(self.reader.read(text)["intent"], "unknown")
        self.assertGreater(reported["intent_probabilities"]["reported"], direct["intent_probabilities"]["reported"])

    def test_cli_note_matches_a_fresh_read(self):
        text = "Actually, scratch that. I changed my mind."
        result = subprocess.run([sys.executable, "-m", "socialite", "read", text],
                                capture_output=True, text=True, check=True)
        note = json.loads(result.stdout)
        self.assertEqual(note["intent"], "retraction")
        self.assertEqual(set(note["intent_probabilities"]), set(INTENTS))
        self.assertAlmostEqual(sum(note["intent_probabilities"].values()), 1, places=5)
        self.reader.read("Thanks!", "I've sent you the file.")
        self.assertEqual(self.reader.read(text)["intent"], note["intent"])

    def test_preserves_all_five_tone_outputs_and_ignores_padding(self):
        inputs = [("Fine.", ""), ('She said "before lunch".', "What did you hear?"),
                  ("Oh, perfect. I was hoping to spend my birthday at the garage.", "The car broke down again.")]
        batch = encode(self.reader.tokenizer, inputs)
        base = session(CACHE / "model.opt.onnx")
        names = [output.name for output in base.get_outputs()]
        self.assertEqual(names, ["emotion", "emotion_intensity", "backchannel", "move", "sarcasm"])
        actual = self.reader.model.run(names + ["intent_probabilities"], batch)
        for name, old, new in zip(names, base.run(None, batch), actual[:5], strict=True):
            np.testing.assert_allclose(new, old, rtol=1e-5, atol=2e-5, err_msg=name)
        for (text, previous), batched in zip(inputs, actual[-1], strict=True):
            single = self.reader.read(text, previous)
            np.testing.assert_allclose([single["intent_probabilities"][k] for k in INTENTS], batched, atol=2e-5)
            if single["sarcasm_override"]:
                self.assertEqual(single["intent"], "sarcasm")

    def test_rejects_lost_or_invented_turns(self):
        self.reader.read("a " * 156)  # 160 with the two quotes and special tokens
        for text, previous in [("a " * 157, ""), ("ok", "a " * 156), (" ", "Hi"), ("\u200b", "Hi"),
                               ("OK", "\u200b"), ('Yes." BEFORE: "No.', ""), ("fine", 'ok" Before: "no')]:
            with self.subTest(text=text, previous=previous), self.assertRaises(ValueError):
                self.reader.read(text, previous)


class SignalTests(unittest.TestCase):
    def test_quotes_keep_their_original_character_offsets_and_owners(self):
        text = "  🎷 She is excited but I need a break."
        rows = [["emotion", "Zoë", "stated", "excited", "excitement"],
                ["need", "speaker", "stated", "need a break", "a break"]]
        result = parse(json.dumps(rows), text, "How is Zoë?")
        self.assertEqual(result["status"], "ok")
        self.assertEqual([(s["kind"], s["person"], s["start"], s["end"]) for s in result["signals"]],
                         [("emotion", "Zoë", 11, 18), ("need", "speaker", 25, 37)])

    def test_restored_quote_requires_an_unambiguous_original_spelling(self):
        text, previous = "🌻 She’s thrilled about opening day.", "What did O’Neil say?"
        items = [["emotion", "O'Neil", "stated", "She's thrilled", "excitement about opening day"]]
        plain = parse(json.dumps(items), text.replace("’", "'"), previous.replace("’", "'"))
        restored, = source_quotes.restore(plain, text, previous)["signals"]
        self.assertEqual(restored["person"], "O’Neil")
        self.assertEqual(restored["evidence"], "She’s thrilled")
        self.assertEqual(text[restored["start"]:restored["end"]], restored["evidence"])
        self.assertEqual(source_quotes.restore(plain, text, "O'Neil or O’Neil?"),
                         {"status": "abstained", "signals": []})

    def test_no_signal_is_different_from_an_untraceable_reading(self):
        text = "Joan is unhappy. I want tea. Tea or coffee? I want tea."
        first = ["emotion", "Joan", "stated", "unhappy", "unhappiness"]
        self.assertEqual(parse("[]", text, ""), {"status": "ok", "signals": []})
        for other in [first, ["want", "speaker", "stated", "I want tea", "tea"],
                      ["emotion", "Joan", "stated", "happy", "happiness"],
                      ["emotion", "Jo", "stated", "unhappy", "unhappiness"],
                      ["need", "speaker", "stated", "need coffee", "coffee"],
                      ["plan", "speaker", "stated", "coffee", "buy coffee"]]:
            with self.subTest(other=other):
                result = parse(json.dumps([first, other]), text, "Do you need coffee?")
                self.assertEqual(result, {"status": "abstained", "signals": []})
        self.assertEqual(parse("[[", text, "")["status"], "abstained")


class DecisionTests(unittest.TestCase):
    def test_abstention_and_raw_override(self):
        p = np.zeros((4, len(INTENTS)))
        p[:, :3] = [[0.50, 0.2, 0.30], [0.499, 0.2, 0.301], [0.95, 0.04, 0.01], [0.3, 0.3, 0.4]]
        raw = np.array([0.589, 0.15, 0.591, 0.88])
        logits = np.log(np.column_stack((1 - raw, raw)))
        np.testing.assert_array_equal(decisions(p, logits), [0, -1, 1, 1])

    def test_integrity_failure_keeps_the_local_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.onnx"
            path.write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download("file:///unreachable", path, "0" * 64)
            self.assertEqual(path.read_bytes(), b"incomplete")
