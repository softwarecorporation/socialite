# Can a second reading improve attribution?

**We kept the original reader.** It got 27 of 34 development passages right. The best agreement rule got 20. Two instructions agreed on every passage because they always returned an empty list. Both missed the English teacher’s frustration and his wish to play the saxophone.

None of the alternatives qualified for another blind test. We stopped before requesting new passages. The [49 of 80 result](signals.md#socialite-matched-49-of-80-new-passages) belongs to the first reader alone.

## Agreement can hide missed signals

| Development reading | Whole / 34 | Multiple / 12 | Implied items / 9 | Both sides / 3 | Abstained |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original](../benchmarks/signals/dev.json) | 27 | 10 | 7 | 2 | 1 |
| [Ledger](../benchmarks/signals/followup/ledger.json) | 9 | 0 | 0 | 0 | 0 |
| [Scope check](../benchmarks/signals/followup/scopecheck.json) | 9 | 0 | 0 | 0 | 0 |
| [Grounds](../benchmarks/signals/followup/grounds.json) | 12 | 1 | 0 | 1 | 10 |
| Ledger + scope check | 9 | 0 | 0 | 0 | 0 |
| Ledger + grounds | 20 | 8 | 4 | 1 | 0 |
| Scope check + grounds | 20 | 8 | 4 | 1 | 0 |

Ledger and scope check each matched the nine empty controls and missed all 25 passages containing a signal. Pairing either one with grounds gave the same result. They agreed on 19 empty readings and fell back to the original on 15 passages. This corrected one past feeling (`dock08`) but lost eight correct passages, including the teacher (`note01`). A valid empty reply means the reader found nothing. An abstention means it could not produce a verifiable reading.

The three **exploratory** instructions did not enter selection. [Scene](../benchmarks/signals/followup/scene.json) and [portrait](../benchmarks/signals/followup/portrait.json) each matched 10 passages. [Lens](../benchmarks/signals/followup/lens.json) matched 22. It found the teacher’s feeling and wish but assigned them to the narrator. In the daydream example it inferred a requirement to attend class that the speaker never gave.

The [comparison record](../benchmarks/signals/followup/selection.json) includes all three paired scores, agreement counts and the cost of each new instruction. We ran 34 passages and repeated seven without context for each instruction: 246 new generations, 79,305 input tokens and 2,587 generated tokens including stops. We reused the original reader’s saved answers. Its tokens are outside these totals.

## Choose on the original 34 development passages

The same local Qwen3.5-9B generates every answer. We keep its 4-bit weights, parser, greedy decoder, 512-token input limit and 192-token answer limit fixed. We don't train any weights or use the first 80 test passages to choose or score a candidate.

Two separate GPT-6.3 Astra sessions received the task and output format. Both had previously worked on the playful or serious task. Neither saw the signal examples, earlier instructions or results. One wrote three instructions without tools. The other consulted general prompt-writing guidance. We report its three example-based versions separately and exclude them from selection.

Test `ledger`, `scopecheck` and `grounds` individually, then check agreement in this order: `ledger` with `scopecheck`, `ledger` with `grounds`, `scopecheck` with `grounds`. The exploratory versions are `scene`, `lens` and `portrait`.

Before running the model we fixed the six instructions in that order, omitting the pairs. The SHA-256 of their UTF-8 text, stripped separately and joined by a single line feed with no trailing newline, is `eb40b91a0a0198ed40f3391c5ea40e79e9065e2aa65b38139f73955a105129a6`.

For agreement, both readings must be valid. Match each signal by its person, kind and stated or implied label. Compare names as in the [original score](signals.md#score-the-complete-reading). If either reading repeats a key, fall back to the first reader. The sets of keys must match exactly. For every key, one quoted range must contain the other in full. Two valid empty answers agree. On agreement take the first listed version's entire answer, including its quotes and wording. Otherwise use the original reader's entire answer, including any abstention. Never mix claims from different readings.

We run all three instructions for each agreement check, including the original fallback. This costs **three generations per passage instead of one**. The same model can make the same mistake twice. Agreement is not independent evidence. On development we reuse each version's saved output across comparisons. The original reader already has a saved answer to every development input. Report input and generated token counts, including the stop token, separately from quality. We make no latency or energy claim.

Use the original qualification rules, with two additional requirements. A candidate must solve at least two of the three pairs and correct at least one passage the original missed. It still needs all of `note01` through `note04`, at least 24 of 34 whole passages, 7 of 9 empty controls, 8 of 12 multi-signal passages, 4 of 9 implied signals and 6 of each kind. Reject a candidate if it invents a requirement, decision or diagnosis in the two direct teacher examples.

Rank qualifying versions by most whole passages correct, then fewest unmatched predictions, then most complete pairs, then the order above. Count a predicted signal as unmatched if it fails any part of the original match rule. Inspect the paraphrases separately. Do not use the scores without context to choose. If no version qualifies, stop before writing a new test.

## Conditional test plan (not run)

Freeze the finalist before requesting new passages. Use four other writing sessions with no tools or access to the candidates. Each writes 24 original passages and their intended labels: six with several direct signals, six with strong clues, four controls and four pairs of identical replies under different circumstances. Check formatting, attribution, unique cues, consistency, input length and overlap before inference. Retain all 96 passages. Score each reader once with context and repeat each of the 32 paired replies without context. Use the same [whole-passage score](signals.md#score-the-complete-reading), including abstentions as failures.

Report gains and losses against the original. For the paired 95% interval, resample situations with replacement within each writer, keeping the two sides of a pair together. Draw 20 situations per writer for 10,000 repetitions with NumPy's `default_rng(907)` in file order. Count correct passages in each draw, divide the difference by the number of passages drawn and take the 2.5th and 97.5th percentiles. This interval describes the sample of situations, not uncertainty about the writers or the scoring rules.

Consider changing the default only if the lower bound is above zero, with no decrease in complete pairs, multi-signal passages or empty controls correct and no increase in unmatched predictions. The teacher examples must still pass. This task cannot establish how the model compares with other readers on playful remarks.

## Reproduce the scores

With the [CPU environment](README.md), replay the six sets of answers, three agreement checks and the [selection rule](signal_comparison.py):

```sh
python -m unittest discover -s tests -k test_signal_scores_replay -v
```

To regenerate the six readings, [prepare the local decoder](../README.md#read-an-exchange-locally) first. Run this in a new Python process so the study instructions stay separate from the public reader.

```python
import json
from pathlib import Path
from socialite import signals
from socialite.context import ContextReader
from training.signal_comparison import PRIMARY, EXPLORATORY
from training.signals import run

reader = ContextReader()
for name in (*PRIMARY, *EXPLORATORY):
    saved = json.loads(Path(f"benchmarks/signals/followup/{name}.json").read_bytes())
    signals.INSTRUCTIONS = saved["instructions"]
    assert run(reader, Path("data/signals/dev.tsv")) == saved, name
```
