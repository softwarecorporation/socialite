# Can a second reading improve attribution?

We compare new instructions with the [first signal reader](signals.md). The same local Qwen3.5-9B generates every answer. We keep its 4-bit weights, parser, greedy decoder, 512-token input limit and 192-token answer limit fixed. We don't train any weights or use the first 80 test passages to choose or score a candidate.

## Choose on the original 34 development passages

Two separate GPT-6.3 Astra sessions received the task and output format. Both had previously worked on the playful or serious task. Neither saw the signal examples, earlier instructions or results. One wrote three instructions without tools. The other consulted general prompt-writing guidance. We report its three example-based versions separately and exclude them from selection.

Test `ledger`, `scopecheck` and `grounds` individually, then check agreement in this order: `ledger` with `scopecheck`, `ledger` with `grounds`, `scopecheck` with `grounds`. The exploratory versions are `scene`, `lens` and `portrait`.

Before running the model we fixed the six instructions in that order, omitting the pairs. The SHA-256 of their UTF-8 text, stripped separately and joined by a single line feed with no trailing newline, is `eb40b91a0a0198ed40f3391c5ea40e79e9065e2aa65b38139f73955a105129a6`.

For agreement, both readings must be valid. Match each signal by its person, kind and stated or implied label. Compare names as in the [original score](signals.md#score-the-complete-reading). If either reading repeats a key, fall back to the first reader. The sets of keys must match exactly. For every key, one quoted range must contain the other in full. Two valid empty answers agree. On agreement take the first listed version's entire answer, including its quotes and wording. Otherwise use the original reader's entire answer, including any abstention. Never mix claims from different readings.

We run all three instructions for each agreement check, including the original fallback. This costs **three generations per passage instead of one**. The same model can make the same mistake twice. Agreement is not independent evidence. On development we reuse each version's saved output across comparisons. The original reader already has a saved answer to every development input. Report input and generated token counts, including the stop token, separately from quality. We make no latency or energy claim.

Use the original qualification rules, with two additional requirements. A candidate must solve at least two of the three pairs and correct at least one passage the original missed. It still needs all of `note01` through `note04`, at least 24 of 34 whole passages, 7 of 9 empty controls, 8 of 12 multi-signal passages, 4 of 9 implied signals and 6 of each kind. Reject a candidate if it invents a requirement, decision or diagnosis in the two direct teacher examples.

Rank qualifying versions by most whole passages correct, then fewest unmatched predictions, then most complete pairs, then the order above. Count a predicted signal as unmatched if it fails any part of the original match rule. Inspect the paraphrases separately. Do not use the scores without context to choose. If no version qualifies, stop before writing a new test.

## Compare the finalist and the original on the same new passages

Freeze the finalist before requesting new passages. Use four other writing sessions with no tools or access to the candidates. Each writes 24 original passages and their intended labels: six with several direct signals, six with strong clues, four controls and four pairs of identical replies under different circumstances. Check formatting, attribution, unique cues, consistency, input length and overlap before inference. Retain all 96 passages. Score each reader once with context and repeat each of the 32 paired replies without context. Use the same [whole-passage score](signals.md#score-the-complete-reading), including abstentions as failures.

Report gains and losses against the original. For the paired 95% interval, resample situations with replacement within each writer, keeping the two sides of a pair together. Draw 20 situations per writer for 10,000 repetitions with NumPy's `default_rng(907)` in file order. Count correct passages in each draw, divide the difference by the number of passages drawn and take the 2.5th and 97.5th percentiles. This interval describes the sample of situations, not uncertainty about the writers or the scoring rules.

Consider changing the default only if the lower bound is above zero, with no decrease in complete pairs, multi-signal passages or empty controls correct and no increase in unmatched predictions. The teacher examples must still pass. This task cannot establish how the model compares with other readers on playful remarks.
