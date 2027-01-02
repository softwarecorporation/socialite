# Does the model need more than its first answer?

“Asha is taking the early bus.” Her choice could mean that she likes it, has no alternative or has agreed to switch with a friend. The [direct question](preferences.md) required the model to pick a letter immediately. The outside readers had their own inference budgets. Before treating the gap as a limit of the local model, compare the two modes of the [same four-bit decoder](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/blob/938d8919941c6e7efd3c7150eff7fe9d12afa631/chat_template.jinja).

## Keep the words, change only the decoding budget

Use the same 144 fictional passages as **development**. The reader gets a person, a goal and an action. The three answers are prefer, avoid and unclear. Don't change the system instruction, question, option order, checkpoint, precision or answer format. Never show one reading to another, even from the same situation. Don't change any existing result. No fitting or outside answers.

Verify every immediate answer against the original three centered scores. In the other mode, enable Qwen's native thinking prefix. Use greedy decoding for up to 2,048 new tokens, including the natural closing marker. At a natural close supply the same two line breaks and `Answer:` as the direct question. Take the largest of the three original one-token continuation scores, preferring the earlier option on an exact tie. This measures a restricted choice, not unrestricted chat. Use one fresh cache per passage. Discard intermediate tokens as they are consumed. Don't decode or save them. Keep only input hashes, completion status, number of extra tokens and final letter scores.

If the model exhausts the budget, starts a second internal turn, hits a chat boundary or returns nonfinite scores, record an invalid answer. It never earns credit, even on a passage without evidence. Don't force a close, supply a default or repeat an invalid answer. Resume interrupted work from complete records only. Check the first reading again after unrelated input, without substituting it for the first attempt.

## Check feasibility before running all the passages

First take one complete situation per writing session. With sessions and tasks numbered from zero, take task `session % 6`. This covers all six kinds of change at least once. Reuse the pilot records unchanged. Stop here unless at least 23 of 24 answers are valid, at least 20 are correct, at least five situations are complete, at most two open answers attract a guess, and no more than one preference is reversed. The pilot only determines whether to finish the study.

If the pilot passes, finish the 48 situations. Include the original question, scores-only correction and combined correction. Use [the original measures](preferences.md) and compare all three gaps in complete situations with 50,000 paired draws of eight whole sessions, seed 1776. Report ordinary 95% intervals, Bonferroni-adjusted intervals, and all eight leave-one-session-out estimates. Don't count a pilot answer twice.

To advance require at least 40 complete situations, 134 correct answers, at most three invalid answers, five guesses on the 48 open passages and two reversals. Require at least 44 positive and 44 negative preferences right. Require a positive adjusted lower bound on complete situations, a positive lead with any one session omitted, and no increase in unsupported wishes or aversions against each control. Only a pass permits a new test. Lock the reader and the new comparison before requesting any fresh writing. These results alone cannot establish a smaller gap to outside readers, replace the open-ended reader or determine what a person wants us to remember.
