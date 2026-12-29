# Can the local reader close the gap on calls?

The [first 9B reader](../benchmarks/contrast/selection.json) scored 84.43% on 274 calls. Nine other models scored higher. On a separate development challenge with two replies and two situations, it made the same choice for all four combinations in 15 of 40 scenarios. Only ten scenarios were completely correct. A serious sentence can sound absurd about the wrong subject. A funny situation can prompt a practical response.

Keep the 9B decoder, eleven-way intent weights and all first-round results fixed. Change only the binary decision. Test whether connecting the final remark to the right person, object or event improves the reading. A binary decision does not establish a fact, authorize storage or indicate consent.

## Keep the second round independent

The first round is now a regression test. We reserved [274 new calls and 80 new pairs](../data/README.md) before fitting again. No test case, test answer, model prediction on a test or material from the human studies can enter training, demonstrations, calibration or model selection. Collect the [anonymous external answers](../benchmarks/replication/answers) before selecting a classifier. Do not inspect or score them during development.

Compare the final classifier to the first 9B decision, both earlier CPU readers and each complete external run on the **same 274 new calls**. Require 274 decisions per model. Use the [original scoring rules](contrast.md), including separate joke and serious recall, their mean, and 10,000 paired resamples within class. Preserve both directions of disagreement. Report ties and missing runs. The 80 new pairs test only local models. Resample each pair as one unit. A reader that sees just the shared ending must solve zero pairs.

## Check that both the conversation and the reply matter

A reader can solve a pair by noticing a change in the conversation without reading the reply. Before screening the seven formats, we added a separate [local test](../data/replication/crossed.tsv) with two replies to each pair of conversations. Each reply is serious in one conversation and playful in the other. Each conversation supports one serious and one playful reply.

Report correct calls out of 192, complete pairs out of 96 and complete scenarios out of 48. Keep each scenario together in all 10,000 resamples. Count how often the reader makes the same decision four times. A reader that ignores either the history or the target must score 50% on individual calls and solve zero complete scenarios. Keep this diagnostic separate from training, selection and the two rankings.

For an additional control, take the last token of the `judge` prompt at block 32. Compare Qwen's native choice between J and S with a classifier trained on that same representation. Use the first reader's loss, seed 42 and the same calibration as the other screen fits. Resolve ties as serious. Report this comparison regardless of which format wins. It cannot change the selection.

## Choose on development and training calls only

Use the 1,425 existing labeled calls and the same three balanced development sets. Compare different ways to present the exchange and different blocks of the **same** decoder. Check against a second fit that leaves out all 358 single calls from the six `conversations` writers. This check measures whether a fit on the other 1,067 training calls can transfer to those writers. None of these numbers is an independent test result.

Rank recipes by 65% of the [original binary development score](select.py) on the full fit plus 35% of the following score on the reduced fit: balanced accuracy on the omitted calls minus 0.1 times their log loss. Both fits use the original development sets for temperature calibration. The omitted calls never supply calibration labels. Record every screened recipe and its development results. Compare finalists by the mean over seeds 42, 43 and 44. Keep the first in an exact tie. Prefer one pass. Require at least 0.01 extra selection score to use a second view, or 0.02 for a version that generates text locally.

Keep seed 42 as primary, with seeds 43–46 for stability. Freeze inputs, procedure and weights before scoring the second round. Do not change the selection after seeing the results. A higher average with a paired interval that includes zero is inconclusive. Check both complete pairs and serious errors even when the mean increases. Report transfer to the human research stimuli separately. These scripted tests cannot tell us how the models would score on private audio.

## Compare what the model reads

1. Use the first 9B classifier’s loss and seed 42 for screening. Try blocks 16, 20, 24, 27, 30 and 32 for each [format](../socialite/context.py). Compare the original `match` and `judge` prompts with `literal` (face value), `listener` (B’s response), `examples` (two invented contrasts), `evidence` (factual consistency) and `caption` (a local description of the situation). No other model provides captions. The decoder greedily produces up to 48 tokens, stopping at a chat boundary. We append a fixed decision prefix and extract states. The caption never leaves the process.
2. Repeat the best two blocks of each non-generating prompt with three seeds. Keep the first 9B classifier in the comparison regardless of rank. For each of the two leading prompt formats also try concatenating its best two blocks from screening. Separately try one block from each of those two prompts. Concatenation feeds **one** classifier. We do not vote across readers.
3. For the best single pass and the two-prompt alternative, try changing regularization from 0.06 to 0.02, 0.2 or 0.6, adding the original paired penalty at 0.3, or adding a four-way penalty at 0.3 or 1.0. Change one setting at a time. The four-way penalty rewards the signed mean margin over a complete grid. A feature that depends only on the reply or only on the situation cancels out because each appears once with each label.
4. Repeat the comparison with the top two `caption` blocks separately and together. Tune the best of these, and tune the highest-ranked caption block from screening combined with the strongest non-generating single block. Apply the 0.01 threshold for an extra view within each family. Then require a 0.02 gain over the non-generating winner to justify local generation. Preserve the original intent parameters from each matching seed.

The [selector](refine.py) records the full results. Both scoring terms come from material used to choose the model, so neither estimates accuracy on new calls.
