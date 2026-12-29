# Can the local reader close the gap on calls?

The [first 9B reader](../benchmarks/contrast/selection.json) scored 84.43% on 274 calls. Nine other models scored higher. On a separate development challenge with two replies and two situations, it made the same choice for all four combinations in 15 of 40 scenarios. Only ten scenarios were completely correct. A serious sentence can sound absurd about the wrong subject. A funny situation can prompt a practical response.

Keep the 9B decoder, eleven-way intent weights and all first-round results fixed. Change only the binary decision. Test whether connecting the final remark to the right person, object or event improves the reading. A binary decision does not establish a fact, authorize storage or indicate consent.

## Keep the second round independent

The first round is now a regression test. We reserved [274 new calls and 80 new pairs](../data/README.md) before fitting again. No test case, test answer, model prediction on a test or material from the human studies can enter training, demonstrations, calibration or model selection. Collect the [anonymous external answers](../benchmarks/replication/answers) before selecting a classifier. Do not inspect or score them during development.

Compare the final classifier to the first 9B decision, both earlier CPU readers and each complete external run on the **same 274 new calls**. Require 274 decisions per model. Use the [original scoring rules](contrast.md), including separate joke and serious recall, their mean, and 10,000 paired resamples within class. Preserve both directions of disagreement. Report ties and missing runs. The 80 new pairs test only local models. Resample each pair as one unit. A reader that sees just the shared ending must solve zero pairs.

## Choose on development and training calls only

Use the 1,425 existing labeled calls and the same three balanced development sets. Compare different ways to present the exchange and different blocks of the **same** decoder. Check against a second fit that leaves out all 358 single calls from the six `conversations` writers. This check measures whether a fit on the other 1,067 training calls can transfer to those writers. None of these numbers is an independent test result.

Rank recipes by 65% of the [original binary development score](select.py) on the full fit plus 35% of the following score on the reduced fit: balanced accuracy on the omitted calls minus 0.1 times their log loss. Both fits use the original development sets for temperature calibration. The omitted calls never supply calibration labels. Record every screened recipe and its development results. Compare finalists by the mean over seeds 42, 43 and 44. Keep the first in an exact tie. Prefer one pass. Require at least 0.01 extra selection score to use a second view, or 0.02 for a version that generates text locally.

Keep seed 42 as primary, with seeds 43–46 for stability. Freeze inputs, procedure and weights before scoring the second round. Do not change the selection after seeing the results. A higher average with a paired interval that includes zero is inconclusive. Check both complete pairs and serious errors even when the mean increases. Report transfer to the human research stimuli separately. These scripted tests cannot tell us how the models would score on private audio.
