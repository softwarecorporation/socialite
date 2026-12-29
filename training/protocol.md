# How we choose the first reader

The question is whether the **preceding line changes the right answers**. Getting one side of every contrast right is possible without reading that line at all. The unit of comparison is a scenario, including both of its readings.

## Keep the test set out of training

Separate model sessions wrote original fictional English scenarios for each file. Authors worked in isolation, without seeing other splits or predictions. They supplied the intended readings. These are synthetic judgments, not human consensus. Common authorship, similar settings and phrasing can still inflate scores.

Keep whole scenarios together. Before fitting, check both sides of the conversation across splits for equal normalized text or token sequences. Replace colliding evaluation scenarios without consulting a model's predictions, and drop conflicting training groups. Freeze the resulting files. Use only training and development for fitting, architecture decisions and calibration.

## Select on development

Compare mean pooling with separate reply and previous-turn pools. Test a frozen encoder and branches initialized from the last two or four transformer blocks. Compare independent classification with paired ranking, and test soft supervision for replies whose intended reading depends on missing context. Investigate failures on development only.

For each epoch, select the temperature that minimizes development cross-entropy for the intent head, from 0.50 to 2.00 in steps of 0.05. Use the same serving rule for every reader. Raw Tone sarcasm probability at least 0.59 overrides the head; otherwise a probability of at least 0.50 selects an intent. Below that threshold the reader abstains.

On 480 development rows the selection score awards one point per correct reading, subtracts half a point per wrong answer and a further point for each nonliteral answer mistaken for literal. It adds 1.5 points per fully solved same-reply contrast and 0.5 per fully solved same-question contrast. Remove context once from each of the 60 same-reply contrasts and add 0.5 for each abstention. This last check has no single correct intent. It does not count as accuracy. Keep the first highest-scoring epoch.

Shortlist configurations on seed 42. Compare finalists across seeds 42, 43 and 44 by mean development score, breaking ties toward the smaller graph. Package seed 42, never the best test seed. Freeze the winning configuration, controls and graph hashes before scoring the test file.

## Finalists and controls

All nine finalists start with `train`, `supplement`, `crossed` and `alternatives`. They fine-tune four layers, use four attention queries, and give stripped replies weight 0.25. Compare these recipes:

| Pair objective | Extra examples | Teacher targets |
| --- | --- | --- |
| Penalize the harder side | None | Off and on |
| Penalize the harder side | `play` | Off |
| Rank the exchanges | None | Off and on |
| Rank the exchanges | `standalone` | Off and on |
| Rank the exchanges | Tone and Fig-QA comparisons | Off and on |

The larger `dry` trials, frozen encoder, shallower branches and other pilot fits informed this shortlist. They do not compete for selection. The development set has been used repeatedly, so only the held-out results can support a claim about a gain.

For the comparison model, keep the selected recipe and replace the four queries with a mean over non-padding tokens. This also changes the width of the classifier input. Train both recipes with two more seeds, 45 and 46, to check stability. Neither extra seed can affect selection. Use all five matched seeds for this check, and keep the seed-42 comparison primary even if another seed does better.

Report the teacher's forced choice with and without the same sarcasm override as the intent head. Evaluate the other challenges and published research materials separately. Do not use those scores to choose a recipe, prompt, threshold or checkpoint.

## Report the whole outcome

Count an abstention as a miss for accuracy. Also report incorrect answers, abstentions, nonliteral turns read as literal, and the number of pairs solved on **both** sides. Distinguish 192 changed-meaning pairs from 100 same-question contrasts, 100 unchanged-meaning pairs with distracting context, and 320 mixed singletons including 160 notes. For context removal, keep the original labels on complete examples and count what changes when only the reply is supplied. A stripped ambiguous reply need not have an identifiable answer.

Compare the packaged reader against a reproducible public control and its own context ablation. Resample entire scenarios within each test source, using 10,000 paired draws and percentile intervals. Check label-level regressions and repeated fits. Treat a gain as supported on this test only if the paired accuracy interval excludes zero in the right direction and more identical-reply contrasts are fully solved. Report any increase in false literal readings separately. The intervals do not measure uncertainty about authorship, the base model's pretraining, or transfer to real conversations.

The model suggests interpretations. Neither its scores nor an explicit class such as `retraction` establish facts, consent, authority to act, or which earlier statement was withdrawn.
