# Does a second clue change the feeling?

A reader can split its scores between fear and nervousness. The [five-group reader](group_cutoffs.md) keeps only the stronger score. Could the weaker one help? It could just as easily count the same clue twice. This test changes how a reader combines its own scores. Readers never see another model's scores.

## Fit every rule before evaluating any of them

Keep the same eight frozen readers, the five groups and all 28 original scores. Use the [GoEmotions groups](brighter.py) for anger, fear, joy, sadness and surprise. Keep neutral and disgust out of all five groups. All four rules score the group against the same grouped labels:

1. **Maximum.** Use the strongest score in the group. Reproduce the published balanced cutoffs and transfer counts.
2. **Direct.** Use only the score with the same name as the group. For example, ignore nervousness when scoring fear.
3. **Mean.** Give all the members equal weight. A mean and a sum give the same ordering within one fixed group.
4. **Noisy OR.** Subtract each member score from one, multiply the differences and subtract the product from one. Two scores of 0.3 and 0.2 give 0.44. This is the only candidate. The scores may depend on the same words. We use the result for ranking, not as a probability.

Use double precision. For each of the 160 combinations of reader, rule and group, fit one [balanced cutoff](group_cutoffs.md#choose-five-cutoffs-on-a-different-source) on the same 5,414 GoEmotions validation comments. Record all cutoffs before reading either set of test scores. Use no target-language calibration or training on BRIGHTER. Keep examples, answers and intermediate scores on the local machine.

## Count the extra mistakes as well as the gains

The primary comparison replays the English BRIGHTER release. Retain all 5,528 rows, including conflicts and duplicates. The secondary comparison uses the same five groups on all 5,427 GoEmotions test rows. A group is present if at least one of its labels is present. Neither panel is new. The earlier 28-label and five-label comparisons remain intact.

Report macro F1, micro F1, exact sets, counts per group and average precision. For the change from maximum to noisy OR, count added and lost matches as well as added and removed false calls. Resample normalized texts with all their copies and all predictions together. Use 25,000 paired draws with seed 1776 for each panel. Compare the candidate with every other combination, including each specialist's three controls. Give ordinary and Bonferroni-adjusted 95% intervals across all 31 differences in macro F1 per panel.

Call a lead on the primary replay only when the adjusted lower bound is positive. To justify an independent follow-up, also require more exact sets, no fall in micro F1, no more false calls than the packaged maximum rule and a nonnegative macro F1 change on the secondary panel. A high-scoring control can't replace the candidate. Don't change the packaged cutoffs or infer how a person actually feels from a group match.
