# Can one small reader hear both feelings?

The 9B [comment classifier](emotions.md) trains a readout on frozen representations. It trailed seven fine-tuned encoders on both macro F1 and mean average precision. Changing cutoffs can move F1, but it cannot improve the order in which a reader ranks examples. Here the words themselves get a new representation.

## Train on the words, without a teacher at inference

Start from [DMIS UltraBERT-380M](https://huggingface.co/dmis-lab/UltraBERT-380M/tree/671a38c087233c0cc72c5bfceea6fffa2822f1db) before emotion fine-tuning. Cirimus trained a separate version of the same base. Do not load its task weights, use the other readers’ answers as training targets or send comments to an API. All 24 blocks can learn. Each gets rank-16 updates to the combined query, key and value projection and to the feed-forward output, with a multiplier of two. Fit 28 independent logits on the first token and the mean of all non-padding token states. Fuse the updates before inference. There is no next-token loop, second reader or winner-take-all rule.

Use the [filtered split](goemotions.py). Rater counts must reproduce every retained training label. Exclude unclear or empty votes. Use text hashes from later splits only for the overlap check. No label from validation or test enters training. Compare the following recipes with seed 42:

1. `hard`: 43,252 comments, one for a label with at least two votes and zero otherwise.
2. `votes`: same comments, 70% of each hard target plus 30% of the fraction of people who chose it.
3. `pairs`: keep `votes` and join 4,096 pairs of training comments. Each component has exactly one non-neutral label and the two differ. Sample components with replacement and a connector uniformly from “ and ”, “ but ”, a semicolon and space, or a line break. Take the larger target for each label. Exclude duplicate joins and matches with development or test text. A join is synthetic, not an additional human judgment. Joining also adds training steps, so any difference here could reflect extra practice.

Train for three epochs, saving each one. Weight **both** terms of each label's binary cross-entropy by its training prevalence raised to −0.35 and divide the weights by their mean. Initialize the biases to training log odds. Use 10% dropout on pooled features. Use AdamW with bias correction, weight decay 0.01, gradient norm limit 1, linear warmup to 0.00035 over 6% of updates and a cosine decline to a tenth of the peak. Use length buckets of eight tokens and at most 32 comments per update. Keep the optimizer and learned weights in float32. Run training projections in bfloat16 and fused evaluation projections in float16. Never truncate.

## Choose without consulting the public tests

Apply the [same five-fold procedure](affect.py) to the 5,414 development comments for every candidate and reference. Keep duplicates in the same fold. Rank candidates by the average of macro F1 and mean average precision. Break exact ties by the number of exact mixed sets, then micro F1, then the listed recipe and epoch order. Report empty answers, exact sets, partial answers, extra labels, complete misses and false mixtures. Count a mixture when at least two labels other than neutral apply.

If the selected model still trails a specialist on macro F1 or mean average precision, or misses more complete mixed sets than the packaged decoder, record the shortfall and fix the next hypothesis before more development experiments. Use the same selection rule. Repeat the selected training recipe with seeds 43 and 44 as stability checks. Keep seed 42. Do not select another seed, recipe or threshold after opening the tests. Examples that motivated the work, including the baker, are demonstrations only.

Rerun the chosen model on single comments using the shipping precision. Fit all 28 cutoffs on the full development split, [keeping ties intact](affect.py). Fit the [five balanced cutoffs](group_cutoffs.md) on those same scores. Freeze the reader, cutoffs and input order before comparing with the earlier results.

## Compare the same decisions

Replay all 5,427 GoEmotions test comments and all 5,528 English BRIGHTER rows. Use the exact seven [reference checkpoints](specialists.py) and previous Socialite reader. Verify the digests, label order and full earlier results before accepting comparisons. Primary: macro F1 over the 28 labels. Also report mean average precision without any cutoffs, micro F1, complete mixed sets, extra feelings, empty answers and individual labels. On BRIGHTER report the same two mappings for every reader: any individual label crossing its original cutoff, or the maximum group score crossing the group's balanced cutoff. Do not use BRIGHTER labels for model selection or calibration.

For each panel compare the new reader with all eight earlier readers on 10,000 paired resamples with seed 1776. Resample whole normalized comments, keeping repeated rows together. Give ordinary 95% and Bonferroni-adjusted intervals per panel. Claim a clear lead over the field on one measure only if the lower adjusted bound is positive against every other reader on that measure. These are replays of public benchmarks with known earlier results. They do not establish that a model leads on unseen conversations. Test new writing separately.

## Time the same work

Use one comment per call, from input text to synchronously materialized labels. Report model loading separately. Use the same ordered comments, warm each reader first, alternate order over at least five rounds, and report median and range. Include tokenization, pooling and both sets of cutoffs; exclude file transfer and model loading from warm timings. Count outputs, check labels and report the machine, precision and input lengths. The decoder already uses a non-generative readout, so a difference here would compare complete implementations, not prove an effect of diffusion or an attention algorithm.

## Development, before any public test

All three seed-42 recipes finished three epochs. Ranking uses the mean of macro F1 and mean average precision on the 5,414 development comments, then exact mixed sets. The specialist numbers are the single-comment development scores in [benchmarks/affect/calibration.json](../benchmarks/affect/calibration.json).

| Candidate | Macro F1 | Mean AP | Exact mixed sets | False mixtures |
| --- | ---: | ---: | ---: | ---: |
| Mean of hard epochs 2 and 3 | 55.64 | 57.12 | 156 / 712 | 776 |
| Votes, epoch 2 | 55.80 | 56.69 | 153 / 712 | 685 |
| Hard, epoch 2 | 55.18 | 56.95 | 160 / 712 | 854 |
| Cirimus ModernBERT large | 54.91 | 56.48 |  |  |
| Cirimus UltraBERT | 54.08 | 56.70 |  |  |

The averaged hard reader leads every specialist on both measures here. It still gets only 156 of 712 mixed sets exactly and adds a second feeling on 776 of 4,702 other comments, so the locked follow-up trains label attention before any test comparison. These numbers are not a public result.

## After label attention and the four weighting changes

Thirty-nine candidates were ranked by the mean of macro F1 and mean average precision, then by exact mixed sets. The leader is the mean of all three epochs of the agreement fit.

| Rank | Candidate | Macro F1 | Mean AP | Exact mixed sets | False mixtures |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Agreement, epochs 1–3 mean | 56.90 | 57.69 | 156 / 712 | 734 |
| 2 | Label attention, hard, epochs 1–3 mean | 56.44 | 57.33 | 164 / 712 | 766 |
| 3 | Label attention, votes, epoch 2 | 55.98 | 57.48 | 172 / 712 | 914 |
|  | Cirimus ModernBERT large | 54.91 | 56.48 |  |  |
|  | Cirimus UltraBERT | 54.08 | 56.70 |  |  |

The lead is 1.98 points of macro F1 and 0.99 points of mean average precision. The second is under one point, so the locked rule does not treat this as settled and the public test stays closed. The leader adds a second feeling on 734 of 4,702 other comments, below one in six, but still gets only 156 of 712 mixed sets exactly.

Repeating the agreement recipe with seeds 43 and 44, and averaging each the same way, scored 54.95 / 57.96 and 56.00 / 57.28. Both rank below the seed-42 average. The result depends on the seed, so seed 42 is not evidence that the recipe itself leads.

## Does averaging the three seeds hold up?

Written before scoring it. The three agreement runs share one recipe, one initialization scale and the same 43,252 comments, and differ only in the seed. Take the uniform mean of all nine checkpoints, seeds 42, 43 and 44 across epochs 1, 2 and 3, using the same product-mean rule as the within-run averages. Score it once on the 5,414 development comments. Keep it only if it beats every single-seed candidate on the mean of macro F1 and mean average precision. Otherwise the disagreement stands and no seed is promoted. No test labels, no new text, one pass at inference.

It scored 55.85 macro F1 and 57.95 mean average precision, a combined 56.90 against 57.29 for seed 42 alone. The product check was within 1.7e-8. It gets 162 of 712 mixed sets exactly and adds a second feeling 812 times. It does not beat the single-seed candidates, so nothing is promoted and the public test stays closed.

## Public panels, seed 42 only

Cutoffs for seed 42 come from one-comment readings of the 5,414 development comments. Those readings differ from the ranked batch file by at most 0.038, and only three comments differ by more than 0.01. The median difference is 0.0000015. The same cutoffs score both panels below. Seeds 43 and 44 already lost on development, and their test scores follow.

On all 5,427 GoEmotions test comments, one comment at a time, macro F1 is 56.43 and mean average precision is 58.00. The published table is led by Cirimus UltraBERT at 55.75. Exact comment matches are 2,297. Of 667 comments with two or more non-neutral labels, 151 are exact, 19 add an extra label, 362 are partial, and 135 miss the mixture. The reader also adds a second feeling on 779 of the other comments and returns nothing on 225.

The same average of epochs 1, 2 and 3, with cutoffs fit on each seed's own one-comment development readings, scores 54.61 for seed 43 and 55.90 for seed 44. Seed 43 is below UltraBERT. Seed 44 is 0.15 above it and 0.53 below seed 42. Exact mixed sets are 142 and 155. The lead does not repeat, so seed 42 stays an outlier.

On the 712 development mixtures, the missed label is usually a near neighbor of one that fired, such as anger with annoyance or admiration with approval. Its score sits a median of 0.17 below its cutoff. Lowering every cutoff by 0.05 raises exact mixtures from 172 to 176 and false mixtures from 734 to 1,173, and macro F1 falls from 59.11 to 56.84. Dropping a second label that is far below the top score cuts false mixtures and also cuts exact ones. Neither change is kept.

On the five most common neighbor pairs, 72 development comments have exactly one of the two labels. The missed label is the lower of the two scores in 71 of them. The agreement head multiplies two sigmoids, and those scores still move together. Separating them needs another fit. That fit needs about 25 GiB free. After clearing the Rust download cache, 19.7 GiB was free, and a device test was using Xcode.

## Next fit, written before it runs

Keep the agreement targets: the first head learns whether anyone voted for the label, and the second learns the two-vote label only when the first is on. Change only the second-head loss. When a training comment has exactly one label of a pair below, add the hinge `max(0, 0.15 - (logit of the present label - logit of its partner))` to the second head. Counted on the 43,252 training comments before this sentence: anger and annoyance co-occur 269 times, with 1,296 anger-only and 2,198 annoyance-only; admiration and approval co-occur 244 times, with 3,876 and 2,690 alone; annoyance and disapproval co-occur 178 times, with 2,289 and 1,844 alone; confusion and curiosity co-occur 211 times, with 1,152 and 1,975 alone; admiration and gratitude co-occur 279 times, with 3,841 and 2,331 alone. The hinge applies only to the alone counts. Use seed 42, the same three epochs, and the same development ranking. Do not read the test. Keep the result only if exact mixed sets rise above 172 and macro F1 does not fall below 56.90. One seed. If it fails either bar, record it and stop that recipe.

## English BRIGHTER, seed 42 only

This section scores the 5,528 English BRIGHTER rows with those same frozen cutoffs.

The original rule applies each of the 28 cutoffs, then takes the group if any member label fires. The balanced rule takes the highest score inside each of the five groups and uses a cutoff fitted on development so a miss and a false alarm count the same. Neither cutoff used a BRIGHTER label. Seeds 43 and 44 were not run.

| Mapping | Macro F1 | Best published reader |
| --- | ---: | --- |
| Original | 37.04 | Fyaronskiy ModernBERT large, 39.11 |
| Balanced | 56.56 | The earlier Socialite reader, 56.21 |

The original mapping is fourth, behind Fyaronskiy (39.11), the earlier Socialite reader (38.47) and Cirimus UltraBERT (37.41). The balanced mapping is first by 0.35 points. That is one seed of a recipe whose other two seeds lost on development, so it is not a lead for the recipe. Mean average precision on the collapsed group scores is 62.93, below the earlier Socialite reader at 63.99.
