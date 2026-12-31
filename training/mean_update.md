# Can a single trained update be less sensitive to the training seed?

**Averaging made the reader worse on context pairs.** All three [individual runs](directness.md) matched more passages and solved more pairs than the single combined update. The combined reader matched 30 of the original 34 controls, but missed five of the 16 indirect claims in development.

| Update | Complete /96 | Both versions /20 | Several signals /24 | Empty /16 | Implied /16 | Unmatched | Abstentions | Controls /34 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 42 | 79 | 18 | 21 | 16 | 14 | 9 | 5 | 27 |
| Seed 43 | 81 | 15 | 23 | 16 | 12 | 9 | 3 | 30 |
| Seed 44 | 82 | 14 | 23 | 13 | 15 | 12 | 1 | 27 |
| Combined | 76 | 13 | 22 | 15 | 11 | 11 | 5 | 30 |

For example, “Alderwick.” can answer a question about a place to settle or a train connection. The combined reader abstained on the wish to settle there. Against seed 42 it fixed four readings and lost seven. The [selection file](../benchmarks/affect/mean-update/42/selection.json) lists each gain and loss. The reader matched 18 stated needs, but the other checks below ruled it out. We stopped before fitting the second group or requesting new test writing.

## What we fixed before scoring

We set the study rules before scoring the first 160 exchanges. The separate comparisons of the unmodified and evidence readers stay unchanged. No outside answers or test labels enter a fit or select a threshold. Use exactly the earlier 320 training exchanges, 96 development passages and 34 controls. Keep their annotation and scoring rules.

On development, the fixed directness check preserved 14 implied items with seed 42, 12 with 43 and 15 with 44. The errors differ. The same check cannot correct an abstention or an empty answer into a needed claim. First verify that at least one implied signal was missed in one repeat and found in another and that incorrectly calling a signal stated accounts for less than half of implied misses in total. Stop if either condition fails. We will not constrain the model to emit a claim or copy any available quote: an exact span alone is not evidence that the writer needs something.

Test **one** update, the equal arithmetic mean of the three fourth-epoch retention deltas at the query and value projections of the last attention block. These are the actual low-rank products, not averages of the two factors. Use the MLX orientation: concatenate the three left factors along the output width and the three right factors along the input height, dividing only the latter by three, with scale eight unchanged. No dequantization or modification of stored base weights. Keep the rank-24 factors in float32. Use the same earlier-turn-aware generator, the same single question-aware passage check and the fixed reply-only directness check. No inference-time vote, prompt variants, normalization change, label postprocessing, conditional adapters, checkpoint choice, added examples or retraining of shared classifiers.

Require one installed rank-24 adapter, no other trainable path and no changes to the base decoder's scores. Check the two linear updates against the explicit average of the independent products on a fixed test matrix with distinct rows, before casting to model precision, and verify the read-back of serialized factors. Reject a wrong seed, task, training checksum, target, rank, dtype, scale, shape, nonfinite value or mixed epoch. Check the full output on both splits against the original parser. Report every run and factor-file size.

Require the seed 42 directness selection thresholds for the first combined update: both original development and control gates, at least 78/96 complete, 17/20 correct pairs, 14/16 implied items, 17 correctly stated needs and at most 10 unmatched items. Also require at least the lower median of the three single-seed passage counts minus one and at least their median number of correct pairs. Report any losses relative to all three. A failure stops this study; do not select a better-performing single or try another weighting.

If it qualifies, train one independent set of replicas with the same fixed recipe, seeds 45, 46 and 47, and nothing shared except the identical frozen training features, data and evidence weights. Average their products with the same arithmetic. This second combined update must satisfy the same 78/17/14/17/10 gates plus the two original checks. Never choose it over the first triplet. Failure stops this study. If both pass, seal all inputs before requesting another fresh 160-exchange comparison under the identical exchange and blind-interpretation protocols. The comparator is the unmodified public reader, not the best seed. Report the previous experimental evidence reader separately on its own test. The fresh comparison, including a no-new-unsafe-claim veto, is necessary for adoption. Any later use of a released test must be identified as a replay.

## Reproduce the average

Run the [directness study](directness.md#reproduce-the-comparison) first. The [three source updates](../benchmarks/affect/mean-update/42/model.json) have 139,264 parameters and take 557,400 bytes each. The combined rank-24 update has 417,792 parameters and takes 1,671,528 bytes. It runs once per token alongside the frozen decoder. The earlier fits keep their original arithmetic.

```sh
MLX_ENABLE_TF32=0 python -m training.mean_update
for result in dev control model selection; do
    cmp ".cache/affect/mean-update/42/$result.json" "benchmarks/affect/mean-update/42/$result.json" || break
done
```

The [precision checks](precision.md) explain why we changed how the adapter multiplies its factors before measuring any result. The experiment checks the installed projections against an independent sum and verifies that the original reader still returns the same answers. To replay just the scoring on a CPU, run `python -m unittest discover -s tests -k test_reply_only_check -v`.
