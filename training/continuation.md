# Is ten epochs enough for the emotion classifier?

The [original study](emotions.md) ends at ten epochs. All seven objectives improved on both development measures from epoch five to ten for the linear readout of three blocks. Those curves share a seed, labels and inputs. They motivate one more experiment, not seven independent findings.

The original 72-candidate selection and its test stay fixed. This second study tests **one change** before we open any of the held-out comparisons. It uses the same 43,252 training comments, their published labels and the same frozen decoder states. No specialist predictions, new text or validation results choose the training budget.

## Compare two points along the same fit

Keep the three-block linear readout, 80% binary cross-entropy and 20% label ranking. Run the original ten epochs, then continue for 30 more at 0.00006, the end of the original cosine schedule. Keep optimizer moments, step number, shuffle and dropout streams. No restarts or intermediate candidates. Compare epochs ten and forty of the same fit. Repeat with seeds 42, 43 and 44. This tests the effect of more updates, including more weight decay. It can't isolate why a gain occurs.

Use five groups of training comments. Assign each by the first four bytes of its normalized text digest modulo five, as in the original study. For each group, learn the weights and feature statistics on three groups, calibrate on the next group after the one held out (wrapping around), and predict the held-out group. Rotate until every training comment has one pair of out-of-fold predictions per seed. Keep every copy of a comment together. Neither the original validation split nor any test split enters this comparison.

Report macro F1, micro F1, exact sets and mean average precision on the pooled held-out predictions for each seed at each epoch. Report the fraction of label decisions that change. Compare the objectives on the training data with dropout off. Lower training loss with flat or worse held-out scores argues against a useful increase in training. Lower loss alone never qualifies a candidate.

## Decide before scoring either reader on the test

Only proceed to a second test reader if all three seeds improve both macro F1 and mean average precision, the mean gains reach **0.5 and 1.0 percentage points** respectively, and mean micro F1 doesn't fall. Otherwise stop this study at the training comparison. These are practical thresholds, not significance tests. The fits reuse training data. Report all six outcomes regardless.

If eligible, fit on all training comments with seed 42. Verify that epoch ten reproduces the original fit, calibrate epoch forty once on single-comment validation predictions and keep both readers frozen. No later switch based on validation, public test or transfer scores. Keep the original seven paired comparisons. For any claim about the second reader, use the same 10,000 paired test draws with simultaneous 95% intervals over 15 contrasts: both readers against all seven specialists and each other. A tie or interval crossing zero is inconclusive. Both results stay public. No further selection on this test.

## Thirty more epochs did not close the gap

We kept the ten-epoch model. Continuing the same fit changed fewer than 0.8% of label decisions for each seed. Mean macro F1 rose by 0.073 percentage points, micro F1 by 0.090 and mean average precision by 0.015. Macro F1 fell for seed 43 and mean average precision fell for seed 44. None of the forty-epoch fits went on to the public test.

| Seed | Epoch | Macro F1 | Micro F1 | Mean AP | All labels correct out of 43,252 | Training loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 10 | 48.704 | 57.126 | 46.950 | 14,931 | 0.18001 |
| 42 | 40 | 48.774 | 56.988 | 46.950 | 14,972 | 0.17614 |
| 43 | 10 | 48.668 | 57.152 | 46.810 | 14,932 | 0.18004 |
| 43 | 40 | 48.638 | 57.190 | 46.904 | 15,011 | 0.17616 |
| 44 | 10 | 48.644 | 57.007 | 46.901 | 14,927 | 0.18003 |
| 44 | 40 | 48.824 | 57.377 | 46.853 | 15,020 | 0.17616 |

Training loss fell for every seed. The table averages that loss over the five fitting partitions. The other columns use predictions on comments excluded from fitting and calibration. Each model trains on three fifths of the original training comments, so compare the two rows for each seed here, not these scores with the full fit on validation.

To reproduce the [folds, losses and decisions](../benchmarks/affect/continuation.json), first [encode the training comments](emotions.md#retrain-the-readout). Then run:

```sh
"$M" -m training.continuation fit
"$M" -m training.continuation compare
cmp .cache/goemotions/continuation/comparison.json benchmarks/affect/continuation.json
```
