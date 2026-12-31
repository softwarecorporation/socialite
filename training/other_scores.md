# Does it matter which other feelings the model hears?

The 28-label reader assigns each feeling its own score. A second high score could be evidence for the first, evidence against it, or only a sign that this comment is strongly worded. Test this without another decoder, specialist answers, a word list or extra examples. Do not change any of the earlier experiments or the packaged reader. Use only the predictions from epoch ten of the [continuation study](continuation.md), on training comments withheld from each base fit.

[Dembczyński et al., §6.1](https://doi.org/10.1007/s10994-012-5285-8) discuss correcting binary predictions using other labels' scores. [Senge et al., §6.2](https://arxiv.org/abs/1906.02915) distinguish predictions on the fitting examples from out-of-sample predictions. We need both levels of separation: retaining a comment for the second stage isn't enough if its label contributed to learning another input to that stage.

## Keep the predictions from different fits apart

For each of seeds 42, 43 and 44, process each held-out group separately. Its scores come from one decoder head trained on three **other** groups. Reproduce the original results and check the original file hashes first. Never use one outer group's scores to adjust the predictions on another group. That would bring answers across the boundary through the base fit.

Within each held-out group, assign each comment to one of five parts using bytes 4 through 7 (zero-based) of the same normalized text digest, big-endian modulo five. Each part once serves as the final check. Use the next part, wrapping around, for cutoffs only. Fit corrections on the other three. Apply the original F1-maximizing cutoff procedure to every arm, never breaking ties. Where the cutoff part has no positive examples, select none for that feeling on that rotation in all three arms. Count these cases. This is a more limited calibration budget than the original comparison; compare only rows in this study.

## Separate competition from the names of the other feelings

1. **Original** uses the 28 original scores with the new equal-budget cutoffs.
2. **Strength** adds a learned adjustment using the other 27 scores sorted from strongest to weakest within each comment, excluding the target score. This control can see the same values and has the same number of coefficients, but cannot tell which feeling each other score measures.
3. **Identity** keeps those 27 scores in the canonical label order instead. Only this arm is a candidate.

For each target, leave its own log odds fixed (clip probabilities to 0.000001 through 0.999999). Add an intercept and a linear combination of the other raw probabilities, centered using only fitting rows. Fit all 28 coefficients by minimizing the sum of binary cross-entropies plus the sum of the squared coefficients, including the intercept. There is no prescribed number of labels. The correction never uses true labels as inputs, another comment at inference, or corrected scores from another label. The output can still include no feelings or several.

Pool the held-out decisions, keeping the original order. Report macro and micro F1, average precision averaged across labels, exact sets overall and on multi-label comments, neutral false positives and unmatched non-neutral predictions. Also compare average precision inside each rotation for labels with a positive example. Require a gain over the original on macro F1 and mean AP for **each** seed, at least 0.5 percentage points on each on average, and no fall in average micro F1, exact multi-label sets or within-rotation AP. Require higher mean macro F1 and mean AP than the strength control. Never select a control, seed or class subset in retrospect. A failure ends this comparison. Success qualifies the rule only for a separate transfer check: a full fit on training predictions, calibration on the original validation split, and fresh evidence before any change to the default. Neither validation nor test answers or predictions may inform this screening study. An old benchmark run again would be a replay.

## The extra scores hurt the proposed correction

The identity correction reduced macro F1, mean average precision and the number of correct multi-label sets in **all three runs**. Against the unadjusted scores, it lost 37, 30 and 60 complete multi-label sets. The strength control raised macro F1 a little, but it also lost multi-label sets each time. Neither rule went on to validation or test.

| Seed | Reading | Macro F1 | Micro F1 | Mean AP | Exact /43,252 | Multi-label exact /7,086 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 42 | Original | 45.98 | 55.55 | 46.95 | 14,092 | 1,143 |
| 42 | Strength | 46.23 | 55.39 | 47.13 | 14,335 | 1,131 |
| 42 | Identity | 45.95 | 55.12 | 46.87 | 13,805 | 1,106 |
| 43 | Original | 45.92 | 54.97 | 46.81 | 13,569 | 1,133 |
| 43 | Strength | 46.08 | 54.95 | 46.98 | 13,898 | 1,100 |
| 43 | Identity | 45.76 | 54.51 | 46.76 | 13,263 | 1,103 |
| 44 | Original | 45.81 | 55.12 | 46.90 | 13,777 | 1,147 |
| 44 | Strength | 46.07 | 55.13 | 47.09 | 14,162 | 1,119 |
| 44 | Identity | 45.61 | 54.91 | 46.86 | 13,693 | 1,087 |

F1 and AP are percentages. Multi-label counts here include any reference with at least two checked labels, including neutral. The separate [mixed-feelings test](mixed.md) requires two non-neutral feelings. Every label had a positive example in each cutoff group. The lower starting F1 here reflects the smaller groups used to set cutoffs. The original mean AP, which does not use the cutoffs, matched the earlier training run.

Run `python -m training.other_scores fit` and `python -m training.other_scores compare` after the [continuation fits](continuation.md). The first command checks the 15 original epoch-ten prediction files, then fits the corrections. Compare the aggregate files in `.cache/goemotions/other-scores/` with the [published records](../benchmarks/affect/other-scores/). They include per-label F1, errors, calibration counts and within-group AP. No comment text or row-level predictions are included.
