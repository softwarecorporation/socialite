# Can the raters tell us which other scores to trust?

The [earlier fit](other_scores.md) used all 27 other emotion scores to adjust each decision. It lost correct sets of feelings in all three runs. Some of the 27 scores may be irrelevant. Does the pattern of votes indicate which to keep? This is a training-only check on the same data. No new validation or test results enter it.

[Tsoumakas et al., §2 and Table 3](https://mklab.iti.gr/files/ecml09_mld.pdf) suggested using just five correlated scores per label, including the score for that label. We keep the four strongest other relationships by absolute correlation. [Davani et al., Table 3](https://aclanthology.org/2022.tacl-1.6.pdf) kept individual raters separate. Their 82-rater model improved two of six binary tasks. We don't retain rater identities. Two emotions can attract votes on the same comment without the same person choosing both.

## Keep every input except the four neighbors fixed

Use [the original training rotations](other_scores.md#keep-the-predictions-from-different-fits-apart), seed by seed. For each of five frozen base fits, use only the comments held out of that fit. The five inner rotations hold out one part to score and the next to set cutoffs. Select neighbors and fit the correction on the other three parts only. All copies of the same normalized text stay together. Never use one fit's scores to adjust another's.

For each of the 28 targets compute a separate list of four neighbors. A constant column has zero correlation with every other column. Resolve ties by the original label order and exclude the target itself. Use these three rules:

* **Votes**, the only candidate. Rank the other labels by the absolute Pearson correlation of the two fractions of raters selecting them. Give each comment equal weight. Check that two or more votes reproduces every training label.
* **Hard labels**. Use the same calculation with the published binary labels. This is the absolute phi coefficient.
* **Unrelated selection**. Draw four other labels without replacement in the order given by NumPy's default generator with seed 1776. Draw once per target in label order and keep the lists fixed. This controls for using only four scores. A drawn label can happen to be related.

Keep the same target log odds as an offset, intercept, centered neighbor scores, regularization, optimizer and cutoff rule as before. No votes enter inference. Repeat the uncorrected decisions and verify all their earlier counts. Compare with the earlier dense and sorted fits as well. For each rotation retain the chosen indices and fitted coefficients locally so an independent check can replay them. Publish no comment, rater, per-comment score or identifier.

## Keep the earlier target

Count macro and micro F1, mean average precision across labels, within-rotation AP, false calls and exact sets overall and on multi-label comments. Require higher macro F1 and mean AP against no adjustment for each seed and at least half a point on both on average. Require no fall in mean micro F1, within-rotation AP or multi-label exact sets. Also require higher mean macro F1 and mean AP than every other correction. Only a pass allows an independent follow-up. Don't promote a control, change the packaged model or report an old test as unseen.
