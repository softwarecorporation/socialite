# Can the reader protect neutral statements without losing the feeling?

This is a new, validation-only follow-up to the completed eight-choice study. It concerns one forced answer, not the separate 28-label command or the attribution of requirements. The earlier tests are no longer unseen and cannot qualify another reader. Do not fit or select on them or borrow anybody else's scores. Use only the same two local measurements of one frozen 9B decoder on the 2,312 eligible validation comments. Do not fetch any new labels.

[Ghazi et al., §3.1.1](https://aclanthology.org/W10-0217.pdf) describe how separating emotion detection from identification can improve precision for neutral while reducing its recall. [Liang et al., §3.5](https://aclanthology.org/S19-2060.pdf) show the converse tradeoff for a final “Others” filter. Neither guarantees a benefit on the same text under a single shared model. Explicitly count both kinds of error.

## Keep the choice of feeling fixed

Use the original five validation folds grouped by normalized text. On four fifths, fit the same two-view, equal-weight-per-label multinomial model as before. Its highest non-neutral score chooses one of seven feelings for every row. Fit no new classifier of emotion types. Check that each fitted coefficient and every pooled metric agrees with the published development record. Compare three fixed rules for deciding whether to override the choice with neutral:

1. **Original**: take the overall winning class, including neutral.
2. **Margin**: subtract the neutral score from the highest non-neutral score of that same fit. Adjust only the neutral cutoff as described below.
3. **Separate**: for each of the two views, use the largest of the seven raw non-neutral scores minus the raw neutral score. Fit one logistic regression to predict whether any of the seven applies, with these two features, an intercept, equal weight per binary group and the original standardization and ridge penalty. This is the only candidate. No new forward passes, choice of seven-way model, calibration temperature, confidence correction or exclusions.

For both **margin** and **separate**, use exactly the same allowance on the four fitting folds: no more false emotion predictions on neutral comments than the unadjusted trained classifier on those same rows. Choose the lowest feasible threshold, retaining ties together. A score equal to the largest excluded neutral value stays neutral. No score distribution or target frequency on the held-out fold enters the threshold. This is a constraint, not a claim that performance on other writers will match it.

## Stop or test again on new writing

On the pooled held-out folds report the confusion matrix, accuracy, mean recall, neutral false positives, missed emotional comments and wrong named feelings. Compare with the two threshold controls, the original raw classifier and direct question, and both original single-view calibrations. Check for an impossible claim by computing the best number correct if a perfect gate could see the labels but could only use the fixed choice of feeling. This upper bound is never a model result.

Require the candidate to match or improve both the number correct and mean recall against **margin**, increase at least one by half a percentage point, give no more than one percentage point of neutral recall back against the raw classifier, meet or beat its accuracy, and improve mean recall against it by at least half a point. Never pick the other rule if the candidate fails. If it qualifies, freeze the full fit and collect new writing before any external claims. Only a new comparison counts as independent. Report every development outcome. No change to production behavior from this exercise.

## A separate check got five fewer comments right

Both ways of limiting false alarms matched **1,960 of 2,312** answers. The separate check mistook three more neutral comments for feelings, missed seven fewer feelings and named the wrong feeling four more times. It fell short of the original classifier’s 1,965 and the margin control’s mean recall. **It did not qualify.** We did not try the check on either test set.

| Decision rule | Correct | Mean recall (%) | Neutral called emotional | Emotion missed | Wrong emotion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classifier | 1,965 | 68.08 | 123 | 170 | 54 |
| Direct question | 711 | 52.31 | 1,343 | 11 | 247 |
| Calibrated classifier | 1,711 | 78.58 | 470 | 46 | 85 |
| Calibrated question | 967 | 58.53 | 1,102 | 40 | 203 |
| Combined | 1,717 | 79.41 | 467 | 43 | 85 |
| Combined with margin cutoff | 1,960 | 68.75 | 122 | 179 | 51 |
| Combined with separate check | 1,960 | 68.48 | 125 | 172 | 55 |

Even a perfect neutral decision using the validation labels would leave 110 wrong names among the seven feelings. Its ceiling is 2,202 correct and 85.69% mean recall. Identifying neutral is only part of the problem.

After the [validation fit](choice_fusion.md), run `python -m training.neutral`. Compare `.cache/goemotions/choice-fusion/neutral.json` with the [saved cutoffs, fits and confusion matrices](../benchmarks/affect/choice-fusion/neutral.json). The check recomputes the full and grouped controls, preserving the original array layout. Indexing the complete matrix through an all-true mask changed one fit by about 5 × 10⁻¹⁵, enough to fail the exact reproduction check. We restored the original layout before scoring rather than relaxing that check.
