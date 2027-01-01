# Which mistakes should affect the ranking most?

A person who wants a particular cabin may need its step-free entrance. If another cabin also has one, the first isn't essential. If nobody has checked the other entrance, we can't say. The [previous classifiers](necessity_order.md) often ranked the requirement above both other versions of the same story. Across different situations even the best single cutoff, chosen with the key visible, recovered only 61 of 144 requirements at seven false claims. Can we teach one reader to recognize the cases most likely to mislead it?

Use only the 432 fictional development passages in [the first exercise](conditions.md) and their intended answers. Test one passage at a time. Don't use a second version when making a decision. No outside predictions or new test stories enter this study. Run only if the [substitute check](routes.md) doesn't qualify. Fix this plan before scoring that check.

## Change what the classifier learns

Use two sets of features. Start with the [same four readings](necessity.md) as before. In the second set, add the named substitute question in each of its six orders. Average the six block-26 states. Restore the answer meanings before averaging the three scores and centering them within each passage. Treat this state and these scores as two more groups for the original standardization. A reading using both sets takes ten passes of the same local 9B model.

Fit one linear score for “essential” against the other two cases together. For all six fits per split, use double precision, the same regularization and the same normalization using training rows only. Penalize the intercept like every other coefficient. Minimize each loss below times the number of training passages, plus half the squared length of the coefficients. Reject a fit if any absolute derivative in the original standardized coordinates exceeds 0.0001.

1. **Individual.** Average the binary cross-entropy over passages.
2. **All comparisons.** Give the individual loss four fifths of the weight. For each negative example, average `log(1 + exp(negative score − positive score))` over all real requirements. Average these losses over the negatives and give the result the remaining fifth.
3. **Hard comparisons.** Keep the same split. Replace the last average over negatives with the log of the mean of `exp(4 × loss)`, divided by four. Ties have equal weight. This smooth rule gives more influence to optional or unresolved cases the reader ranks too high. It doesn't discard any example.

[Shi et al., §§2.3 and 6.4](https://dl.acm.org/doi/fullHtml/10.1145/3543507.3583223) study ranking against high-scoring negatives for recommendations. They vary how many negatives to keep. We use a continuous weighting instead and keep the factor four from the earlier group loss. The factor isn't an error rate.

## Keep the decision rule fixed

Use the [previous nested splits and cutoff](necessity.py). Hold one entire writing session out of training and calibration. Predict each of the other seven in turn from the remaining six. Set the cutoff to the higher of zero and the sixth highest score among the 252 negative cases from those predictions. Retrain on all seven and require a strictly higher score to report a requirement. Otherwise preserve the earlier `random_cut` reader's decision about whether a working alternative exists, leaving all other cases open. That three-way classifier uses only the original four readings and the same held-out session. It never sees the key for the passage being scored.

Only **hard comparisons with the new readings** can advance. Keep both untrained questions, the earlier `fixed_cut` and `random_cut` classifiers and the named agreement rule as comparisons. Report complete triples, correct decisions, required actions found, false requirements, false alternatives, correct open answers and changes caused by varying the person's preference alone. For accuracy and requirement recall separately, draw 50,000 paired bootstrap samples of the eight whole sessions with seed 1776 and adjust 95% intervals across all ten comparisons. Also report the [hindsight ceilings](necessity_order.md) for each new score without using them to make decisions.

Require at least 72 of the 144 real requirements, at most seven false requirements, and positive adjusted lower bounds for recall and accuracy against each direct question. Require no fewer correct answers, triples, or requirements found than either earlier calibrated fit or named agreement. Allow no more false alternatives than the earlier `random_cut` fit. Don't advance if any other new fit matches or beats the candidate on correct answers, requirements found and triples with no more false requirements or false alternatives. Don't credit the harder comparisons or the extra readings unless both adjusted lower bounds against the corresponding control exceed zero with no more false requirements.

These are development checks. A pass qualifies a method for a separate test with new situations. The writing sessions have overlapping training sets and all nine passages from a situation follow a common plan. We can't promise an error rate on a new writer. Nothing here changes `signals` or any memory.
