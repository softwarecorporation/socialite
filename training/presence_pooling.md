# Does the same evidence support a wish and a requirement?

“A bedroom downstairs” could be a preference or a condition for getting home from hospital. The six [signal questions](presence.md) share one set of weights. An extra offset for each question lets the reader say yes more often to one question than to another. It cannot change how much a particular clue matters.

## Compare three ways of sharing the same evidence

Use the saved six questions, states, answer scores, targets and order from the independent study. Do not read new text or change the decoder. Keep the same standardization, two groups, six intercepts, binary loss and penalty on all parameters. Change only the question slopes:

* **Shared:** one vector applies to all six, as in the independent study.
* **Separate:** one vector per question. No part of the vector comes from other questions.
* **Partial:** sum a shared vector and one question-specific vector, then divide by the square root of two. This keeps the squared length of the expanded input unchanged relative to both controls. Each part receives the same penalty. This is the only candidate.

[Evgeniou and Pontil](https://doi.org/10.1145/1014052.1014067) split each task's weight into a shared part and a correction. Here each task asks about one person and one kind of signal. We use logistic loss, not their training program, data or margin loss. Fit once from zero in double precision. Do not adjust the proportion of shared information or the decision threshold. Reconstruct the gradients and verify all exported scores. Check that the full shared fit repeats the independent predictions.

## Hold out complete writing sessions

Within each of the two training files, sort the eight session prefixes alphabetically. Assign them in order to folds 0, 1, 2, 3, 0, 1, 2, 3. Refit all three methods on each set of twelve sessions. Estimate the means and standard deviations again for each fit. Each of the 640 passages gets one prediction from a reader trained on other writers' sessions. Keep both versions of each repeated reply in the same fold. Report complete sets, complete pairs, false additions, role swaps, wishes and requirements matched. Count the number of sessions that improved and that regressed. These are checks on the training domain. Those sessions share a model and writing instructions.

To advance, partial sharing must beat the shared reader on complete sets out of fold and lose no complete pairs or matched wishes and requirements. It must add no extra false positives or role swaps and equal or exceed the separate reader on complete sets and pairs. Report all three full fits on the two known development panels whether or not this check passes. Keep those panels separate. Require the same comparisons on their combined counts, plus all [independent development conditions](presence.md#count-a-role-swap-as-an-error) against the original and both answer controls. If either check fails, stop at development. Any further claim needs a new independent test. No predicted label is evidence of consent.
