# Can a question about the writer help with real comments?

The [mixed-feeling test](voices.md) changes who feels something in carefully written pairs. Real comments don't come in pairs. The people who rated them didn't necessarily try to separate the writer's feelings from another person's. This test asks how the same fixed question compares with eight classifiers on a common set of English BRIGHTER comments. It cannot tell us whose interpretation is right.

We already know the classifiers' [full-panel results](../benchmarks/affect/within_group/). These comments are new to `writer --multiple`, but the panel is familiar. Don't change any question, weight, cutoff or selection after seeing this comparison. Run locally for research only. Publish aggregates, never text, identifiers, individual decisions, states or ratings.

## Pick the sample without looking at answers

Use the same 5,528 English test rows as before, in release order, after the overlap check. Permute their positions with NumPy's default generator and seed 1776. Take the first 256 positions without replacement. Retain duplicates, keep the original text and check all 2,560 prompts before running the model. If any input is invalid or too long, stop rather than dropping or replacing it. This is a small check to bound the cost of ten readings per comment. Never choose a sample for its label counts.

## Compare judgments on exactly the same comments

Use all five groups in the same order. The only candidate is the two-order writer question. Record each single order as a control. Compare against both the maximum and noisy OR for the original local classifier and each of the seven Hugging Face specialists. Verify every cached score file, the order and model revision against the full-panel comparison. Keep the earlier cutoffs from the 5,414 GoEmotions validation comments. Don't train or calibrate on BRIGHTER or ask an outside service to read a comment.

Count exact sets, false calls, misses and per-group matches. Include micro F1 and macro F1. For each of the 18 gaps in macro F1, use 25,000 paired bootstrap draws with seed 1776, keeping every copy of a normalized comment together. Report ordinary and simultaneous 95% intervals with Bonferroni correction. Keep a missing group in the average at zero F1 if nobody predicted it and no reference included it.

Only credit a lead over a particular reader if the simultaneous lower bound is positive. To say the fictional gain carried over to this sample, also require more exact sets, no micro F1 loss and no increase in false calls or misses relative to the original local maximum. Report either outcome. Leave the original reader and all cutoffs alone.
