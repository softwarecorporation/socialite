# Does a writing session shift the decision?

A classifier can give a playful reply a higher score than a sincere one and still call both serious. If a certain style of dialogue raises or lowers both scores, comparing the two replies during training may not fix the offset. Test whether the mean differences between writing sessions contribute to the problem. No session names or example pairs are available at inference.

## Separate session differences from task differences

Use only the original two sets of block-27 states. Standardize each column on the current fitting rows. Within each training file subtract the mean for each combination of scenario type and binary label. A scenario is one of four types: a single call, one reply with two histories, two replies with one history, or a swap with two of each. Average these residuals by session. The right singular vectors of this matrix span the directions in which session averages differ after accounting for label and scenario mix.

Compare the unmodified fit, a shuffled control and the actual session directions. For the control, shuffle whole scenarios between sessions within each file, type and count of serious calls. Preserve each session’s number of scenarios of each kind. Use NumPy’s default generator with seed 907, in input order, separately for each fitting set. Use the same number of directions for both fits: the smaller of the two ranks, counting singular values greater than one millionth of the largest. Discard smaller directions first.

If Q contains the retained orthonormal rows, add 99 × 0.6 / 2 times the sum of squares of QW to the original loss on the two columns W. This raises the penalty in those directions from 0.6 to 60, the upper end of the [earlier comparison](matched.md#constrain-how-much-the-classifier-can-learn-from-each-feature). Other directions still have penalty 0.6. The classifier sees the original inputs during fitting and prediction. Only the training penalty uses Q. Keep the dropout seed and class weights identical across all three fits.

## Check on writers the fit never saw

Use the [three writer folds](interactions.md#omit-five-writing-sessions-at-a-time). Fit each condition on two folds and predict the third with seed 42. Exclude all held-out rows from session averages and standardization. Calibration on the development calls uses one temperature and cannot change a binary decision. Count all 412 pairs, including the two in each of 95 swaps. Within each session with pairs compute the fraction with both answers correct. Do the same for sessions with swaps, requiring all four. Average the two session means with equal weight. Count each single-row scenario separately for single-call accuracy.

For every pair that all three fits order correctly, count how often each fit puts both replies on the same side of the decision boundary. A tie between classes counts as serious. Require fewer such mistakes with the real sessions than with either control. Also require at least two percentage points more on the average pair and swap measure than both controls and at most one percentage point lost on singles versus the original.

## Check the full classifier

Independently repeat the [matched development comparison](matched.md#score-each-change-against-the-same-control) on all three conditions with seeds 42, 43 and 44. Recompute the two bases after omitting the six writers. Reproduce the published direct control. Require all the [same score, seed, history, serious, sarcasm and single-call checks](readings.md#decide-without-test-calls) against the original, and a higher mean than the shuffled control. Report both checks even if the first one fails. Do not try other strengths, ranks or shuffles. A session can differ in topic as well as style. A pass cannot isolate style as the cause.

Only a pass on every requirement justifies a fresh test. Keep the eleven-way classifier fixed, freeze the recipe, five fits, inputs and scoring first, and use seed 42 as primary. No result on either published ranking, a human study or another test may select a model.
