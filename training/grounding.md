# Would a slower reading help?

The [two-view classifier](../benchmarks/replication/selection.json) is the primary result of round two. It stays fixed. Its two inputs ask about examples and factual support. On development data this fit solved 10 of 40 reply swaps. A locally generated caption raised that to 15, but the selection score rose by only 0.0183, below the 0.02 cost threshold. Neither count is a test result.

Before scoring the second set of calls, we added one separate experiment without the speed constraint. Can a short description of the literal consequence and its fit to the situation help? We report this as a secondary comparison, including losses. It cannot replace the primary result. The first 274 calls are a regression check for both.

## Choose one slower reader without seeing the new scores

Use the same 9B decoder, the same [1,425 calls and three development sets](replication.md), and the same score, including the second fit that omits all 358 calls from six writers. Use only the training and development data for every choice. Do not read the new outside answers, new test predictions or their scores until both sets of weights are committed.

1. Keep the strongest caption-only recipe from the [development sweep](../benchmarks/replication/tune.json): blocks 20 and 24 with regularization 0.6. This is the comparator for the slower reader.
2. For a new input called `consequence`, ask the same decoder to describe the relevant facts, what taking the final remark literally would mean and how the two fit. Generate greedily, with a limit of 96 tokens and the same stop markers as `caption`. Append the same fixed decision prefix. Keep no generated text. Use no other model, tools, later reactions or previous examples from the session.
3. Keep the caption comparator’s loss and calibration. Compare blocks 16, 20, 24, 27, 30 and 32 separately, then the two best together. Rank by the same mean over seeds 42, 43 and 44 throughout. Prefer the first in an exact tie, including the caption comparator.
4. Test the strongest individual `consequence` block with block 27 of `examples`, and separately with block 27 of `evidence`. Feed the two states to a single linear classifier. Require a gain of 0.01 over the best single input for either extra input. Fit no further variants.
5. Freeze the winning slower recipe and weights for seeds 42 through 46 before scoring. Keep seed 42 primary. Preserve the eleven-intent weights for each seed. Report the score and complete comparisons of the other candidates on development, even if the original caption wins.

## Test the two readers together

Use the same 274 new calls, seven complete outside responses, 80 history pairs and 48 crossed situations for the secondary comparison. Do not request more answers from providers. Also run the two original call sets, separately marked as previously seen. For this extra condition, score full context only. Use the [same units for paired intervals](replication.md), count every error and compare serious and playful recall separately. Report variation across fits. Compare the two local readers’ elapsed time on identical inputs with warm weights. Timing is specific to one machine.

Call a change on the new 274 calls a clear gain only if its 95% paired interval against the primary reader is above zero. Check pair and swap counts separately. Use the same standard against each outside model and identify ties, reversals and inconclusive differences. The extra comparison is exploratory. None of these tests measures spontaneous speech.
