# Can one reading change the weight of the other?

The call classifier adds evidence from two prompts. It applies the same weights to the reader’s fact check no matter what the examples prompt suggests. This experiment tests whether the fact check is more informative when the two prompts agree or disagree. It uses only the [1,425 training calls](../data/README.md#fresh-comparisons-after-the-first-release). No new decoder run or test answer enters the comparison.

## Omit five writing sessions at a time

Within each of the four training files, sort session names and assign them to folds 0, 1 and 2 in turn. Fit on two folds and predict the third. Hold out every call by the omitted writers, including all versions of a conversation. Use only the fitting rows for centering, scaling and class frequencies. Each of the 15 writers contributes to one set of held-out predictions.

Use the two published block-27 states, `examples` and `evidence`. Standardize each coordinate, then divide by 64, the square root of the width. Let A and B be the two matrices of inner products against the fitting rows. Compare three kinds of logistic classifier:

* `linear`: A + B. Each prompt contributes separately.
* `cross`: replace a fraction of A + B with 2AB. A value from either prompt can change the weight of a value from the other.
* `within`: replace the same fraction with A² + B². This controls for adding nonlinear features without mixing prompts.

Products and squares here act on matching entries. Try fractions 1/8, 1/2 and 7/8 in order. All seven settings use the same weighted log loss, a class-frequency exponent of −0.45 and the original two-column penalty of 0.6. Disable dropout for all fits, including the linear control. Use an unpenalized intercept. Stop when the largest absolute residual in the coefficient and mean intercept equations falls below 0.00000001. A zero margin counts as serious.

## Decide whether to test a smaller representation

Average the 15 writers’ accuracies with equal weight. Add 0.2 times the fraction of 412 complete pairs and 0.2 times the fraction of 95 complete four-call swaps. A swap also contributes two pairs. This is a selection score, not a percentage. Use the same calculation within a fold with its own writers and scenarios.

Choose the highest pooled score in each family. Keep the first exact tie. Require the best cross-prompt setting to beat the best within-prompt setting. Against the linear control, require at least 0.005 more points, wins in at least two folds, at most two more serious errors and at least two additional complete pairs and swaps combined.

Stop on failure. A pass only qualifies the interaction for a rank-32 approximation, so the reader need not ship training states. Compare the approximation and the full fit on the [matched development screen](matched.md#score-each-change-against-the-same-control), including the omitted-writer fit. Require at most 0.002 lost to compression and a gain of 0.005 over the published three-seed mean. Also require at least 43 complete groups, 149 correct screen calls and 72 correct serious calls on average. Freeze a qualifying model before any independent test.

## Reproduce the comparison

Prepare the two [Python environments](README.md#replay-the-call-and-intent-comparisons). Skip the first loop if you already extracted the two sets of states for the matched-call studies.

```sh
for form in examples evidence; do
  "$M" -m training.represent --size 9B --form "$form" --layers 27
done
"$P" -m training.interactions
```

The [script](interactions.py) verifies that both training matrices match the published fit. It writes one margin per recipe and training row to `.cache/matched/interactions.npy` and the fold and pooled results to `.cache/matched/interactions.json`.
