# Can the model learn from the minority without changing the answer?

Run only when the [frequency and rank experiments](rare.md) still leave Socialite behind a specialist on cross-fitted validation macro F1 or validation mean average precision. Do not use any test score or a reader's predictions as a target. Compare just one additional fit at epochs two, five and ten. Keep every earlier trial in the selection record and use the original tie order.

In [GoEmotions §3.3](https://aclanthology.org/2020.acl-main.372/), three people initially judged each comment. Two more judged the cases with no agreement. The released label requires two votes, not a majority. Two of five therefore counts as much as three of three. The `blend` objective splits the difference between the yes/no decision and the vote fraction. It asks each score to estimate a quantity that is neither of those things.

The [BamNLP perspective model](https://arxiv.org/abs/2611.38303v2) shares features across tasks but computes the losses only where it has the relevant annotations. We test that principle with the same training inputs as `expanded`. Use its 128-unit shared hidden layer, training schedule, dropout and 46,855 comments. Fit two sets of 28 sigmoid outputs:

* Predict the 28 published decisions for the 43,252 retained comments with consensus. Disputed comments never penalize the model for a missing consensus label. Their training distribution differs from the selected official splits.
* Predict each fraction of raters on all 46,855 comments. Give each comment equal weight within that task. Never use the number of raters as a feature.

Initialize each bias from the mean over its own targets. Take the mean of the two binary cross-entropies. Within a batch, weight the first loss by the full ratio of all comments to comments with consensus. This gives every row the same contribution across different mixtures in a batch. Changing the hidden state can affect both decisions, but the vote loss never changes the consensus output weights directly. At export discard all 28 auxiliary outputs and calibrate only the yes/no scores. Compare to `hidden-hard`, `hidden-blend` and `hidden-expanded`. The design tests a training recipe, not whether a reader can infer a person's private state.

Keep seed 42 for the comparison. With 66 candidates in all, selection is exploratory. Repeat the winning recipe with seeds 43 and 44 as before. A gain on validation does not establish a win on the held-out comments or the separate tests.
