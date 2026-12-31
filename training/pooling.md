# Can a shared projection preserve clues at several depths?

This last development comparison runs only if at least one specialist exceeds the best of the [first 66 candidates](auxiliary.md) on **both** five-fold macro F1 and mean average precision. Check those conditions for the same specialist. Keep the test labels and all comparisons on new writing sealed. The first 66 fits, cutoffs and results stay unchanged.

[Deep Sets](https://proceedings.neurips.cc/paper_files/paper/2017/file/f22e4747da1aa27e363d86d40ff442fe-Paper.pdf) applies one learned function to each member before pooling. [Ulanovski et al.](https://arxiv.org/html/2603.22665v4) compared this approach with a classifier on the last layer of frozen Qwen3-8B. Their task had six choices, they pooled across tokens and they used all layers. We have three last-token vectors and 28 decisions. Their results motivated a test, not an estimate for this model.

Use the same 43,252 comments and vote fractions as `hidden-votes`. Keep the frozen states, per-feature training statistics, optimizer, dropout, schedule and validation rule. Apply the same affine projection from 4,096 inputs to 128 outputs to each of the three standardized vectors. Use identical initial weights, batches and dropout masks in two fits. In both, apply input dropout before projection and hidden dropout after pooling. The final affine layer produces 28 logits.

* `rectify`: set negative values to zero within each projection, then average the three vectors. A positive clue in one layer can survive a negative value in another.
* `average`: take the same average first, then set negative values to zero. This control has the same 528,028 trainable parameters. The two architectures differ only in which operation happens first.

For both, check epochs two, five and ten with seed 42. Prefer the first 66, then `average`, then `rectify` on a tie. Compare all 72 candidates by the original criterion. Rerun the selected fit with seeds 43 and 44 as checks only. Attribute an advantage to rectifying before the average only if it beats the matched control and the previous best on the selection score. Check exported scores against a separate per-layer calculation and verify that permuting the standardized layers leaves the result unchanged.
