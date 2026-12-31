# Which words belong to the answer?

“Absolutely” can confirm a worry or a wish. The question tells us which. But the reply itself never names either one. We trained the reader to make those two decisions with different evidence.

## The generator still sees the question

We kept the fourth [retention checkpoint](retention.md), the [original quote checks](projection.md) and the full conversation for deciding which signals to return. We left the earlier turn out of just one question: does this quote directly state the proposed signal? The classifier sees the final turn, the proposed kind, the owner and the quote. It never sees the generated paraphrase or the proposed stated or implied label.

We first repeated the [full-context fit](components.md) and required the same coefficients, threshold and scores for all 344 training claims. We then replaced the earlier turn with an empty string in both training and inference. We kept the same eight held-out writers, layer, class weights, optimizer and rule for choosing the cutoff. We still require stronger evidence to turn an inference into a statement than to keep a statement.

For the 233 statements held out in turn, the classifier recognized 230 instead of 223. It mislabeled four of the 111 indirect claims as statements, down from five. These are [training predictions for held-out writers](../benchmarks/affect/directness/fit.json) at the calibration cutoff, before applying the additional safeguard. They are not test scores.

## A single development run improved by one passage

We compared two generators on the [same 96 development passages](../data/affect/dev.tsv). Only the retention update was a candidate. Keeping the original generator as a control let us measure the change without fine-tuning. The [saved comparisons](../benchmarks/affect/directness/selection.json) hold the generator’s answers fixed. Only the stated or implied label can change.

| Generator | Evidence for directness | Complete /96 | Pairs /20 | Implied items /16 | Stated needs matched | Unmatched items |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Both turns | 72 | 12 | 14 | 17 | 19 |
| Original | Reply only | 76 | 13 | 14 | 19 | 15 |
| Retention, seed 42 | Both turns | 78 | 17 | 13 | 17 | 10 |
| Retention, seed 42 | Reply only | 79 | 18 | 14 | 18 | 9 |

With the retention update, the new classifier fixed the worry about a brooch in `fair06` and the requirement for written consent in `stage13`. It introduced a mistake in `sky08`: “I’d rather hear an ordinary story from home” states a preference. The paired 95% interval for the change in complete passages runs from −2.1 to +4.2 percentage points. We used these passages to develop the reader, so this interval only describes the variation in the sample.

## A repeat has to keep the implied signals

For seed 42 we required the [composition checks](composition.md), at least 78 complete passages, 17 pairs, 14 implied items and 17 explicit requirements. We allowed at most ten unmatched items. Before requesting any new writing, both additional training runs had to satisfy the [original development and control checks](attribution.md#how-a-candidate-qualifies). We could not choose a different seed if the preferred one lost.

| Training seed | Complete /96 | Pairs /20 | Several signals /24 | No claims /16 | Implied items /16 | Unmatched | Abstentions | Original controls /34 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [42](../benchmarks/affect/directness/42) | 79 | 18 | 21 | 16 | 14 | 9 | 5 | 27 |
| [43](../benchmarks/affect/directness/43) | 81 | 15 | 23 | 16 | 12 | 9 | 3 | 30 |
| [44](../benchmarks/affect/directness/44) | 82 | 14 | 23 | 13 | 15 | 12 | 1 | 27 |

**Seed 43 failed the check for implied items.** It abstained on two requirements and returned no signals for two wishes. In `stage15`, for instance, it missed the wish to film at the old ferry terminal. Changing the label on an existing quote cannot recover an omitted claim. Seed 44 recognized that wish but missed three of the empty passages. We stopped this experiment without running a new test or changing the default reader.

## Reproduce the comparison

Use the same MLX environment as the [composition study](composition.md). Prepare its training and evaluation files first. The two additional fits each use the same 320 examples with a different initialization and batch order. The fitted evidence classifiers stay fixed for all three runs.

```sh
python -m training.directness select
for seed in 43 44; do python -m training.tune_signals retain --seed "$seed" || break; done
python -m training.directness repeat --seed 43 44 42
cmp .cache/affect/directness/fit.json benchmarks/affect/directness/fit.json
cmp .cache/affect/directness/selection.json benchmarks/affect/directness/selection.json
```
