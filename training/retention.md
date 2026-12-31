# Why does the reader stop too soon?

Use only after rejecting the six checkpoints in the [initial attribution study](attribution.md). This is a follow-up on the same development writing, not a blind test. Do not use test examples, edit the references or relax any qualification check.

The original loss averages token errors within each answer, then averages the eight answers. A two-token empty answer gets as much weight as a long list of signals. In a batch containing both, each token of the empty answer has more influence. We test whether that makes the model too willing to return an empty list.

Keep the `paired` fit as the control. Use the same 320 training passages, initial weights, 64 pairs, rank-eight query and value updates, learning rate, batch order, clipping and stop tokens. Keep the counterfactual penalty averaged over eight passages. Change only the part below:

1. `tokens`: sum the prediction losses over all answer tokens in a batch. Divide once by the number of answer tokens, including stops.
2. `retain`: also penalize the loss of a previously correct answer token in a passage containing at least one implied item. Give the frozen reader the training answer so far. If it ranks the next reference token first, record its negative log probability. Add the increase beyond 0.1 to the current token loss whenever that increase is positive. Skip all other tokens. As in `tokens`, divide the sum once by the total number of answer tokens in the batch.

This penalty can preserve punctuation without preserving meaning. Check each previously matched implied item in the freely generated answers and count new empty readings, false claims and mistakes on context pairs. Inspect the paraphrases. Rank only checkpoints from epochs two and four using the original checks. Break a tie in favor of `tokens`, then the earlier epoch. Keep seed 42 for the comparison. Repeat any selected recipe with seeds 43 and 44 before requesting a fresh test.

## More correct passages still cost us indirect readings

After four epochs, `retain` solved 15 pairs instead of nine. It fixed 23 passages and spoiled eight. It also lost three implied items and gained one. **None of the four updates qualified.**

| Update, epoch | Complete /96 | Pairs /20 | Several signals /24 | No claims /16 | Implied items /16 | Unmatched items | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 58 | 9 | 17 | 8 | 14 | 26 | 12 |
| Tokens, 2 | 55 | 8 | 15 | 8 | 10 | 21 | 20 |
| Tokens, 4 | 71 | 10 | 20 | 12 | 11 | 16 | 9 |
| Retain, 2 | 73 | 12 | 20 | 14 | 8 | 12 | 10 |
| Retain, 4 | 73 | 15 | 20 | 15 | 12 | 14 | 6 |

In `fair06` and `fair20`, the same reply, “Absolutely,” means worry about posting a brooch or a wish to auction it. Both readers got the meanings right. The update marked both as stated, although only the question names the feeling or wish. In `stage15` it dropped a preference for filming at the old ferry terminal. In `stage20` it recognized that a microphone windscreen was essential.

Compare the [original answers](../benchmarks/affect/attribution/dev/original.json) with the [fourth epoch](../benchmarks/affect/attribution/dev/retain-42-4.json) and the [selection record](../benchmarks/affect/attribution/retention.json). To reproduce the study after the [initial run](attribution.md#reproduce-the-development-runs):

```sh
python -m training.tune_signals tokens retain
for recipe in tokens retain; do python -m training.attribution "$recipe"; done
python -m training.attribution retention
```
