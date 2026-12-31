# What changes when both writers can feel good?

The reader got both reactions right in **20 of 80 pairs**, up from 13. We used the same 240 training comments in both fits. We changed only who appeared alongside each writer. The improvement on unrelated comments [didn't hold up on shared events](../events/).

## The two fits saw the same comments

We started with the [800 CHIARO training scenes](../chiaro/). Each scene has one positive and one negative reaction. We added 120 pairs of unrelated [GoEmotions comments](../../../references.MD) with one human label each. The control always paired a positive reaction with a negative one. In the mixed fit, half the pairs had two positive or two negative reactions. We repeated the 120 pairs four times in each fit. That changes their weight, not how many independent examples we have.

We set aside 160 other comments from the training split for this comparison. They form 40 pairs of each kind. They aren't the official GoEmotions test set. We left out the original 28-label classifier because it trained on these comments. No reader saw the labels or whether a pair had matching signs.

| Reader | Writers right / 160 | Both right, same sign / 40 | Both right, opposite signs / 40 | Complete / 80 | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed partners | 87 | 8 | 12 | 20 | 53.58 |
| Opposite partners only | 70 | 3 | 10 | 13 | 43.25 |
| CHIARO only, both people | 43 | 1 | 1 | 2 | 25.73 |
| CHIARO only, one person | 35 | 2 | 2 | 4 | 19.52 |
| Direct Qwen3.5-9B | 40 | 3 | 2 | 5 | 22.77 |

The mixed fit corrected nine complete pairs and lost two against the opposite-only fit. The gain was 8.75 percentage points, with a paired 95% interval of +1.25 to +16.25. We resampled whole pairs within each sign group 50,000 times. Macro F1 gives each of the ten reactions equal weight, on a scale of 0 to 100.

On same-sign pairs, the opposite-only fit chose opposite signs 35 times. The mixed fit did so 13 times. On the original 100 CHIARO validation scenes, the mixed fit got both people right 42 times, versus 40 for the original paired fit. The mixed fit's macro F1 fell from 62.09 to 61.41.

These writers never spoke to each other. Their separate comments tell us little about what someone feels when a decision affects two people. We froze [both fits](fit.json) before testing that question on [new fiction](../events/). See the [protocol](../../../training/mixed_roles.md), [scores and intervals](comparison.json) and [reproduction commands](../../../training/README.md#change-the-training-partners-then-test-on-new-stories).
