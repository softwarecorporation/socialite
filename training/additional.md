# Do more changes of context help more than repeating the same writing?

The new writing improved on the earlier run, but repeating the original material produced two more complete readings at the same training budget. Both readers solved 17 of 20 pairs and caught 14 of 16 implied claims. We stopped at seed 42. These are [development results](../benchmarks/affect/additional/primary.json), not an estimate of the difference on new conversations.

| Training | Complete /96 | Several signals /24 | Empty /16 | Stated needs | Unmatched claims | Abstentions | Earlier controls /34 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier, four passes | 79 | 21 | 16 | 18 | 9 | 5 | 27 |
| [Eight passes](../benchmarks/affect/additional/passes/42/) | 85 | 23 | 15 | 19 | 8 | 3 | 28 |
| [Twice the writing, four passes](../benchmarks/affect/additional/writing/42/) | 83 | 22 | 16 | 17 | 8 | 2 | 32 |

With extra writing the reader fixed four passages that repetition missed and lost six that repetition got right. It caught 44 of 47 feelings, 32 of 38 wishes and 20 of 27 requirements. Repetition caught 46, 35 and 22. The extra writing did help on the earlier controls, which we use to check for regressions rather than pick a winner.

Both longer runs read 2,560 passages in 320 updates. Repetition used 76,944 target tokens, 1,400 passages with context and 1,024 paired terms in the loss. With extra writing those counts were 77,424, 1,724 and 1,536. The first four repetition checkpoints matched the original run byte for byte. We interrupted the new reader's control run for disk space, then reproduced its development answers and finished the controls without changing its weights.

## What we decided before fitting

Run this study only if the fixed average of three retention updates fails its development or independent repetition check. Do not use either public exchange test, a review decision or an outside answer to select a model. We want to improve the proposed reader on implied meanings, not merely keep it from abstaining. In the prior three development runs, it omitted four implied items with an empty answer and three with an invalid answer. The lost items varied between seeds. A reader that never proposes a wish cannot rescue it with a better stated/implied classifier.

## Change the training distribution, hold the reader fixed

Commission eight new sets of 40 fictional passages without showing the writers earlier training, development or test examples or model answers. For each new set, require 16 pairs with identical final turns: four change the owner, four change a preference into a requirement or back, four remove a current claim, and four change only one part of a longer answer. Eight single notes vary the number and directness of claims. Independently review the labels, resolve underspecified references and remove ambiguous cues before training. Keep all eight sets. Verify every owner and quote against the parser, the token limits and non-overlap with prior inputs. Check the first differing answer token on each pair. For a multi-signal answer keep the common prefix identical so a gratuitous change of phrase does not supply a training contrast. Never replace an example after fitting begins.

Use the same frozen 4-bit 9B decoder and [retention training](retention.md). Fit only the rank-eight query and value updates in its last block. Keep the exact prompt, sampling, order generator, learning rate, AdamW, clipping, first-difference loss, token weighting and anchors. At inference keep the training-only passage check, exact quote projection and [reply-only directness check](directness.md) fixed, including both thresholds and the additional guard. No new feature, dictionary, constrained completion, extra decoding, voting, or second model.

Compare three rows per seed:

1. **Earlier run**: the original 320 training items, 64 pairs, four epochs. Use the recorded results for each seed, after verifying that the control reproduces its first four checkpoints.
2. **More passes**: eight epochs over the 320 original items in their original order before shuffling. This is the compute control, never an alternative candidate.
3. **More writing**: concatenate 320 original and 320 new items in file order. Four epochs over these 640 items, with 192 pairs. Only this model can qualify. Use the same seed to initialize and shuffle. No epoch selection.

The last two arms each see 2,560 passages in 320 batches of eight. This matches the number of updates and passages, not the number of answer tokens, contexts, or paired penalties. Report all three counts. Different content, writers and a higher paired fraction change together. A gain cannot be attributed just to one of them.

## Decide before any fresh comparison

Use the same 96 development passages and 34 original controls as before. Report complete passages, both sides of pairs, several simultaneous claims, empty passages, matched claims by kind and directness, stated needs, unmatched claims and abstentions. List gains and losses relative to both controls. First compare seed 42. Train both arms again with seeds 43 and 44 only if the primary candidate passes. Run both repeat seeds even if the first repeat fails. Do not choose between seeds.

Every candidate must pass the [original development and control checks](attribution.md#how-a-candidate-qualifies), including at least 14 of 16 implied claims. For seed 42 keep the additional requirements of the arithmetic-mean comparison: at least 80 complete passages, 17 pairs, 17 stated needs and at most 10 unmatched claims. It must also match or improve on the equal-update control in complete passages, complete pairs and implied items and beat it on at least one of the three. For the three runs together require strictly more complete passages and pairs in total than **each** control and no loss in total implied claims against either. Report any variation across seeds. These are development checks, not evidence for adoption.

If the candidate qualifies, lock the first seed, weights, prompts, rubrics and inference before collecting 160 entirely new exchanges. Follow [the same blind test](exam.md) and [independent interpretation check](interpretations.md) against the original reader. A new unsupported reading, including a more certain version of a previous error, still vetoes promotion. Report the previous test and any exploratory comparisons separately. Changes to this protocol must be disclosed.

## Repeat the comparison

Run the [directness study](directness.md#reproduce-the-comparison) first. In the same MLX environment:

```sh
set -e
for arm in passes writing; do
    python -m training.additional train --arm "$arm"
    python -m training.additional evaluate --arm "$arm"
done
python -m training.additional select
cmp .cache/affect/additional/primary.json benchmarks/affect/additional/primary.json
```

To check the saved answers and training budgets without loading the model, run `python -m unittest discover -s tests -k test_additional_writing -v` in the CPU environment.
