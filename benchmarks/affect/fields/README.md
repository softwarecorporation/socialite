# “No” doesn't tell us how the speaker feels

“Is this still the scene?” “No. I want an apology, not notes on my delivery.” Both readers picked up the request. The [weighted reader](fields-42/dev.json) also quoted “No” as evidence that the speaker felt disappointed. The [control](retain-42/dev.json) stopped at the request.

We doubled the weight of the kind of claim, the person and whether the claim was stated or implied during training. We kept the total weight of each answer the same. This helped on some of the [96 development passages](../../../data/affect/dev.tsv). For example, the weighted reader correctly left out yesterday's nervousness about a balloon launch. But it also missed a direct offer to trade postcards for railway tickets. These examples come from the first pair of runs.

## Fewer mistakes about the person didn't give us more complete readings

| Training | Seed | Complete /96 | Both versions /20 | Wrong person | Abstentions | Earlier controls /34 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal weights | 42 | 85 | 17 | 1 | 3 | 28 |
| Extra weight | 42 | 78 | 16 | 1 | 5 | 28 |
| Equal weights | 43 | 80 | 15 | 4 | 3 | 31 |
| Extra weight | 43 | 79 | 14 | 4 | 4 | 27 |
| Equal weights | 44 | 81 | 14 | 6 | 1 | 28 |
| Extra weight | 44 | 80 | 16 | 3 | 3 | 29 |

Across three runs the weighted reader made eight errors about the person instead of eleven. All three fewer errors came from one run. It abstained twelve times instead of seven. The two methods each got both versions right 46 times and matched 40 implied claims. Repeated readings of the same text don't give us more independent evidence.

The weighted reader lost 3.13 percentage points on complete passages. The 95% paired interval runs from −7.99 to +1.74 points. For complete pairs the difference was zero, with an interval from −15.00 to +16.67 points. We resampled whole situations 10,000 times, keeping all seeds together. These results don't establish a gain or a loss on new writing.

The weighted reader failed the [selection rules](../../../training/fields.md). We didn't test it on fresh exchanges or replace `signals`.

## Training both versions together cost the reader some needs

We put both versions of a reply in the same training batch. First we counted each error separately. Then we gave the harder version more weight. Both methods saw the same 320 training passages in the same order for each seed.

| Training | Complete readings /288 | Both versions /60 | Stated needs matched | Wrong person | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original shuffle | 246 | 46 | 56 | 11 | 7 |
| Together, separate errors | 234 | 50 | 51 | 13 | 9 |
| Together, more weight on the harder version | 241 | 44 | 54 | 9 | 11 |

Each row counts three readings of the same 96 development passages, including 20 pairs. Putting the versions together improved the pair count by four but lost five stated needs. Giving the harder version more weight cut two wrong-person errors compared with the original shuffle. It also lost two pairs and two stated needs.

For the harder-version reader against the original shuffle, the 95% paired interval runs from −13.33 to +6.67 percentage points on complete pairs and from −5.21 to +1.74 on passages. Neither result justifies replacing the reader. The [run record](hard.json) lists every passage gained and lost against each control. [Repeat the paired training](../../../training/README.md#train-the-two-versions-of-a-reply-together) or inspect the [selection rules](../../../training/hard_side.md).

## Even a perfect filter could fix few passages

We tried [removing a claim](../../../training/withdraw.md) from the equal-weight reader only if two other checks both failed to support it. One looked for the same person and kind of claim in the original answer. The other checked whether anyone in that role expressed that kind of claim.

| Seed | Complete before /96 | After both checks | Best possible by deletion | Unmatched claims before | After both checks | Earlier controls before /34 | After both checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 85 | 84 | 87 | 8 | 8 | 28 | 27 |
| 43 | 80 | 79 | 81 | 7 | 5 | 31 | 30 |
| 44 | 81 | 81 | 86 | 13 | 10 | 28 | 28 |

The filter lost supported needs on the development passages and wishes on the earlier controls. In the first run even a filter with the answer key could have repaired only two passages. Deleting an extra claim can't supply a missing one. We kept the reader unchanged. [Replay the checks](../../../training/README.md#check-whether-a-second-reading-can-rule-out-a-claim) or inspect the [removed claims and scores](../withdraw/comparison.json).

[Inspect the counts and checks](comparison.json) · [Reproduce the six fits](../../../training/README.md#give-the-kind-of-claim-its-owner-and-its-basis-more-weight)
