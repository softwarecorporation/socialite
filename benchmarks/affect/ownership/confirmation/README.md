# The yes-or-no answer didn’t help identify the speaker

The combined check accepted 65 of 222 supported claims. It needed at least 111. It rejected the unsupported alternative and accepted the right claim in 57 pairs, down from 74 for the [original check](../../../../training/ownership.md). **We kept the original reader.**

Each pair has two contexts for the same proposed claim. We held out one writing session at a time and set the decision threshold without that session. The last column counts a separate set of claims whose meaning held in both contexts.

| Input to the check | Supported accepted /222 | Unsupported accepted /222 | Both decisions right /222 | Unchanged accepted /70 |
| --- | ---: | ---: | ---: | ---: |
| Original question | 79 | 11 | 74 | 27 |
| Revised question, hidden state | 69 | 10 | 60 | 28 |
| Revised question, answer | 33 | 9 | 27 | 4 |
| Revised question, both | 65 | 11 | 57 | 25 |

Compared with the original question, combining the two readings changed acceptance of supported claims by −6.31 percentage points (paired 95% interval −13.91 to +0.39). The difference for unsupported claims was zero (−3.39 to +3.47). Neither interval excludes zero. The combined check accepted unsupported claims from six of 16 writing sessions, as many as three in one session. [All held-out counts and paired comparisons](fit.json)

For 32 pairs in which the person changed, the combined check ranked the right context higher 30 times. Only eight pairs passed both decisions. The reader has to judge one context at a time, so a better ranking alone doesn't solve the problem.

On [96 development exchanges](selection.json), the combined check kept four of six valid changes from implied to stated. It blocked all three unsupported changes. It matched 74 complete exchanges, including 13 of 20 context pairs. On the earlier 34 controls it kept one of the two valid changes and matched 28 exchanges. Those eleven proposals don't establish how often it would overstate a claim on new writing.

## Reproduce the decisions

Run the [context-difference comparison](../../../../training/context_delta.md#reproduce-the-comparison) first. Then use the same MLX environment and decoder. The [procedure](../../../../training/confirmation.md) specifies the controls, thresholds and rejection criteria.

```sh
python -m training.confirmation train
python -m training.confirmation compare
cmp .cache/affect/ownership/confirmation/fit.json benchmarks/affect/ownership/confirmation/fit.json
cmp .cache/affect/ownership/confirmation/selection.json benchmarks/affect/ownership/confirmation/selection.json
```
