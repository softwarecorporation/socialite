# What did the earlier turn add?

The [claim check](ownership.md) could often tell which of two contexts supported the same claim. It rarely recognized both correctly when it judged one at a time. We want to reduce the part of the support score that depends on the wording of the reply and claim alone. The comparison uses **one actual earlier turn** at inference. The reader never sees an alternate earlier turn or an answer key.

## One fixed change

For each training claim, ask the same support question twice. In the second copy, replace only the earlier turn with an empty string. Preserve the reply, owner, kind and quote, even when only the earlier turn mentioned the owner. Both times use the normalized last token at block 26 of the same frozen 9B decoder. Subtract the second vector from the first in float32. Retrain the pointwise classifier on that difference. The earlier classifier on the whole question is the matched control. A separate calibration for each uses exactly the original method, with no search over prompts, layers, scales, cutoffs or other model families.

Subtracting a constant from both sides of a pair cannot improve their ordering under a fixed linear head. The question is whether training on differences puts **different claims** on a more useful scale. That could fail, particularly when an ordinary first-person statement stays true in either context. Keep the 70 unchanged claims separate, never treated as negatives or used to fit the probe. Run both sides as separate decisions on all 222 contrast pairs, holding out the same 16 writers with nested calibration. Verify the entire earlier control, including its saved coefficients, before judging a change.

## How to reject a change

Require the original [ownership checks](ownership.md#compare-support-with-two-ways-of-ignoring-evidence) and [development checks](ownership.md#judge-the-actual-upgrades) without relaxing a threshold. In addition, the difference fit must accept more supported claims, separate more pairs, accept no more unsupported claims, and lose no unchanged claims in total against the matched control. Report the difference in accepted positives and false acceptances with paired 95% intervals, resampling the 16 whole writers 10,000 times with seed 1776. These intervals describe held-out predictions of overlapping training fits. They do not bound errors in ordinary use.

Use the same nine development and two earlier control upgrade proposals with context. Only the decision whether to strengthen an implied claim to a statement can change. Reject the method if any accepted upgrade doesn't match the named person, kind, stated basis and cue. Regardless of the outcome, show the results on the proposals. If every check passes, verify single-message execution and seal a new reader before obtaining any new [test exchanges](exam.md). An additional unsupported or stronger unsupported claim in the [blind review](interpretations.md) still rules it out. Never use a failed comparison as a reason to switch to its control.

## Subtraction lost 17 unchanged claims

The difference fit separated 13 of 32 pairs where the person changed, up from seven. But it accepted only 10 of the 70 claims that belonged to the same person in both contexts. It also fell short of the required 111 supported claims. We rejected the change.

| [Held-out writing](../benchmarks/affect/ownership/difference/fit.json) | Higher score for the correct context /222 | Supported claims accepted /222 | Unsupported claims accepted /222 | Both decisions right /222 | Unchanged claims accepted /70 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full question | 192 | 79 | 11 | 74 | 27 |
| Difference | 191 | 86 | 11 | 76 | 10 |

Acceptance rose 3.15 percentage points for supported claims (paired interval −3.37 to +10.26). The change for unsupported ones was zero (−4.07 to +4.00). Both ranges include zero.

The [development check](../benchmarks/affect/ownership/difference/selection.json) passed on its own. Of the nine proposals with an earlier turn, the difference fit kept four supported upgrades and none of the three unsupported ones. It got 74 of 96 complete passages and 12 of 20 pairs right. It kept both valid upgrades on the earlier controls and got 29 of 34 passages right. These eleven proposals do not outweigh the larger check on held-out writers.

## Reproduce the comparison

After [reproducing the full-question control](ownership.md#reproduce-the-held-out-scores), run:

```sh
python -m training.ownership train --difference
python -m training.ownership compare --difference
cmp .cache/affect/ownership/difference/fit.json benchmarks/affect/ownership/difference/fit.json
cmp .cache/affect/ownership/difference/selection.json benchmarks/affect/ownership/difference/selection.json
```
