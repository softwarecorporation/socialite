# What happens if we subtract each answer's usual score?

The [CEI comparison](../benchmarks/affect/cei/) exposed a preference for anger. A different frequency in the answer key doesn't establish a fault. Some answers might deserve their high scores. Test the same correction on two unrelated sets of questions as well, including a setting where most answers are neutral.

## Estimate the adjustment before the reader sees a new message

[Zhou et al., section 4](https://arxiv.org/html/2309.17249v3#S4) subtract the batch mean of each class score. Their Appendix D uses all test inputs to estimate those means. Here the reader must handle a new message by itself. Compute the mean of the first-token logits over **training inputs only**. Subtract it once from the same columns of each new question. Do not adjust its strength. As controls, use no adjustment, subtract the mean after cycling the columns by one, and divide the original logits by their within-row temperature of two. Dividing can change the probabilities, but must preserve every top answer. Use first-in-list tie breaking for all four rules.

Keep the original prompt, tokenizer, stored inputs and decoder scores for each task. Include all validation questions and all answer choices. Do not identify the expected sign of a reaction. The 1,024 [writer training comments](focus.md) were sampled using labels, so the correction on that panel isn't fully label-free. No validation or test labels set any of the adjustments. Do not adjust an outside reader without its logits.

| Question | Training scores | Validation questions | Unit for paired draws |
| --- | ---: | ---: | --- |
| [CEI speaker](cei.md), full question | 211 | 48 | One speaker |
| [CHIARO role](scene.md), ten choices | 1,600 | 200 | A scene with both roles |
| [Writer](focus.md), eight choices | 1,024 | 2,312 | All copies of a normalized comment |

Compute accuracy and macro F1, counts by answer, changes in both directions, the number of complete CHIARO pairs and false feelings on neutral comments. Report paired 95% intervals on accuracy against the unadjusted reader and the cycled control. Draw whole units with replacement 10,000 times per task with seed 1776. Adjust over six comparisons. Do not combine counts across tasks or call a gap conclusive unless the adjusted interval excludes zero.

The candidate must improve macro F1 over both the cycled and unchanged scores on every task, do at least as well on accuracy as the unchanged reader on all three, retain at least as many complete pairs and make no more false claims on neutral comments. Otherwise stop at validation. If it passes, freeze the adjustment before checking the corresponding earlier tests. These are replays. The instruction, profile and data set choice follow earlier results. None of them establish an advantage on new writing, and no adjustment can authorize an action.
