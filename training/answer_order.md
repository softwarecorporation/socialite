# Does the same question get the same answer?

Changing the letters assigned to feelings changed the direct reader's answer on **212 of 512 comments**. In 198 cases neither answer involved a tie. Moving the same letter and feeling together also changed 113 answers. We found 264 comments where the model gave the same answer all four times. It got 147 of those wrong.

| [Validation results](../benchmarks/affect/choice-fusion/answer-order/comparison.json) | Correct /512 | Tied first scores | Changed from original | Fixed | Spoiled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 171 | 9 | 0 | 0 | 0 |
| Position | 220 | 5 | 113 | 58 | 9 |
| Letter | 134 | 17 | 212 | 11 | 48 |
| Both | 157 | 9 | 99 | 5 | 19 |

Some changes just exchanged one wrong answer for another. We didn't choose a new order from these results. This question probes Qwen3.5 directly. The trained `emotions` classifier never reads a list of letter choices.

## What changed in each question

Freeze the 9B direct question and its existing eight possible feelings. Change only the line that lists the options. [Zheng et al.](https://proceedings.iclr.cc/paper_files/paper/2024/file/54dd9e0cff6d9214e20d97eb2a3bae49-Paper-Conference.pdf) report that moving answers between option letters can change predictions. Here the list normally places neutral first and names it A. Moving it to the end *and* renaming it H changes two things at once.

Run a small crossed diagnostic on the same validation comments, without any training. Use the first 512 different normalized comments in ascending order of SHA-256 of the ASCII prefix `socialite-order:` followed by the binary normalized-text digest. Keep the first eligible row for a duplicate. The source is the same 2,312 validation rows with exactly one of the eight feelings and no other label. Do not balance or resample by answer. Do not read either test's predictions or answers. No new data leaves the machine.

| Condition | First option | Last option | What changes relative to original |
| --- | --- | --- | --- |
| Original | A = neutral | H = disgust | Nothing |
| Position | H = disgust | A = neutral | Reverse the listed entries as units |
| Letter | H = neutral | A = disgust | Reverse the letter assigned to each feeling, keep the feelings in place |
| Both | A = disgust | H = neutral | Reverse the feelings under the original A through H |

Include the original parenthesis on neutral every time. Give the decoder one message at a time. Use the original tokenization, space-prefixed answer letters and unadjusted logits. Check that the original logits reproduce for the first, middle and last selected comments. Restore canonical feeling order **before** breaking ties. Count ties and repeat the change count on rows with no ties in either reading. Report all pairwise disagreements after mapping letters back to feelings, how many wrong answers became right and the reverse, correctness in each cell, and how many messages got one, two, three or four distinct choices. No fitting, model selection, permutation search, voting or correction on these comments.

This checks sensitivity to one reversal. A descending list of letters may itself confuse a reader. The controls separate two prompt edits, not every possible explanation for a change. A different answer isn't necessarily a wrong answer. A stable answer can be wrong in all four conditions. These are single-choice development checks, not fresh tests or evidence about every model in the comparison.

## Reproduce the reversals

After the [original validation fit](README.md#check-the-emotion-comparisons), use the same MLX environment:

```sh
set -e
for step in original position letter both compare; do python -m training.answer_order "$step"; done
cmp .cache/goemotions/choice-fusion/answer-order/comparison.json benchmarks/affect/choice-fusion/answer-order/comparison.json
```
