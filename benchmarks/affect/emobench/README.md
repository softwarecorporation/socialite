# The reader had more trouble with the feeling than the cause

The local four-bit Qwen3.5-9B got **22.02%** of the first attempts right. GPT-4, the strongest of the 12 archived readers, got **59.97%**. Restricting the local answer to a letter raised its score to 34.46%. Considering all combinations in four orders brought it to 40.41%, at a much higher cost. The simpler rules that also saw four orders came close.

[EmoBench](https://aclanthology.org/2024.acl-long.326/) asks how one character feels and why. First the reader chooses a feeling. Then it explains **its own choice** by picking one event. Both have to match the key. In the restricted two-question test, the local model picked the right event 501 times but the right feeling only 298 times out of 772 attempts.

## First answers in the same order

We matched 193 questions by the text of their choices and checked both answer keys. Each question appeared in four orders. First try averages the four scores. All four counts questions answered correctly every time. The intervals show the gap in percentage points from the local first try to each archived first try. A negative gap favors the archived reader.

| Reader | First try | All four of 193 | Adjusted 95% interval for the gap | Vote of five |
| --- | ---: | ---: | ---: | ---: |
| GPT-4 | 59.97% | 94 | −47.76 to −28.19 | 60.10% |
| Qwen 14B Chat | 35.10% | 44 | −22.39 to −4.08 | 34.84% |
| Baichuan2 53B | 34.97% | 35 | −22.21 to −3.89 | 34.72% |
| ChatGLM3 66B | 34.46% | 35 | −21.73 to −3.33 | 35.36% |
| GPT-3.5 Turbo | 30.44% | 29 | −17.28 to 0.00 | 32.90% |
| Baichuan2 13B Chat | 26.94% | 23 | −13.68 to +3.63 | 26.55% |
| Baichuan2 7B Chat | 22.28% | 19 | −9.87 to +9.41 | 22.41% |
| Local Qwen3.5-9B | 22.02% | 14 | Reference | Not run |
| Qwen 7B Chat | 20.60% | 14 | −7.64 to +10.38 | 22.15% |
| ChatGLM3 6B | 19.43% | 13 | −6.16 to +11.23 | 19.82% |
| Llama 2 7B Chat | 12.05% | 1 | +1.44 to +18.68 | 12.05% |
| Yi 6B Chat | 11.79% | 0 | +2.76 to +18.26 | 12.69% |
| Llama 2 13B Chat | 10.49% | 2 | +3.57 to +19.59 | 17.62% |
| Archived random control | 2.72% | 0 | Excluded | 2.59% |

The local reader got 40, 39, 45 and 46 pairs of answers right in the four orders. It changed one or both answers on 151 questions, including changes to or from an invalid choice. Removing the story but keeping the name and options reduced accuracy to 13.73%. The adjusted interval for the benefit of seeing the story was +0.52 to +16.15 points.

These are historical runs. The prompts, decoding settings and answer parsers needn't match across providers. The authors' vote counts the most frequent answer to each question separately. Across 12 readers and 772 attempts per reader, 127 winning combinations never occurred together in any of the five tries. We kept the archived answers, including cases where the generator asked about a cause after failing to parse the feeling. For a separate test with current models, see the [new paired stories](../stakes/).

## A valid letter accounted for the gain

Restricting each answer to a letter on the list got **96 more attempts right**. We checked where those gains came from after scoring. Among the 492 attempts where the original reader already gave two valid letters, the restriction fixed five mistakes and spoiled 17 correct answers.

| What the original reader returned | Attempts | Both right originally | Both right with restricted choices |
| --- | ---: | ---: | ---: |
| No valid feeling, so we skipped the cause | 75 | 0 | 27 |
| A valid feeling but no valid cause | 205 | 0 | 81 |
| Two valid choices | 492 | 170 | 158 |
| Total | 772 | 170 | 266 |

All 280 rejected replies ended before the 16-token limit. We kept answer indices and lengths, so we can't tell whether a rejected reply contained the right answer in prose. The [response audit](groups.json) counts rejected attempts as misses throughout. Recovering 108 of those attempts doesn't establish better understanding among the replies we could already score.

## Did scoring every combination help?

With six feelings, the local reader can ask about the reason for **each** feeling and choose the combination with the largest product of the two scores. We matched the option text before combining orders. Averaging the tables first scored 78 of 193. That was only three more than voting over the four winning pairs. The [predefined rule](../../../training/emobench.md) required an advantage over every control, which the result didn't establish.

| Local decision | Right | Accuracy | Adjusted 95% interval for the 78-answer rule's lead |
| --- | ---: | ---: | ---: |
| Generate an answer | 170 / 772 | 22.02% | +11.35 to +25.68 |
| Choose a letter, then another | 266 / 772 | 34.46% | +1.73 to +10.54 |
| Score every combination | 275 / 772 | 35.62% | +0.27 to +9.59 |
| Average four tables, pick the feeling first | 73 / 193 | 37.82% | 0.00 to +6.01 |
| Vote over four winning pairs | 75 / 193 | 38.86% | −3.65 to +7.03 |
| Average four tables, pick the best pair | 78 / 193 | 40.41% | Reference |
| Same rule without the story | 40 / 193 | 20.73% | +10.61 to +29.23 |

One direct attempt takes up to two questions. The four tables take 28. The 772 attempts above refer to the same 193 people in four orders. We averaged each person's results before comparing methods and kept people from the same story together in 50,000 paired draws. We adjusted for 25 comparisons of first answers, votes and the missing story, and separately for the six local comparisons. [All counts and intervals](comparison.json) include invalid answers as misses.

## Seven edited questions stayed outside the main comparison

The [archive](../../../references.MD#which-event-explains-a-persons-reaction) records the options, order, keys and answers, without hashes of the prompts. Its shuffled lists differ from those in the question files. We used the recorded order for every reader. Seven questions have an edited option, including two where the wording of the correct cause differs. Restoring all seven using the archived choices gave 175 of 800 for the local model and 479 of 800 for GPT-4's first answers. The archived five-try votes reproduced **all 12** English Base percentages in the paper's Table 1, including GPT-4's 478 of 800. This checks the scoring, not the missing original prompts.

The paper describes 121 scenarios. The English release contains 140 distinct texts after we fold case and whitespace. Among the 193 matched questions there were 135. Treating three pairs that share a Chinese translation as the same story left 132 groups. None of the interval conclusions changed. [Check both groupings](groups.json) or [repeat the comparison](../../../training/README.md#recreate-the-emotion-and-cause-comparison). We didn't use these questions to change the reader or train it on the answers.
