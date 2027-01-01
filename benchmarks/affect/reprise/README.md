# Four meanings of “the old date stamp”

One writer takes back a suggestion to save it. Another cries because Mum used it every morning. A third chooses it over a bookend. A fourth can’t match a smudge on a library slip without it. The [joint reader](../../../training/reprise.py) got all four versions of [E2](../../../data/affect/reprise.tsv#L11) right, each in isolation.

We trained one four-class linear classifier on the [previous 96 notes](../frames/), using the same frozen 4-bit Qwen3.5-9B twice with the phrase visible and twice with it covered. We then tested **96 different notes**. Joint training solved 21 whole situations, compared with 11 for the previous filter and 12 for asking directly. All three outside readers solved 24. We didn’t change the default reader.

## All three errors were calls of “feeling”

| Note | What the marked words mean | What the reader missed |
| --- | --- | --- |
| [E1, the window chair](../../../data/affect/reprise.tsv#L10) | No current view | The complaint belongs to a character in a comic. The writer is angry about dinner. |
| [G2, the rain stick](../../../data/affect/reprise.tsv#L15) | Wish | The writer picks a familiar prop for the rehearsal. A recording would also work. |
| [H1, the flour bin](../../../data/affect/reprise.tsv#L16) | Need | The inspector must see the lot number on the bin. The writer dreads the icy walk home. |

The reader found all 24 feelings. It called one fictional complaint, one choice and one practical requirement feelings too. Its answer is a category. It doesn’t identify the emotion or explain why it chose it.

## The same notes went to all 20 readers

“All four” requires four correct answers for a phrase. “Extra” counts views the writer didn’t hold. “Missed” counts genuine views rejected. “Wrong kind” counts confusion between a feeling, a wish and a need. All answers were valid. The 17 local rows are ways of using one decoder.

| Reader | All four /24 | Notes /96 | Extra | Missed | Wrong kind |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5.5 | 24 | 96 | 0 | 0 | 0 |
| GLM 5.3 | 24 | 96 | 0 | 0 | 0 |
| GPT-6.2 Astra | 24 | 96 | 0 | 0 | 0 |
| Joint training (`joint`) | 21 | 93 | 1 | 0 | 2 |
| Just the hidden phrase question (`context`) | 20 | 91 | 2 | 2 | 1 |
| Without the group term (`ordinary`) | 19 | 91 | 2 | 0 | 3 |
| Just the visible phrase question (`intact`) | 18 | 90 | 3 | 0 | 3 |
| Answer scores instead of states (`scores`) | 17 | 88 | 4 | 1 | 3 |
| Visible line (`visible`) | 13 | 85 | 9 | 0 | 2 |
| Direct question (`direct`) | 12 | 84 | 9 | 0 | 3 |
| Trained on feelings (`transfer`) | 12 | 81 | 1 | 12 | 2 |
| Previous two-stage filter (`joined`) | 11 | 77 | 0 | 18 | 1 |
| Without pair training (`unpaired`) | 11 | 74 | 0 | 21 | 1 |
| Hidden phrase filter (`masked`) | 9 | 75 | 0 | 19 | 2 |
| Visible phrase filter (`full`) | 9 | 72 | 1 | 22 | 1 |
| Answer margins (`margins`) | 6 | 67 | 0 | 28 | 1 |
| Reverse order (`reverse`) | 3 | 60 | 2 | 34 | 0 |
| No ownership check (`kind`) | 0 | 70 | 24 | 0 | 2 |
| Split question (`split`) | 0 | 25 | 0 | 71 | 0 |
| First order (`forward`) | 0 | 24 | 0 | 72 | 0 |

## Why the result didn’t clear our checks

The previous filter made no false claims. Joint training made one. We required no increase. We also required a lead over three earlier methods, accounting for 16 local comparisons. The adjusted interval for the difference from the previous filter excluded zero, but the separate sign test didn’t pass. Of 4,096 ways to swap readers within entire writing sessions, 32 gave a difference at least as large in either direction. The limit was 12. The direct comparison had the same count.

| Joint training minus | Whole situations | Adjusted 95% interval | Sign exchanges |
| --- | ---: | ---: | ---: |
| Previous filter | +10 | +3 to +17 | 32/4,096 |
| Direct question | +9 | +3 to +15 | 32/4,096 |
| Hidden phrase filter | +12 | +6 to +18 | 8/4,096 |
| Each outside reader | −3 | −7 to 0 | 1,024/4,096 |

The outside comparisons form a separate family of three. An interval touching zero doesn’t establish equality. The [full results](comparison.json) also don’t establish which part helped: combining both questions, emphasizing differences within a group or using internal states instead of answer scores. The earlier filter used different training notes as well as a different decision rule.

We chose the design on the earlier set and fixed the [plan](../../../training/reprise.md) before requesting the new notes. Twelve separate writing sessions followed [one brief](../../../training/reprise_writers.md). We edited the fiction before prediction. The labels describe that assignment, not consensus among human readers. The two sets share writing models and an editor. We marked the target phrase for everyone. Outside readers saw four shuffled packets of 24 unrelated notes each, one version per situation in each session. The local model saw one note per call. The test neither equalizes compute nor measures how well a reader finds the right phrase in conversation.

[Try the reader or replay the test](../../../training/README.md#train-the-four-answers-together) · [First answers](answers/) · [Every decision](readings.json) · [Sources](../../../references.MD)
