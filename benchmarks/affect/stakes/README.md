# The event was easier to spot than the feeling

Iris gets the keys to her new apartment. The last tenant has taken his workbench with him. She'd pictured herself cutting dress patterns on it. In the other version, she needs the space for her father's hospital bed that night.

The local reader picked **the missing bench** both times. It also picked **relief** both times. The writer intended disappointment in the first version and relief in the second. [Try the two openings](https://socialite.tsc.hk/#stakes) or [read all 48 pairs](../../../data/affect/stakes.tsv).

## First answers on 96 stories

Each reader picked one of six feelings and then one of four events to explain **its own answer**. All four events happened. A story counts when both choices match the writer's key. A pair counts only when the reader gets both stories right. The two versions never appeared together in a session.

| Reader | Pairs of 48 | Stories of 96 | Feelings of 96 | Events of 96 | Adjusted 95% interval for local minus reader, points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local Qwen3.5-9B, 4-bit | 24 | 63 | 66 | 88 | |
| GLM 5.3 | 48 | 96 | 96 | 96 | −64.58 to −37.50 |
| GPT-6.2 Astra | 48 | 96 | 96 | 96 | −64.58 to −37.50 |
| Muse Wonder 1.0 | 48 | 96 | 96 | 96 | −64.58 to −37.50 |
| Opus 5.5 | 48 | 96 | 96 | 96 | −64.58 to −37.50 |
| Kimi K3.1 Pro | 47 | 95 | 95 | 96 | −60.42 to −35.42 |
| DeepSeek V4.1 Flash | 46 | 94 | 95 | 95 | −60.42 to −33.33 |
| GPT-6 Luna | 46 | 94 | 95 | 95 | −60.42 to −29.17 |
| Grok 4.7 | 44 | 92 | 92 | 96 | −60.42 to −25.00 |
| Haiku 5.5 | 44 | 92 | 94 | 92 | −60.42 to −25.00 |
| MiMo v2.6 Pro | 43 | 90 | 90 | 96 | −56.25 to −22.92 |

The local model solved 10 of 16 pairs when only the cause changed, eight when only the feeling changed and six when both changed. It changed its answer twice when the feeling stayed the same and twice when the relevant event stayed the same.

The [eight writing sessions](../../../training/stakes_writers.md) contributed six pairs each. The local model solved 2, 2, 2, 3, 4, 3, 4 and 4 pairs respectively. Leaving out any one session still put every outside reader ahead. The intervals use 50,000 paired draws of whole sessions, adjusted together for all the outside comparisons. Eight sessions tell us little about other styles of writing. The writers used two models from the same family. Other readers from that family may share their assumptions. A writer's intended emotion doesn't establish what a real person would feel.

## Asking about the event first took fewer questions

We tried picking an event first and then asking how it would affect the person. In two questions this solved **28 pairs**, as many as computing scores for every combination in both directions and four orders. The two methods disagreed. Neither saw a correct answer or the other version of a story.

| Local rule | Pairs | Stories | Feelings | Events | Adjusted 95% interval for both directions minus rule, points |
| --- | ---: | ---: | ---: | ---: | ---: |
| First answers | 24 | 63 | 66 | 88 | −4.17 to +16.67 |
| Feeling first, restrict to letters | 25 | 63 | 66 | 87 | −8.33 to +16.67 |
| All combinations, one order | 25 | 63 | 67 | 87 | −6.25 to +16.67 |
| Average four orders, feeling first | 26 | 67 | 71 | 89 | 0.00 to +12.50 |
| Vote on the best combination | 27 | 68 | 71 | 90 | 0.00 to +8.33 |
| All combinations, four orders | 26 | 67 | 71 | 89 | 0.00 to +12.50 |
| Event first, restrict to letters | 28 | 70 | 73 | 92 | −16.67 to +12.50 |
| All combinations, event first, four orders | 27 | 70 | 73 | 92 | 0.00 to +8.33 |
| Both directions, four orders | 28 | 69 | 72 | 91 | |
| Both directions, hide the opening | 0 | 26 | 36 | 50 | +43.75 to +75.00 |

Each order takes seven questions in the forward direction and five in reverse. The full method needs 48 questions per story. It missed Iris in the opposite direction, choosing disappointment twice. Without the opening, the model gave the same two answers across each pair. No pair can be solved that way. The full method failed the [advance rule](../../../training/stakes.md#count-both-versions-or-neither), so these results don't change the local commands.

## Descriptions helped on familiar stories

What does relief mean here? The reader could choose “A problem they feared has passed or a burden has been lifted.” We [fixed one description per feeling](../../../training/reactions.py) and asked the question in six orders. The reader kept its own event choice, including all four mistakes. Hiding the opening was a separate check that removed it from both questions.

| Local rule | Pairs of 48 | Stories of 96 | Feelings of 96 | Events of 96 | Adjusted 95% interval for names and descriptions minus rule, points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Names, six orders | 28 | 72 | 75 | 92 | −2.08 to +22.92 |
| Descriptions, six orders | 35 | 80 | 84 | 92 | −12.50 to +6.25 |
| Names and descriptions, six orders | 33 | 79 | 82 | 92 | |
| Names and descriptions, first order | 34 | 78 | 82 | 92 | −12.50 to +10.42 |
| Hide the chosen event when asking about the feeling | 32 | 78 | 82 | 92 | 0.00 to +8.33 |
| Hide the opening throughout | 0 | 32 | 49 | 53 | +52.08 to +83.33 |

Compared with asking about the event first in one order, names and descriptions fixed six pairs and lost one. The adjusted interval ran from −2.08 to +20.83 points. The reader changed a feeling that should have stayed fixed twice, up from once. It missed the [advance rule](../../../training/reactions.md#score-the-whole-pair) of 36 pairs, 82 stories and no more such changes. Descriptions alone scored higher, but we didn't choose that method in advance.

We knew the first scores before designing these questions. These are development results. [The answer file](reactions/answers.json) preserves all 2,592 sets of six scores. The [comparison](reactions/comparison.json) includes the results after leaving each writing session out.

## A trained reader tied the simpler list

We wrote [96 separate training stories](../../../data/affect/reaction_train.tsv). For each story the model picked the event, read a list of six reactions in six orders and considered each reaction on its own. We trained it to rank the intended explanation above the other five. That took 13 questions per story, compared with seven for the list alone. The reader kept its event choices, so even a perfect choice of feeling could solve only **44 of 48 pairs**.

The ranker solved **35 pairs**. It fixed seven pairs and lost none against asking about the event first. Against the trained list it fixed one and lost one. Two simpler controls solved 36 pairs. The last two counts below show how often the reader changed an answer that should have stayed the same.

| Local rule | Pairs | Stories | Feelings | Unneeded feeling changes | Unneeded event changes | Adjusted 95% interval for ranker minus rule, points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Event first | 28 | 70 | 73 | 1 | 0 | +6.25 to +22.92 |
| Names and descriptions | 33 | 79 | 82 | 2 | 0 | +0.00 to +10.42 |
| Ask about each feeling | 26 | 72 | 75 | 6 | 0 | +6.25 to +31.25 |
| Subtract the answer with no facts | 16 | 58 | 61 | 4 | 0 | +25.00 to +58.33 |
| Ask about each feeling with only the event | 9 | 40 | 42 | 5 | 0 | +35.42 to +75.00 |
| Subtract the list without the opening | 32 | 78 | 82 | 3 | 0 | −6.25 to +20.83 |
| Train on the list | 35 | 82 | 86 | 2 | 0 | −8.33 to +8.33 |
| Train on the list and the effect of the opening | 34 | 81 | 85 | 2 | 0 | +0.00 to +8.33 |
| Classify each option separately | 34 | 81 | 84 | 1 | 0 | −8.33 to +12.50 |
| Shuffle individual readings in training | 34 | 81 | 84 | 1 | 0 | −8.33 to +12.50 |
| Withhold the opening for individual readings | 34 | 80 | 84 | 2 | 0 | +0.00 to +8.33 |
| Rank with states alone | 36 | 82 | 86 | 1 | 0 | −8.33 to +0.00 |
| Rank with scores alone | 33 | 80 | 83 | 2 | 0 | +0.00 to +12.50 |
| Rank without the list | 36 | 82 | 86 | 1 | 0 | −8.33 to +0.00 |
| Rank with states and both scores | 35 | 82 | 86 | 2 | 0 | Reference |

The [advance rule](../../../training/reaction_rank.md#compare-the-same-pairs) required at least 36 pairs and no extra changes to a fixed answer. The ranker missed both. It also lost its lead over shuffled training when we left out one writing session. We kept the original reader. This was a replay of familiar stories, and every outside reader still solved more pairs.

The [fit record](rank/fit.json), [scores](rank/answers.json) and [paired comparisons](rank/comparison.json) cover all nine fits. NumPy warned of division by zero during matrix multiplication. Recomputing the products as sums of individual terms verified the losses, gradients and all 5,184 scores. The largest absolute score difference was below 0.00000000000003. We kept the original tolerances and decisions.

## What the sessions saw

Readers got the same story, choices, display order and follow-up wording. The local model saw one question at a time. Outside sessions got packets of 48, with each packet and each follow-up in a fresh session. System instructions and inference budgets differ. Names identify requested routes. We can't verify each provider's internal checkpoint. Four readers matched every answer in the key. We kept all four runs.

One Astra session paused for a directory check. Both Grok follow-ups needed clarification about the fictional task before opening their packets. Those sessions resumed without answer feedback. MiMo's second feeling packet timed out without returning any answers. We repeated that empty request. No complete run had malformed decisions. Gemini 4 Neon and Gemini 4 Hydrogen were unavailable for this comparison.

The [answers](answers/) include the local scores and each outside session's numbered choices. The [comparison](comparison.json) records the questions' digests, answer digests, original event keys, every decision and the paired intervals. [Replay them on CPU](../../../training/README.md#change-the-opening-and-keep-the-ending) without downloading a model. The [older EmoBench questions](../emobench/) have different choices and readers. Keep those results separate.
