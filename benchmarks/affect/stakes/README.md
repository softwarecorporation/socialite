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

## What the sessions saw

Readers got the same story, choices, display order and follow-up wording. The local model saw one question at a time. Outside sessions got packets of 48, with each packet and each follow-up in a fresh session. System instructions and inference budgets differ. Names identify requested routes. We can't verify each provider's internal checkpoint. Four readers matched every answer in the key. We kept all four runs.

One Astra session paused for a directory check. Both Grok follow-ups needed clarification about the fictional task before opening their packets. Those sessions resumed without answer feedback. MiMo's second feeling packet timed out without returning any answers. We repeated that empty request. No complete run had malformed decisions. Gemini 4 Neon and Gemini 4 Hydrogen were unavailable for this comparison.

The [answers](answers/) include the local scores and each outside session's numbered choices. The [comparison](comparison.json) records the questions' digests, answer digests, original event keys, every decision and the paired intervals. [Replay them on CPU](../../../training/README.md#change-the-opening-and-keep-the-ending) without downloading a model. The [older EmoBench questions](../emobench/) have different choices and readers. Keep those results separate.
