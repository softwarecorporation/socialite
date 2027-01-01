# Who’s nervous about going on air?

“I’m proud of the radio play we wrote. The thought of missing a cue on air has **our director biting his nails**.”

Change the last words to “**me biting my nails**.” The original classifier put fear and joy in both messages. Asking about the writer's own feelings gave **joy** for the first and **fear and joy** for the second. Pride belongs to the joy group in this test.

On [80 new pairs](../../../data/affect/voices.tsv), the same 9B model got both messages exactly right in **48 pairs**, up from 10. Six outside readers got all 80. [Try the pairs](https://socialite.tsc.hk/#voices), including the 32 where the new reading missed at least one answer.

## The question helped more than combining scores

The original `emotions --broad` uses the largest score in each group. We also tried the score for the group name alone, the mean, and [combining all the related scores](../../../training/within_group.md) with noisy OR. Combining scores raised macro F1 from 71.45 to 74.73, but **lost one complete pair**. It failed the [advance rule](../../../training/voices.md#score-both-versions-together).

`writer --multiple` asks about each of five groups twice. It switches which letter means yes and keeps the group when the two scores together favor yes. This takes ten readings of a message and adds no weights. It recognized 54 of 80 changes in the intended direction, up from 15. It wrongly added 30 labels, down from 103, and missed 11, down from 15. Half of its extra labels were joy. In the 40 messages with no intended feeling, it still added 20 labels.

The gain over the maximum was **16.83 points** in macro F1. It ranged from 15.48 to 18.73 after leaving out one writing session at a time. Micro F1 rose from 71.08 to 87.91. The question cleared the criteria for an optional command. Asking with “no” first alone got just as many complete pairs. We couldn't establish a benefit from combining orders.

## Eleven outside readers answered the same questions about the writer

Macro F1 gives equal weight to anger, fear, joy, sadness and surprise. A message counts as exact only when the reader selected all and only the intended groups. A pair needs two exact answers. Extra and missed count individual labels. The last column gives an adjusted 95% interval for **both orders minus that row** in macro F1 points. A negative interval favors the other reader.

| Reader | Macro F1 /100 | Exact /160 | Pairs /80 | Extra | Missed | Gap interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5.5 | 100.00 | 160 | 80 | 0 | 0 | −18.32 to −6.97 |
| GPT-6 Luna | 100.00 | 160 | 80 | 0 | 0 | −18.32 to −6.97 |
| GPT-6.2 Astra | 100.00 | 160 | 80 | 0 | 0 | −18.32 to −6.97 |
| Gemini 4 Hydrogen | 100.00 | 160 | 80 | 0 | 0 | −18.32 to −6.97 |
| MiMo V2.6 Pro | 100.00 | 160 | 80 | 0 | 0 | −18.32 to −6.97 |
| Muse Wonder | 100.00 | 160 | 80 | 0 | 0 | −18.32 to −6.97 |
| Claude Haiku 5.5 | 99.69 | 159 | 79 | 1 | 0 | −17.88 to −6.97 |
| DeepSeek V4.1 Flash | 99.68 | 159 | 79 | 0 | 1 | −17.88 to −6.97 |
| Kimi K3.1 Pro | 99.37 | 159 | 79 | 1 | 1 | −18.17 to −5.93 |
| Grok 4.7 | 99.07 | 158 | 78 | 2 | 1 | −18.19 to −4.63 |
| Local 9B, both orders | 88.27 | 123 | 48 | 30 | 11 | Reference |
| Local 9B, no first | 87.47 | 123 | 48 | 23 | 18 | −1.74 to +3.63 |
| Local 9B, yes first | 87.35 | 120 | 46 | 34 | 11 | +0.00 to +1.77 |
| GLM 5.3 | 86.38 | 140 | 62 | 20 | 19 | −5.36 to +7.10 |
| Local 9B, combined scores | 74.73 | 69 | 9 | 96 | 10 | +6.16 to +18.92 |
| Local 9B, mean | 74.69 | 71 | 11 | 93 | 12 | +7.64 to +18.35 |
| Local 9B, maximum | 71.45 | 65 | 10 | 103 | 15 | +9.33 to +23.11 |
| Local 9B, direct label | 59.50 | 39 | 3 | 175 | 22 | +21.03 to +35.57 |

Ten outside readers led the new question on macro F1 even after adjustment. The difference with GLM 5.3 was inconclusive, and GLM got 14 more pairs right. **Every outside reader solved more pairs.** Gemini 4 Neon had no packets to score. We didn't substitute another model. All 22 completed outside packets had 80 valid answers each.

## What the pairs test

In [pair C04](../../../data/affect/voices.tsv), a writer says they felt disappointed when a sketch didn't make the show. “That feeling has passed” changes to “that feeling hasn't passed.” Both orders gave no label for the first version and sadness for the second. The maximum gave sadness and surprise both times. We chose the sketch and the radio play as examples before collecting predictions.

Eight [AI writing sessions](../../../training/voice_writers.md) supplied ten pairs each after we fixed the local rules. In half the pairs the writer gains a second feeling. The others go from none of the five to one. The writers supplied the intended readings. Related model families may recognize each other's style. This is a controlled test of new fiction, not a sample of how people write in daily life.

Each local reading saw one message. Each outside reader got two separate sessions with 80 shuffled messages apiece, one version of each pair per session. We kept the first answers. Haiku's first session needed a second step to save its answers. The readers shared the group definitions, but their prompts, response formats and computing budgets differed. We didn't train on their responses.

We drew 50,000 paired samples of the eight writing sessions. For each candidate we adjusted separately for six local comparisons and eleven outside comparisons. These estimates are coarse with so few sessions, especially near a perfect score. [Replay the comparison](../../../training/README.md#check-several-feelings-in-one-message) from the [saved answers](answers/), [individual decisions](readings.json) and [full results](comparison.json).

## The writer question missed more feelings in human comments

We ran the same question on [a random sample of 256 English BRIGHTER comments](../../../training/comments.md). [BRIGHTER asks](https://arxiv.org/html/2502.11926v4#A3.SS1) what the speaker might have felt. Raters can infer fear from an event alone. Our question requires evidence that the writer feels it now. Neither task verifies what someone actually felt.

The writer question agreed exactly with the raters on three more comments than Socialite’s original maximum. It added 84 fewer labels and **missed 79 more**. The largest drop was in fear. Of 141 comments where raters marked fear, the writer question found 26, the maximum found 74 and combining related scores found 86.

The gain on fiction **didn’t carry over**. The gap to the original maximum was inconclusive. The writer question trailed Socialite’s combined scores, both VvG-1 settings, and the combined scores of EmoAxis and Cirimus ModernBERT base even after adjustment. It beat only the version of the same question that offers “no” first.

Each classifier used its earlier cutoffs from GoEmotions. “Maximum” uses the highest score in each group. “Combined” uses noisy OR. The last column gives the simultaneous 95% interval for the writer question in both orders minus that row, in macro F1 points. Micro F1 pools individual label decisions across the five groups.

| Reader | Macro F1 /100 | Micro F1 /100 | Exact /256 | Extra | Missed | Gap interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VvG-1, combined | 57.49 | 61.07 | 84 | 121 | 162 | −21.96 to −2.38 |
| EmoAxis, combined | 57.46 | 61.62 | 85 | 110 | 164 | −21.99 to −2.94 |
| VvG-1, maximum | 56.66 | 60.19 | 82 | 120 | 167 | −21.39 to −1.68 |
| Socialite, combined | 55.54 | 60.08 | 80 | 112 | 171 | −19.62 to −0.99 |
| Cirimus ModernBERT base, combined | 55.19 | 58.86 | 84 | 134 | 168 | −19.81 to −0.16 |
| SamLowe RoBERTa, combined | 54.82 | 60.08 | 82 | 112 | 171 | −20.23 to +0.50 |
| Cirimus ModernBERT base, maximum | 54.45 | 57.41 | 79 | 150 | 169 | −19.34 to +0.88 |
| Cirimus UltraBERT, combined | 53.70 | 57.30 | 78 | 139 | 174 | −18.87 to +1.50 |
| Cirimus ModernBERT large, combined | 52.13 | 53.62 | 67 | 121 | 199 | −16.89 to +3.12 |
| Cirimus UltraBERT, maximum | 52.12 | 54.77 | 70 | 149 | 183 | −16.71 to +2.69 |
| Socialite, maximum | 52.09 | 56.26 | 67 | 127 | 184 | −16.16 to +2.68 |
| SamLowe RoBERTa, maximum | 51.81 | 54.80 | 69 | 130 | 190 | −16.31 to +2.98 |
| Fyaronskiy ModernBERT large, combined | 51.73 | 56.08 | 69 | 119 | 188 | −16.16 to +3.27 |
| Fyaronskiy ModernBERT large, maximum | 49.59 | 53.96 | 69 | 114 | 200 | −13.65 to +4.94 |
| EmoAxis, maximum | 48.59 | 49.78 | 55 | 132 | 213 | −13.23 to +6.28 |
| Writer, yes first | 48.52 | 47.06 | 68 | 58 | 248 | −8.33 to +1.13 |
| Cirimus ModernBERT large, maximum | 47.28 | 49.17 | 61 | 113 | 222 | −11.84 to +7.83 |
| Writer, both orders | 45.45 | 44.16 | 70 | 43 | 263 | Reference |
| Writer, no first | 40.75 | 39.54 | 67 | 34 | 281 | +0.72 to +9.89 |

We kept duplicate comments together in 250 groups for 25,000 paired bootstrap draws. We adjusted for 18 comparisons. This sample is new to the writer question, but the classifiers had already run on [the full panel](../within_group/). No outside service saw a comment. The [results](comments.json) contain aggregates only.

## Asking what the speaker might have felt recovered more fear

“The lift dropped two floors before it stopped.” A reader could infer fear from the event. The sentence leaves open whether the speaker feels afraid now. We [changed the question](../../../training/perceived.md) to follow BRIGHTER’s instructions, described each emotion and asked whether it was present or absent in the speaker’s account. We switched the answer order and combined both readings. That takes ten readings per comment, compared with one for a classifier.

On the original 256 comments this question found **74 of 141** fear labels, up from 26. Across the five feelings it missed 82 fewer labels and added 59 more unsupported ones. Exact matches rose from 70 to 77. Macro F1 rose from 45.45 to **56.71**. The adjusted 95% interval for the gain was +2.57 to +20.42 points. We changed several parts of the question together. We can’t say which part helped.

### On 384 different comments the gap to the classifiers was inconclusive

We selected these comments without looking at the labels, excluding any match to the first sample after normalization. We did not use either sample to set cutoffs. The classifiers had already seen the full panel at evaluation time. Their cutoffs come from GoEmotions. This is a follow-up on the same source.

| Reader | Macro F1 /100 | Micro F1 /100 | Exact /384 | Extra | Missed | Gap interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Speaker, present first | 64.00 | 64.61 | 120 | 201 | 223 | −6.51 to +0.62 |
| Speaker, both orders | 61.08 | 61.58 | 119 | 134 | 279 | Reference |
| Socialite, combined | 60.16 | 62.47 | 101 | 154 | 263 | −6.55 to +8.02 |
| VvG-1, combined | 60.02 | 62.69 | 109 | 161 | 258 | −6.79 to +8.35 |
| Socialite, maximum | 59.59 | 61.61 | 98 | 183 | 257 | −5.57 to +8.45 |
| Speaker, absent first | 55.69 | 55.80 | 110 | 98 | 336 | +1.84 to +9.54 |

We chose to combine both orders before seeing any answers. Putting “present” first alone produced the highest macro F1 here, but it added 67 more unsupported labels. Compared with Socialite’s maximum, the two-order question got 21 more comments exactly right, missed 22 more individual labels and scored slightly lower on micro F1. **We kept the packaged reader unchanged.**

Each cell below gives macro F1 on those same 384 comments. “Combined” pools the scores with noisy OR. “Direct” takes the score for the group’s own name. The other two columns use the maximum or mean of the related scores.

| Reader | Combined | Maximum | Direct | Mean |
| --- | ---: | ---: | ---: | ---: |
| Socialite | 60.16 | 59.59 | 53.55 | 60.60 |
| VvG-1 | 60.02 | 60.32 | 60.30 | 59.51 |
| EmoAxis | 57.07 | 52.95 | 53.35 | 58.14 |
| SamLowe RoBERTa | 56.50 | 53.96 | 51.92 | 55.43 |
| Cirimus UltraBERT | 55.84 | 54.20 | 54.25 | 55.44 |
| Cirimus ModernBERT base | 55.04 | 53.88 | 53.71 | 55.12 |
| Fyaronskiy ModernBERT large | 54.51 | 53.93 | 53.22 | 53.99 |
| Cirimus ModernBERT large | 53.55 | 50.90 | 54.41 | 53.81 |

The gap intervals subtract each row from the two-order question. We drew 25,000 paired samples of the 374 distinct text groups in the main comparison and 250 in the replay, adjusting for 34 and 35 comparisons respectively. The question didn’t establish a lead over all four rules of any classifier. [Reproduce the comparison](../../../training/README.md#ask-what-the-speaker-might-have-felt) or inspect [both sets of aggregate counts and intervals](perceived.json).

## A third vote changed individual labels but left the exact count unchanged

Switching the order of “present” and “absent” changed 244 decisions on 170 of the 384 comments. The rule above adds both margins. Instead, we gave the same 9B model’s classifier the deciding vote whenever the answers disagreed. That got 145 of those 244 decisions right, up from 138. It corrected 54 mistakes and introduced 47 others.

| BRIGHTER sample | Rule | Macro F1 | Exact | Extra | Missed | Adjusted difference in F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 384 | Add the margins | 61.08 | 119 | 134 | 279 | Reference |
| 384 | Third vote | 61.09 | 119 | 122 | 284 | −3.68 to +3.65 |
| 256 | Add the margins | 56.71 | 77 | 102 | 181 | Reference |
| 256 | Third vote | 57.48 | 77 | 87 | 184 | −3.70 to +5.13 |

These are two replays of known results. The classifier would add a reading on 170 and 114 comments respectively. Both samples lost some true labels and neither established a lead. We kept the original rule. The 95% intervals adjust for 35 and 36 comparisons within their samples. [Replay the vote](../../../training/README.md#replay-the-disagreements) or inspect the [counts by feeling and all comparisons](settle.json).
