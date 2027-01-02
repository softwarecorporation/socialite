# Did Sefra choose to write the price tags?

At a night market, Sefra has five minutes to label her mugs. She can write the tags by hand or use preprinted ones. Either method works. We changed who got to choose.

| What happens next | Local evidence check |
| --- | --- |
| Sefra takes the pen and hands the printed tags to her partner. | Prefers to write them |
| She takes the printed tags and hands over the pen. | Would rather avoid writing them |
| Her partner assigns her to write the tags. | Unclear |

We picked [this situation, G05](../../../data/affect/current.tsv), before scoring. The direct question also got all three right. The difference between readers shows up across the full set.

## The main gain came from knowing when to answer

The same local 9B model solved **38 of 48 situations** with the evidence check, up from six for the direct question and 26 for the trained reader that combined answer scores and internal state. A situation counts only when the reader recognizes a wish, a reluctance and an open question in three separate passages.

The check asks whether a current view or a free choice tells us what the person wants. It weighs those answers against two reasons to withhold judgment: the passage describes only conduct or logistics, or the apparent preference doesn't apply. A second question asks which way the person leans. Four orders of the first question and two of the second take **six passes per passage**. The reader averages scores by meaning and withholds judgment on a tie.

Keeping the direct question's decision about **whether** to answer solved only seven situations. Keeping its decision about **which way** the person leaned reproduced all 144 choices of the new reader. We found no gain from the extra direction question here. Reducing the four kinds of evidence to two solved seven situations but made fewer guesses. The four-way check failed our rule for claiming an advantage over that control.

| Intended answer | Prefers | Avoids | Unclear |
| --- | ---: | ---: | ---: |
| Prefers | 45 | 0 | 3 |
| Avoids | 0 | 46 | 2 |
| Open | 5 | 1 | 42 |

The reader missed five preferences and guessed six times. It got five of eight changes of circumstances right across all three versions, six changes of speaker, six free choices, seven corrections, seven rules and seven quotations.

## The outside readers solved 44 to 48 situations

“Right” counts passages. A guess assigns a preference where none follows. A reversal swaps a wish and an aversion. A miss leaves a supported preference open. The last column gives the evidence check's lead in complete situations, in percentage points. Negative numbers favor the other reader.

| Reader | Situations /48 | Right /144 | Guesses /48 | Reversed | Missed | Invalid | Lead and adjusted 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9B evidence check | 38 | 133 | 6 | 0 | 5 | 0 | Reference |
| Direct question | 6 | 100 | 40 | 2 | 2 | 0 | +66.67 (+50.00 to +77.08) |
| Words and pairs | 4 | 68 | 16 | 20 | 40 | 0 | +70.83 (+50.00 to +87.50) |
| Answer scores | 23 | 118 | 17 | 2 | 7 | 0 | +31.25 (+20.83 to +43.75) |
| Internal state | 27 | 122 | 14 | 1 | 7 | 0 | +22.92 (+6.25 to +45.83) |
| Scores and state | 26 | 121 | 14 | 2 | 7 | 0 | +25.00 (+10.42 to +45.83) |
| Reminder, first letter | 31 | 127 | 10 | 3 | 4 | 0 | +14.58 (+2.08 to +27.08) |
| Reminder, word scores | 29 | 124 | 12 | 2 | 6 | 0 | +18.75 (+4.17 to +35.42) |
| One evidence order | 33 | 127 | 2 | 0 | 15 | 0 | +10.42 (−4.17 to +25.00) |
| Two kinds of evidence | 7 | 88 | 2 | 0 | 54 | 0 | +64.58 (+45.83 to +81.25) |
| Original direction | 38 | 133 | 6 | 0 | 5 | 0 | 0.00 (0.00 to 0.00) |
| Original presence decision | 7 | 102 | 39 | 1 | 2 | 0 | +64.58 (+50.00 to +77.08) |
| DeepSeek V4.1 Flash | 48 | 144 | 0 | 0 | 0 | 0 | −20.83 (−33.33 to −6.25) |
| GPT-6.2 Astra | 48 | 144 | 0 | 0 | 0 | 0 | −20.83 (−33.33 to −6.25) |
| Grok 4.7 | 48 | 144 | 0 | 0 | 0 | 0 | −20.83 (−33.33 to −6.25) |
| Kimi K3.1 Pro | 48 | 144 | 0 | 0 | 0 | 0 | −20.83 (−33.33 to −6.25) |
| Muse Wonder 1.0 | 48 | 144 | 0 | 0 | 0 | 0 | −20.83 (−33.33 to −6.25) |
| Opus 5.5 | 48 | 144 | 0 | 0 | 0 | 0 | −20.83 (−33.33 to −6.25) |
| GLM 5.3 | 47 | 143 | 1 | 0 | 0 | 0 | −18.75 (−33.33 to 0.00) |
| MiMo v2.6 Pro | 47 | 143 | 0 | 0 | 1 | 0 | −18.75 (−33.33 to 0.00) |
| GPT-6 Luna | 46 | 142 | 1 | 0 | 1 | 0 | −16.67 (−31.25 to 0.00) |
| Haiku 5.5 | 44 | 140 | 1 | 0 | 3 | 0 | −12.50 (−31.25 to +12.50) |

The evidence check cleared the [comparison rule](../../../training/current.md#what-would-count-as-a-gain) against all seven earlier local readers. Against the combined fit it repaired 13 situations and spoiled one. The lead ranged from 19.05 to 28.57 points after dropping one writing session at a time. It didn't beat any outside reader. Gemini 4 Hydrogen and Gemini 4 Neon didn't return all three packets. Neither counts as a score.

## What the comparison can tell us

We fixed the questions after studying [earlier mistakes](../preferences/), before eight new AI [writing sessions](../../../training/current_writers.md) supplied these passages. Four separate sessions reviewed the stories before scoring. The format and writing model families were familiar. These are fictional stories with intended answers, not judgments from the people described.

Each outside reader answered the direct question in three fresh sessions of 48 passages. Each packet contained one version per situation. The local readers saw one passage at a time. The procedures cost different amounts to run. None learned from an outside answer. We resampled eight whole writing sessions 50,000 times, with separate adjustments for seven earlier readers, four controls and ten outside readers. With eight sessions these intervals are imprecise, especially near a perfect score.

The result qualifies the [experimental local command](../../../training/README.md#try-an-example-without-saving-the-passage). It needs a named person, goal and option. It doesn't establish necessity or permission, or change `signals`.

[Inspect the first answers](answers/) · [Check every decision and interval](comparison.json) · [Repeat the comparison](../../../training/README.md#check-which-preference-still-holds)

## Learning when to answer didn't travel well

After the comparison, we used both sets of stories for development. We trained a classifier on one set to decide whether the person had expressed a preference, then asked it about the other set. The reader still chose between a wish and an aversion the same way. Training added two questions to the earlier six.

| Stories the reader answered | Method | Situations /48 | Right /144 | Guesses /48 | Reversals /96 |
| --- | --- | ---: | ---: | ---: | ---: |
| First set | Evidence check | 30 | 123 | 15 | 2 |
| First set | Trained on second set | 31 | 125 | 14 | 2 |
| Second set | Evidence check | 38 | 133 | 6 | 0 |
| Second set | Trained on first set | 36 | 131 | 3 | 1 |

Training cut the number of guesses from 21 to 17. It also reversed one more preference. Both methods got 256 of 288 passages right. The classifier solved one fewer situation overall. Neither comparison established a lead after accounting for the eleven alternatives. We kept the six-question procedure.

[Transfer rules](../../../training/strength.md) · [Decisions, controls and intervals](strength/comparison.json) · [Repeat the fits](../../../training/README.md#train-on-one-set-of-situations-and-predict-the-other)
