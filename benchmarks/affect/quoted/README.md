# Is the waiter nervous, or reading a line?

“I’m nervous about taking my first order.”

In [story B02](../../../data/affect/quoted.tsv) a waiter reads that line off a cue card for a comedy sketch. Between takes, the waiter admits the very same thing to the director. Only the second version tells us how the waiter feels. We also change what Malik does: he puts an order pad in his pocket, or he’s too nervous to hold his pen.

The four-choice rule with cutoffs answered **yes in all four versions**. Each outside reader answered no for the two performances and yes for both admissions. This was the strongest local rule in the [previous test](../holder/), where it solved 38 of 40 stories. We chose it for this test before collecting new writing. **It solved 22 of 40 here.**

## The reader often believed the quotation

The rule got 76 of 80 answers right when the writer meant the words now. When the words belonged to someone else, a past moment, a performance or an imagined future, it still assigned the writer that feeling **21 times out of 80**. The original maximum did so 78 times. Yes or no did so 13 times, but missed more genuine reactions.

Each reader knew which feeling to check. A story counts only with all four answers right. “Changes” counts pairs that correctly switch from no to yes when the quotation takes on a new meaning. “Flips” counts answers that change when only the companion’s reaction changes. “Extra” counts false claims when the companion alone reacts. “Missed” counts misses when both react. These counts overlap.

| Reader | Stories /40 | Answers /160 | Changes /80 | Flips /80 | Extra /40 | Missed /40 | Adjusted 95% interval | Exchange |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5.5 | 40 | 160 | 80 | 0 | 0 | 0 | −62.5 to −30.0 | 2/256 |
| GLM 5.3 | 40 | 160 | 80 | 0 | 0 | 0 | −62.5 to −30.0 | 2/256 |
| GPT-6.2 Astra | 40 | 160 | 80 | 0 | 0 | 0 | −62.5 to −30.0 | 2/256 |
| Both questions, fitted | 29 | 140 | 60 | 2 | 8 | 1 | −32.5 to −2.5 | 16/256 |
| Equal weights | 28 | 139 | 59 | 3 | 8 | 1 | −27.5 to −2.5 | 16/256 |
| Yes or no, fitted | 28 | 139 | 59 | 3 | 8 | 3 | −32.5 to +12.5 | 56/256 |
| Yes or no, cutoffs | 26 | 143 | 63 | 11 | 4 | 7 | −27.5 to +10.0 | 92/256 |
| Four choices, fitted | 24 | 135 | 55 | 7 | 9 | 0 | −20.0 to +12.5 | 176/256 |
| Yes or no | 23 | 137 | 57 | 11 | 5 | 8 | −30.0 to +25.0 | 256/256 |
| **Four choices, cutoffs** | 22 | 135 | 55 | 11 | 8 | 3 | Reference | Reference |
| Four choices | 18 | 127 | 47 | 11 | 13 | 0 | 0.0 to +25.0 | 64/256 |
| Original maximum | 0 | 81 | 1 | 3 | 40 | 0 | +35.6 to +72.5 | 2/256 |

The intervals subtract each row’s complete-story rate from the proposed rule’s rate in percentage points. We drew 50,000 paired samples of eight writing sessions, adjusting separately for eight local comparisons and three outside comparisons. “Exchange” counts how often swapping the readers’ results within whole sessions produced a gap at least this large in either direction. There are only 256 possible swaps. The fitted combination solved seven more stories, but 16/256 exceeds the [limit of 0.05](../../../training/quoted.md). We didn’t promote it or change the reader.

## Acting and imagining caused the most trouble for the proposed rule

Each cell counts complete stories out of ten, followed by individual answers right out of 40. These small groups describe the mistakes. They don’t isolate a cause.

| Reader | Speaker | Time | Performance | Possibility |
| --- | ---: | ---: | ---: | ---: |
| Claude Opus 5.5 | 10 (40) | 10 (40) | 10 (40) | 10 (40) |
| GLM 5.3 | 10 (40) | 10 (40) | 10 (40) | 10 (40) |
| GPT-6.2 Astra | 10 (40) | 10 (40) | 10 (40) | 10 (40) |
| Both questions, fitted | 7 (34) | 9 (38) | 6 (33) | 7 (35) |
| Equal weights | 7 (34) | 9 (38) | 5 (32) | 7 (35) |
| Yes or no, fitted | 6 (33) | 8 (37) | 6 (33) | 8 (36) |
| Yes or no, cutoffs | 6 (34) | 6 (36) | 7 (36) | 7 (37) |
| Four choices, fitted | 7 (35) | 9 (39) | 2 (27) | 6 (34) |
| Yes or no | 5 (33) | 6 (35) | 5 (32) | 7 (37) |
| **Four choices, cutoffs** | 7 (36) | 8 (38) | 4 (30) | 3 (31) |
| Four choices | 5 (32) | 9 (39) | 1 (26) | 3 (30) |
| Original maximum | 0 (20) | 0 (20) | 0 (21) | 0 (20) |

Eight AI sessions wrote the [fiction](../../../training/quoted_writers.md). The labels represent intended meanings, without human ratings. Socialite read each version alone. Each outside reader got four separate sessions, with 40 messages per session and no repeated story within a session. All 480 outside answers were valid on the first attempt. The readers had different prompts and compute budgets. The intervals assume the eight sessions are independent, even though related models may write alike. They hold the 60 calibration messages fixed.

[Replay on CPU](../../../training/README.md#keep-the-quotation-fixed) · [First answers](answers/) · [Every decision](readings.json) · [Differences and omissions](comparison.json)
