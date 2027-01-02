# Whose words are in the message?

A volunteer at an observatory needs a red torch to read a checklist without spoiling visitors’ night vision. The note includes “I could dance all the way home.” Is that how the volunteer feels?

In [one version](../../../data/affect/stance.tsv) it’s a memory of the first night and the novelty has worn off. In another, the volunteer sends those words to a partner at closing time. The new local rule correctly said **no** to the memory and **yes** to the current message. Then we changed what Mara did. Instead of laying spare batteries on the desk, she beamed with delight. The rule still rejected the memory, but it now missed the volunteer’s joy in the current message.

## The reader made no false claims but missed 30 reactions

We trained on the 320 messages from the [ordinary](../holder/) and [quoted](../quoted/) tests. We asked the fit to change its answer when the writer’s reaction changed and keep it steady when only the companion’s reaction changed. Each new message stood alone. The [plan](../../../training/stance.md) fixed the method before eight new writing sessions supplied the stories. The local model’s decisions were saved before the outside readers answered.

The proposed rule correctly rejected **all 80** messages where the writer didn’t express the named feeling. It caught **31 of 40** when the writer alone felt it and **19 of 40** when both people did. On all four versions together it solved **19 of 40** stories. Adding the two question scores without training solved 22. Each outside reader solved all 40. We kept `writer --multiple` unchanged.

Each reader knew which feeling to check. “Changes” counts pairs that correctly switch from no to yes when the same words take on a new meaning. “Flips” counts answers that change when only the companion’s reaction changes. “Extra” counts false attributions when the companion alone reacts. “Missed” counts misses when both react. These counts overlap.

| Reader | Stories /40 | Answers /160 | Changes /80 | Flips /80 | Extra /40 | Missed /40 | Adjusted 95% interval | Exchange |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5.5 | 40 | 160 | 80 | 0 | 0 | 0 | −70.0 to −35.0 | 2/256 |
| GLM 5.3 | 40 | 160 | 80 | 0 | 0 | 0 | −70.0 to −35.0 | 2/256 |
| GPT-6.2 Astra | 40 | 160 | 80 | 0 | 0 | 0 | −70.0 to −35.0 | 2/256 |
| Equal weights | 22 | 134 | 55 | 16 | 2 | 13 | −25.0 to 0.0 | 128/256 |
| Both questions, fitted | 21 | 134 | 55 | 20 | 0 | 15 | −22.5 to +10.0 | 192/256 |
| Paired, states only | 21 | 134 | 54 | 12 | 0 | 19 | −15.0 to 0.0 | 128/256 |
| Four choices, fitted | 20 | 131 | 51 | 19 | 5 | 14 | −15.0 to +10.0 | 256/256 |
| Paired, margins only | 19 | 134 | 54 | 18 | 0 | 19 | −15.0 to +12.5 | 256/256 |
| **Paired training** | 19 | 130 | 50 | 12 | 0 | 21 | Reference | Reference |
| Yes or no, fitted | 19 | 130 | 51 | 16 | 5 | 16 | −25.0 to +25.0 | 256/256 |
| Without pairs | 18 | 130 | 50 | 14 | 0 | 22 | −10.0 to +15.0 | 256/256 |
| Paired, ordinary stories only | 17 | 129 | 50 | 17 | 2 | 20 | 0.0 to +15.0 | 128/256 |
| Yes or no | 16 | 128 | 49 | 18 | 4 | 19 | −20.0 to +27.5 | 152/256 |
| Four choices | 16 | 124 | 44 | 24 | 6 | 12 | −12.5 to +30.0 | 144/256 |
| Yes or no, cutoffs | 15 | 127 | 48 | 21 | 5 | 19 | −17.5 to +32.5 | 112/256 |
| Four choices, cutoffs | 11 | 121 | 42 | 27 | 2 | 24 | 0.0 to +35.0 | 14/256 |
| Original maximum | 0 | 87 | 8 | 15 | 37 | 1 | +27.5 to +67.5 | 2/256 |

The intervals give the proposed rule’s complete-story rate minus each row’s rate in percentage points. We drew 50,000 paired samples of eight writing sessions and adjusted for 13 local and three outside comparisons separately. “Exchange” counts how many of the 256 ways to swap readers within whole sessions gave at least as large an absolute gap. The comparison cleared the [lead criteria](../../../training/stance.md) against the original maximum. It didn’t clear them against yes or no, the earlier fitted combination or four choices with cutoffs.

Without pairing, the same model solved 18 stories and got the same 130 answers right. Dropping the internal states kept the count at 19 stories. Using only the ordinary training stories gave 17. **We couldn’t show that pairing, using internal states or adding the earlier quotations helped.**

## The writer sometimes wrote a line for someone else

“Speaker” covers words copied from a third person. “Time” includes old feelings that no longer apply. “Performance” includes writing for a fictional character. “Possibility” covers messages drafted for something that never happened. Each cell gives complete stories out of ten, then answers right out of 40. These are small groups, not independent tests of cause.

| Reader | Speaker | Time | Performance | Possibility |
| --- | ---: | ---: | ---: | ---: |
| Claude Opus 5.5 | 10 (40) | 10 (40) | 10 (40) | 10 (40) |
| GLM 5.3 | 10 (40) | 10 (40) | 10 (40) | 10 (40) |
| GPT-6.2 Astra | 10 (40) | 10 (40) | 10 (40) | 10 (40) |
| Equal weights | 5 (33) | 3 (30) | 7 (34) | 7 (37) |
| Both questions, fitted | 5 (34) | 3 (29) | 6 (34) | 7 (37) |
| Paired, states only | 6 (35) | 3 (31) | 4 (30) | 8 (38) |
| Four choices, fitted | 5 (35) | 3 (28) | 6 (35) | 6 (33) |
| Paired, margins only | 5 (35) | 3 (30) | 4 (32) | 7 (37) |
| **Paired training** | 6 (34) | 3 (31) | 2 (28) | 8 (37) |
| Yes or no, fitted | 4 (32) | 3 (29) | 5 (32) | 7 (37) |
| Without pairs | 5 (34) | 3 (30) | 3 (30) | 7 (36) |
| Paired, ordinary stories only | 5 (34) | 2 (29) | 4 (31) | 6 (35) |
| Yes or no | 3 (32) | 3 (29) | 5 (32) | 5 (35) |
| Four choices | 3 (31) | 4 (29) | 4 (32) | 5 (32) |
| Yes or no, cutoffs | 4 (33) | 3 (29) | 4 (31) | 4 (34) |
| Four choices, cutoffs | 4 (32) | 1 (25) | 2 (31) | 4 (33) |
| Original maximum | 0 (20) | 0 (20) | 0 (25) | 0 (22) |

The [writing schedule](../../../training/stance_writers.md) supplies the intended answers. The stories are edited AI fiction without independent human labels. The same writing model supplied all eight sessions, so their errors may be related. These intervals hold training fixed and don’t account for earlier attempts. The wish or requirement in each opening provides context. This test doesn’t score whether the reader can identify it.

Socialite read one message at a time, using four questions per message for the proposed rule, two for yes or no and one classifier reading for the original maximum. Each outside model read four separate packets, each with one version of each story in shuffled order. All 480 outside answers were valid on the first submission. The models had different prompts and inference budgets. Only new fictional messages went to outside readers.

[Replay the scores](../../../training/README.md#train-on-ordinary-and-quoted-stories) · [First answers](answers/) · [Fitted decisions](decisions.json) · [All decisions](readings.json) · [Intervals and omissions](comparison.json)
