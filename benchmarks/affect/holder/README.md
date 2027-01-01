# Is the person at the microphone nervous?

“We go live from the county fair in a minute. I plug in the spare mic. Omar swallows hard and asks what to do if his mind goes blank.”

Omar sounds nervous. The writer just plugs in a microphone. Change that sentence to **“I’m rehearsing my intro for the tenth time and my voice is still shaking.”** Now both sound nervous. Changing what Omar does shouldn’t change the answer about the writer.

We tested [40 situations](../../../data/affect/holder.tsv) in four versions each. We named one feeling and asked whether the writer expressed it. **The new fit solved 32 of 40 situations. An existing four-choice rule solved 38.** GPT-6.2 Astra, Claude Opus 5.5 and GLM 5.3 solved all 40. We kept the fit out of the local command.

## What changed when only the other person reacted?

The original classifier gave the writer fear when only Omar sounded nervous. It also gave the writer surprise when Nora was astonished to see a seal in the pool and the writer just photographed it. The new fit and the four-choice rule with cutoffs got all four versions of both stories right. Across all 40 stories, the original classifier gave the writer someone else’s reaction 35 times. The fit did it five times and the four-choice rule with cutoffs did it once.

The latter rule made two mistakes, both in the same writing session:

* **C02, neither person expresses fear.** A ladder shifts under a pear tree. Rowan braces it. The writer keeps one hand on it. The reader assigned fear to the writer. The situation might be frightening, but the writer’s action alone didn’t meet our standard for expressing fear.
* **C03, only Ivo expresses joy.** Ivo is proud of the cherries. The writer puts the inspection sheet beside the crate. The reader gave the writer joy too.

## The two questions together lost to one question with separate cutoffs

“All four” requires the answers **no, no, yes, yes** when neither person, the other alone, the writer alone or both express the named feeling. “Right” counts individual answers. “Extra” counts errors when only the other person reacts. “Missed” counts errors when both react. “Flips” counts answers that change when only the other person’s reaction changes. These columns overlap.

| Reader | All four / 40 | Right / 160 | Extra / 40 | Missed / 40 | Flips / 80 | Fitted combination minus row, adjusted 95% interval in points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5.5 | 40 | 160 | 0 | 0 | 0 | −32.5 to −7.5 |
| GLM 5.3 | 40 | 160 | 0 | 0 | 0 | −32.5 to −7.5 |
| GPT-6.2 Astra | 40 | 160 | 0 | 0 | 0 | −32.5 to −7.5 |
| Four choices, cutoffs | 38 | 158 | 1 | 0 | 2 | −27.5 to −2.5 |
| Four choices, fitted | 34 | 154 | 3 | 1 | 6 | −15.0 to 0.0 |
| **Both questions, fitted** | **32** | **152** | **5** | **1** | **8** | Reference |
| Equal weights | 30 | 150 | 7 | 1 | 10 | 0.0 to +15.0 |
| Yes or no | 29 | 149 | 3 | 3 | 11 | −7.5 to +25.0 |
| Four choices | 29 | 148 | 7 | 0 | 10 | 0.0 to +17.5 |
| Yes or no, cutoffs | 28 | 146 | 7 | 3 | 10 | −10.0 to +30.0 |
| Yes or no, fitted | 23 | 137 | 12 | 3 | 11 | +7.5 to +37.5 |
| Local 9B, maximum | 4 | 121 | 35 | 1 | 33 | +50.0 to +90.0 |

All local rows use the same 9B model. The maximum takes one reading. Each question takes two readings with the answer order reversed. Both questions together take four. The [earlier cutoffs](../sharing/) set a separate threshold for each feeling. The [new fit](../../../training/holder.md) learns a common rule across feelings. Both used the same **60 separate calibration messages**. The 300 label decisions from those messages are correlated.

The proposed fit beat the original maximum, but its adjusted interval included a tie against each question alone. It made two more errors than yes or no when only the other person showed the feeling and one more than four choices when both did. It failed both conditions for a larger trial. The row with 38 complete stories was a control. Picking that row after seeing these results cannot establish that it matches an outside reader.

## What the test can tell us

Eight AI writing sessions each supplied five situations, one per feeling. We reviewed the cues and fixed the versions before prediction. We gave each outside reader four separate packets of 40 messages, one version per story in each packet. Socialite saw one message at a time. All 480 outside answers were valid on the first attempt. Context and computation differed between readers. These deliberately short stories have intended answers, not independent human ratings. Finding [all the feelings](../sharing/) is a different task.

We resampled whole writing sessions 50,000 times. The intervals compare complete-story rates, adjusting separately for eight local and three outside comparisons. They depend on just eight sessions and hold the calibration set fixed. See the [ordinary intervals and leave-one-session-out results](comparison.json), [first answers](answers/), [decisions](readings.json) and [CPU replay](../../../training/README.md#vary-the-two-reactions-independently).
