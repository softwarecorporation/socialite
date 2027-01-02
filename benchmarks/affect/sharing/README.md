# Who can’t stop smiling?

“My sister can't stop smiling at the little fox we stamped on the spine of her first book. I'm wrapping up her copies now.”

The writer tells us about the sister’s joy. Add **“Neither can I.”** Now both are smiling. The original classifier and `writer --multiple` gave the writer joy both times. Giving the reader four choices and applying cutoffs learned on separate examples got both versions right.

On [80 new pairs](../../../data/affect/sharing.tsv), four choices with cutoffs got **53 pairs** exactly right. Yes or no got 42. The original classifier got eight. All eleven outside readers got more than 53. [Compare their answers](https://socialite.tsc.hk/#sharing).

## Four choices missed fewer feelings but added one more

For each of five groups, the 9B reader chose among the writer alone, another person alone, both and neither. We combined the scores of the two answers that included the writer. We set a cutoff for each group using [60 separate messages](../../../data/affect/sharing_calibration.tsv). We did the same for yes or no, and kept both questions without cutoffs as controls. Each question took two readings per group, ten per message. The original classifier took one reading total.

| What changed | Pairs | Yes or no caught the change | Four choices with cutoffs caught it | Yes or no got the whole pair | Four choices with cutoffs got the whole pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| The writer shares the other person’s feeling | 40 | 26 | 30 | 23 | 26 |
| The feeling moves to the writer | 20 | 12 | 16 | 8 | 15 |
| The writer starts to express it | 20 | 16 | 14 | 11 | 12 |

In the café example, the writer is proud of the menu. “His stomach’s in knots” becomes “My stomach’s in knots.” Both questions kept joy and added fear only in the second version. The original classifier added fear in both. We picked the book and café examples before running the readers.

In the 40 messages where both people felt the same thing, **“both” was the strongest individual answer just 23 times**. The model picked the writer alone 12 times and the other person alone four times. One answer tied. Getting the writer right doesn’t mean the model understood both people.

## We kept the four-choice reader experimental

Compared with `writer --multiple`, the new rule missed 15 fewer labels and added one more unsupported label. It missed an unchanged feeling twice instead of ten times. Micro F1 rose from 84.87 to 90.00. The difference in macro F1 stayed positive when we left out each writing session in turn, but the adjusted interval included zero. **The evidence didn’t meet the [conditions for changing the reader](../../../training/sharing.md#count-both-mistakes-in-a-pair).** We also couldn’t separate the benefit of four choices from that of the cutoffs.

Macro F1 gives anger, fear, joy, sadness and surprise equal weight. An exact message requires every group right. A complete pair requires two exact messages. Extra and missed count labels. The last column gives the adjusted 95% interval for four choices with cutoffs minus each row, in macro F1 points.

| Reader | Macro F1 /100 | Exact /160 | Pairs /80 | Extra | Missed | Gap interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5.5 | 100.00 | 160 | 80 | 0 | 0 | −13.93 to −5.77 |
| DeepSeek V4.1 Flash | 100.00 | 160 | 80 | 0 | 0 | −13.93 to −5.77 |
| GPT-6 Luna | 100.00 | 160 | 80 | 0 | 0 | −13.93 to −5.77 |
| GPT-6.2 Astra | 100.00 | 160 | 80 | 0 | 0 | −13.93 to −5.77 |
| Kimi K3.1 Pro | 100.00 | 160 | 80 | 0 | 0 | −13.93 to −5.77 |
| MiMo V2.6 Pro | 100.00 | 160 | 80 | 0 | 0 | −13.93 to −5.77 |
| Muse Wonder | 100.00 | 160 | 80 | 0 | 0 | −13.93 to −5.77 |
| Claude Haiku 5.5 | 99.69 | 159 | 79 | 1 | 0 | −13.88 to −5.63 |
| Gemini 4 Hydrogen | 99.68 | 159 | 79 | 0 | 1 | −13.93 to −5.00 |
| Grok 4.7 | 99.07 | 157 | 77 | 2 | 1 | −13.91 to −3.02 |
| Local 9B, four choices with cutoffs | 89.98 | 128 | 53 | 16 | 16 | Reference |
| Local 9B, neither first | 88.96 | 123 | 50 | 30 | 8 | −3.99 to +4.95 |
| Local 9B, four choices | 88.02 | 120 | 46 | 38 | 5 | −2.23 to +5.03 |
| Local 9B, both orders with cutoffs | 87.74 | 125 | 50 | 12 | 24 | −2.37 to +8.85 |
| GLM 5.3 | 85.35 | 136 | 58 | 24 | 22 | −4.06 to +14.89 |
| Local 9B, both orders | 84.32 | 115 | 42 | 15 | 31 | −0.24 to +12.78 |
| Local 9B, writer first | 77.57 | 90 | 28 | 89 | 3 | +7.32 to +16.32 |
| Local 9B, maximum | 72.63 | 71 | 8 | 93 | 17 | +13.64 to +22.03 |
| Local 9B, combined scores | 71.33 | 67 | 9 | 101 | 17 | +14.85 to +22.80 |

Seven outside readers got every label right. Even GLM 5.3, which had a lower point estimate for macro F1, solved five more pairs. Gemini 4 Neon was unavailable. We kept Gemini 4 Hydrogen’s complete first packet when its session reached quota after saving the answers. No outside answers went into the fit.

## These are controlled changes to new fiction

Eight [writing sessions](../../../training/sharing_writers.md) supplied ten pairs and their intended answers each. GPT-6.3 Astra wrote A, C, F and H, and calibration sessions K and M. GPT-6.1 Sol wrote B, D, E and G, and calibration sessions J and L. We checked the messages for ambiguity and overlap before freezing them. Related families may recognize similar writing. Human comments pose a [different problem](../voices/#the-writer-question-missed-more-feelings-in-human-comments).

Each outside reader got one version per pair in each of two separate, shuffled sessions. Socialite saw one message at a time. The prompts, answer formats and computing budgets differed. We resampled all eight writing sessions together 50,000 times and adjusted separately for seven local and eleven outside comparisons. These intervals are rough with eight sessions and don’t include variation in the calibration sample.

[Reproduce the results](../../../training/README.md#change-who-feels-it) from the [answers](answers/), [individual decisions](readings.json) and [paired differences](comparison.json).
