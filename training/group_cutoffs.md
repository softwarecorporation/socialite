# Can a reader hear a broad feeling without naming the exact one?

In the [original comparison](../benchmarks/affect/#five-broader-feelings-on-a-different-source), Socialite ranked the five broader feelings first by mean average precision on BRIGHTER English, but second by macro F1. A reader can sort examples well and still say no too often. We already know those results. This follow-up asks whether a different decision rule travels better. It is a replay, not a new test.

## Choose five cutoffs on a different source

Keep the 28 scores of each of the eight frozen readers. Use the same [Google groups](brighter.py) for anger, fear, joy, sadness and surprise. Each group can pass independently. Compare three rules for every reader:

1. **Original:** let any member that clears its own GoEmotions cutoff trigger the group. Reproduce every original count before accepting a result.
2. **Grouped F1:** take the largest member score. Choose one cutoff per group to maximize F1 on the 5,414 GoEmotions development comments, after grouping the human labels the same way.
3. **Balanced:** use the same group scores and development labels. Maximize sensitivity plus specificity minus one (Youden's J). A missed positive and a false alarm have equal weight as *rates*, even if positives are rare. This is the only candidate.

For both new rules keep tied scores together. On equal objectives take the highest cutoff. Use the midpoint between the lowest included score and the next score below it, with zero below the final score. For J, include the option of predicting no positives. Don't use any BRIGHTER label, score distribution or outside answer to fit the cutoffs. Don't change the grouped ranking, fine labels or prompts. Fit all readers before loading any transfer predictions.

## Count both extra matches and extra mistakes

Use all 5,528 rows of the [same English test release](../references.MD#what-emotions-do-readers-hear-in-a-comment). Match the text, revisions, order and all score digests. Retain duplicates and conflicting votes. Report macro F1 first, then micro F1, exact sets, per-label F1 and counts. These are broad labels. The mapping includes approval under joy, for example.

Compare balanced Socialite with each of the seven equally adjusted specialists and both of its own controls. Use the [original paired bootstrap](affect.py) with 10,000 draws of the 2,762 normalized texts, seed 1776. Keep all copies and readers together. Report ordinary 95% intervals and simultaneous intervals with both tails divided by nine. Require a positive simultaneous lower endpoint against both local controls for a gain over those rules. Require the same against each specialist for a lead over that reader. Report costs in false calls and missed feelings even on a gain. No claim about new writing, the 28-label task, what a person actually felt, or permission to act follows from this replay.
