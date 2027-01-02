# Can a reader learn when to doubt its first impression?

Marta turned down the balcony seat. One report says she had to sit near an exit. Another says she picked the aisle because she hates heights. Both describe the same action. Only the second gives us her own view of the balcony. A reader can get the action right and still invent a preference.

On [the first 48 situations](../benchmarks/affect/preferences/), the four-way evidence check guessed 15 times and missed four supported views. On [the next 48](../benchmarks/affect/current/), it guessed six times and missed five. These two panels are now **development**. They came from the same kinds of writing assignments. Don't infer how often a real person would correct this reader.

## Keep the direction separate

Ask the same local 9B model the [six evidence and direction questions](basis.md) and the [two questions with a reminder](opinion.md). Use the original saved scores, never another model's replies. Keep the direction decision from the six-question reader exactly. If its two directions tie, return unclear. Train only a binary decision about whether the passage supports a current view. There are three groups of inputs:

1. **Source.** Restore the meaning of each of the four answers to the source question in each of the four orders. Average the scores by meaning, then center within the row. Add the stronger of the two supported scores minus the stronger of the other two. This last difference alone determines the old decision to answer.
2. **Direction.** In each of two orders subtract the score for avoidance from the score for a wish, after restoring meaning. Use the absolute mean difference and half the absolute difference between the two readings. These represent strength and sensitivity to order. Neither tells the classifier whether the model favors a wish or an aversion.
3. **Reminder.** Restore the answers for the two opposite questions about the preference. Average each score by meaning. Subtract the score for unknown from the higher of wish and aversion. Also take the absolute difference between wish and aversion. Do this separately for letter and word scores. Don't treat answering no as evidence of the opposite preference.

The candidate uses all three groups. Compare it with the original six questions, the direct question, the original trained reader, the reminder's first letter answer and its averaged word answer. Fit the same binary decision on the source difference alone, the five source features, source and direction, source and reminder, and direction and reminder. For one additional control, shuffle the direction and reminder groups together across training passages before fitting, keeping the source group and labels matched. Apply that control to unshuffled evaluation rows.

## Transfer between writing panels

Use each 144-passage panel to fit on all eight sessions, then predict the other panel. Reverse the roles once. Never train on a row, another version of the same situation or writing from the same session as a prediction. Check the two panels for identical passages before fitting. Use NumPy's default generator seeded at 1776 for the first panel and 1777 for the second. The [same softmax fit](scene.py) standardizes within training only, gives each group equal scale, uses penalty one on weights and intercepts and requires every absolute derivative to be at most 0.0001. Include each open passage twice for both normalization and fitting, so supplying an answer is no more frequent than withholding it. A tie means unclear.

## Require progress on both panels

Report the original measures separately per panel, including all confusion counts, the six types of task and eight whole-session subtotals. Compare the complete-situation counts with each alternative separately on each panel using the 50,000 paired whole-session resamples, seed 1776 and simultaneous intervals across the eleven alternatives. Report how the difference changes with each session left out. These intervals condition on one training panel. They don't allow us to treat the two directions as independent replications.

Require more complete situations and at least as many individual answers correct as the original evidence procedure on **each** panel, with no more invented preferences or reversals. Require at least 76 complete situations in total, 260 decisions correct, at most twelve guesses and no more than two reversals. Reject the candidate if another method matches or beats it on all four totals. Credit an added group only if the candidate's adjusted lower bound for complete situations is positive on both panels against the fit missing that group. A pass justifies a fresh evaluation with the method fixed first. It doesn't authorize using an inferred wish as a need or changing a memory.
