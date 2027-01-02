# Does the change inside the model tell us who feels it?

The [practical notes](roles.md) ask which of five feelings belong to the writer. Keeping the same words, we already read each question twice with the answer choices in reverse order. Changing the order can change the decision. Can we learn from that change before the decoder picks a letter?

This is a second, exploratory study on the same 160 notes. We chose the method **after reviewing the new writing** and during inference, before inspecting any scores or outside predictions on that writing. Both studies share the writing and answers. This is not a second independent test. Freeze this protocol and scoring code before opening the results. No change to either question, the first study or the local command.

## Fit on the same earlier 220 messages

Use only the [60 calibration messages](../data/affect/sharing_calibration.tsv) and [160 earlier messages](../data/affect/sharing.tsv). No outside predictions, human comments, practical notes, pairs from the first mixed-feelings test or four-version stories enter the fit. Use the 9B model’s existing normalized 4,096 coordinates at the last prompt token of layer 26, before scoring the next token. Keep the same 1,100 label decisions, five per training message. The two questions each use both answer orders. Verify every cached answer score against its original record.

Use these features for each group:

* **Margins:** the binary margin and pooled four-choice margin from the earlier study. Give each its own column.
* **Difference:** subtract the state for reversed choices from the state for the original choices, separately for each question. This keeps information that changed with the order. It need not have changed because of the text.
* **Mean:** average the same two states instead, again separately for each question.

Subtract each group’s training mean from each feature. Divide each block by the square root of its mean training squared length across all groups. The two margins are separate blocks. Each question’s difference and each question’s mean are separate blocks. Keep these statistics fixed on the test. Never center a test pair together.

The candidate uses **margins and differences**. Use identical training for margins only, differences only, and margins with means instead of differences. Fit least squares with a unit penalty on the squared length of the slopes. Fit an unpenalized intercept per group by subtracting the group’s training rate from the zero or one target and adding it back at prediction. Use float64 for the solve. Require a score strictly above 0.5. Scores are not probabilities. All four rules take 20 readings per message. They change no decoder weights.

## Keep the comparisons paired

Score all five decisions per message and both messages per pair. Include the 11 earlier local rules and all complete outside packets from the [practical notes](roles.md), without sending any new questions. Keep the same invalid-answer rules, eight writing sessions, 50,000 paired draws, seed 1776 and session omissions. Adjust two-sided 95% intervals across the 14 local comparisons and separately across the three outside comparisons. Neither adjustment covers earlier experiments or the separate primary study.

Require a positive adjusted lower bound on the macro F1 difference, a positive gap after each omission and more complete pairs to count a lead. Credit the change of state only for leads over both margins alone and margins with means. To justify a new independent test require those two leads and leads over the original maximum, the packaged binary question and the full earlier logistic fit. Against the binary question also require more exact messages, no loss of micro F1 or correctly identified shared changes and no increase in either extra or missed labels. Report all settings. A strong control cannot replace the chosen candidate.
