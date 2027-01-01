# Can one short answer carry four different meanings?

The [first test](meaning.md) gave a trained attribution rule 62 correct readings out of 72. In all ten errors, it either assigned a quotation to the writer incorrectly or missed the writer's own view. The three-choice question correctly distinguished feelings, wishes and needs on all 48 positive examples. But every sentence fragment in that set was a current view. A reader might learn to accept short answers without checking who gave them.

## Test on new fragments only

Freeze training, questions, comparisons and scoring before requesting new messages. Ask [twelve separate writing sessions](frames_writers.md) for two situations each. Use one short fragment in four different contexts per situation, including a negative. The fragment must be identical in all four notes. Vary the reason the negative doesn't count: someone else's reply, a view since withdrawn, a fictional line or a response planned for something that never happened. Each reason occurs six times. For the other versions the writer gives the line as a current reaction, a free choice or an indispensable condition. One situation per session also introduces a competing cue elsewhere. Review the writing for ambiguity before any predictions. The assignments are the answer key. They aren't judgments from people.

The reader gets one note and one marked span, never the related notes. The four answers are mutually exclusive for the marked span only. Converting the author's view into a fact about the world, finding unmarked text, interpreting multiple simultaneous signals and deciding whether to act are all outside the task.

## Fit once, then ask about one note at a time

Keep the earlier decoder, unmodified questions, layer 26, canonical tie breaks and both answer orders. Each hidden block is the mean of the two unit states at the answer position. Keep the two decisions separate:

1. Does the writer currently mean the marked line? Train on the 72 earlier notes. Give a current view the target 1 and everything else 0. For `joined`, use the state from the ownership question with the line hidden and the state from the four-way direct question with the line visible.
2. If yes, choose the largest of the three scores from the original question about what the speaker expresses, averaged in semantic order. Otherwise return `none`. No statistics from test notes, answer balancing across a packet or matching to other versions at inference.

Center each block on its training mean and divide by the root mean squared centered length on training rows. Concatenate. Fit ridge regression with a fixed intercept of 0.5 in these coordinates. Minimize the sum of squared errors over notes, plus one squared error on the predicted change per pair, plus the sum of squared slopes. Of the 36 training pairs, 24 change from zero to one and 12 stay at one. Fold centering and scale into the coefficients. Accept only above 0.5. This is a decision score, not a probability.

Keep the six earlier untrained controls: `direct`, `split`, `visible`, `forward`, `reverse` and `kind`. Refit the earlier `transfer` rule on the same 80 clauses about feelings only. Add four controls trained on the same 72 notes as `joined`:

* `masked` uses only the hidden-line state. `full` uses only the visible-line state.
* `margins` uses two scalar blocks instead of states. Use the mean yes score minus mean no, and the largest of the three mean direct scores for a current view minus the mean direct score for none.
* `unpaired` uses both states but omits the errors on changes within pairs.

`joined`, `margins` and `unpaired` each need six readings per note. `masked`, `full`, `transfer`, `visible` and `split` need four. `direct`, `kind`, `forward` and `reverse` need two. These are decoder passes, not measurements of time or energy. The proposed rule uses one local 9B decoder and a linear decision on its own states. It does not call an outside model.

We chose the two states after exploring 18 designs on the previous notes, holding out one set of six notes at a time. We tried margins, state means, differences and combinations with and without older clauses. Several variants tied. Those notes are now training material. This test is a new assessment of the selected design, not a validation of the whole selection process.

## Compare whole situations

Use GPT-6.2 Astra, Claude Opus 5.5 and GLM 5.3 as the three outside comparisons. Give each four separate shuffled packets, one version per situation per packet, with the same instructions and four choices as before. Use the first answer, count a missing, duplicate or invalid choice as wrong, and report any missing sessions. No other model's answers enter training. Local and outside systems see the same notes and answer choices but have different prompts, batch sizes and compute budgets.

The primary comparison is `joined` against `transfer` on the number of situations where **all four notes are right** out of 24. Compare the eleven other local rules with `joined` as one family, including `transfer`. Treat the three outside comparisons as another family. Use the [same exact resampling and sign exchanges](meaning.md), summing two situations within each of twelve writing sessions. Report the full and adjusted 95% intervals, each leave-one-session-out difference and the two-sided count out of 4,096 signed exchanges, including ties. Credit a lead only when the adjusted lower bound and every omitted-session difference exceed zero, the exchange count divided by 4,096 is at most 0.05 divided by the family size, and the total number of correct individual answers does not fall.

Also count correct answers per category, false claims, missed views, wrong kinds, invalid answers and situations with all three positive versions right. Report negative errors by frame. Require leads over `transfer`, `split` and `direct`, no more false claims or missed views than `transfer`, and at least as many correct answers in each positive category as `transfer` to advance to another application test. Claim an advantage from combining both views only for leads over `masked` and `full`; likewise for pairing against `unpaired` and states against `margins`. No rule becomes a default on the strength of this fictional exercise.
