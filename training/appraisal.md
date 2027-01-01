# Can a reader tell how an event affected the writer?

“They moved my last appointment.” A writer could be glad to make the train, worried about the fare, or just passing on the time. An event by itself rarely settles the answer. Compare the [writer question](focus.md) with a second question about the event's consequences for that person. Both see the same message. Neither gets a name, a history or a later reaction.

[Troiano, Oberländer and Klinger](https://doi.org/10.1162/coli_a_00461) distinguish event appraisals, including whether something was predictable and whether it helped the writer reach a goal, from judgments about feelings. They also found that a reader may disagree with the person who wrote the account. We use eight shorthand descriptions of an outcome. They aren't the authors' 21 appraisal dimensions. They carry no labels of their own and need not correspond to a particular feeling. A classifier learns that relationship from a different source.

## Train on comments only

Keep the [1,024 GoEmotions training comments](focus.md), one of eight labels each, 128 comments per label. Reproduce the original `writer` question and scores. Ask the same frozen four-bit Qwen3.5-9B about the effect on the writer in a second pass, using one message at a time and eight distinct one-token answers. Record the unit vector at block 26 and the eight answer logits in each pass. Keep every word in the message. Abort on any truncation, lost answer boundary, or nonfinite result.

Fit the same positive calibration slope and intercepts on the writer's eight name scores. Keep those starting logits fixed for all corrections. Standardize each feature group on the 1,024 training comments only and give each group the same total squared scale. Fit the [writer correction](focus.py) with the same sum of cross-entropies and unit penalty. Each pass contributes two groups, 4,096 coordinates and eight logits centered within a comment. Don't assume that an outcome code is an emotion. Only the writer question can supply a starting prediction.

1. Keep the unmodified question and the packaged writer as the two original controls. Reproduce the packaged answer on every training and development comment.
2. Repeat the writer features in place of the second pass. After rescaling, the doubled data admit the same predictions under the same penalty. Check this against the first fit.
3. Shuffle both outcome groups together across the training comments with seed 1776, never the labels or first reading. Use the correct outcome groups on development. This controls for the extra coefficients.
4. Keep the second question's answer scores but omit its hidden state. Test whether this smaller addition suffices.
5. **Candidate:** learn from both complete readings with the same examples, penalty and optimizer. Don't substitute any control.

## Look for gains before reserving new accounts

Use all 2,312 [development comments](choice_fusion.md), including neutral. Report accuracy, equal-weight mean recall, macro F1, neutral false reactions and the confusion matrix. To qualify, the candidate must improve both mean recall and macro F1 against `writer` and shuffled outcomes, improve correct answers against `writer`, and make no more false claims about neutral comments than `writer`. Compare with the original question and with the smaller addition. Don't claim that the hidden state helped if the smaller addition does just as well. If the candidate fails, don't open more accounts for it.

If it qualifies, freeze the fitted weights, prompts, evaluation and baselines before scoring. On the [masked writer exercise](accounts.md) keep the remaining eligible accounts with the same seven reference labels, excluding every normalized text in the earlier 336 or our training and development data. Keep all eight response options, including amusement. Publish the actual count and reject a remaining group of fewer than 40. Keep the same answer choices and same inputs for the classifier, `writer`, question, new reader and specialist controls. Resample accounts within label, 10,000 paired draws with seed 1776. Compare mean recall with simultaneous intervals across all gaps. Show group sizes, accuracy and how often the reader gives a feeling for a neutral account. Don't claim a lead unless the entire simultaneous interval is above zero. This is an unused subset of a known source, not a new population. Never train on these stories, send them to a provider or publish their text or decisions.

An answer to this question describes a possible feeling. It can't show whose wishes to act on, turn a wish into a requirement, or trigger a memory write. A pass on this task alone doesn't replace the existing commands.
