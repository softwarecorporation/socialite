# What does a short answer tell us about the speaker?

“The early ferry.” That could be the boat someone prefers, the only one that will get them to rehearsal, or the title of a play. The packaged `signals` returned an empty list for all three. None of those examples counts toward the score.

The question here is narrower than extracting an interpretation and supporting quote. Does the **speaker of the reply** express a current feeling, a wish or a requirement? Return `unclear` if no single kind is established. A reply about somebody else, a denial and a line spoken in character don't establish the speaker's own state. A wish needn't be a need. A person can have both, so this question isn't suitable for full notes. No result can authorize an action or a memory entry.

## Use the reply and the previous turn separately

Take every row of the [later](../data/affect/dev.tsv) and [earlier](../data/signals/dev.tsv) development sets with a nonempty previous turn and a reply of at most six whitespace-separated words. No filtering by answer, wording, earlier success or reference label. We know these two sets. All 39 replies have at most one current kind for the speaker. Others' reactions don't count toward this question. Keep every repeated reply together and report both panels separately.

[Schlangen and Lascarides](https://aclanthology.org/W03-2106/) describe how a fragment can name a participant without saying what role that participant plays. We ask the reader to recover the missing relation from the exchange. [DistilRoBERTa on DailyDialog](https://huggingface.co/Aro231/emotion-in-dialogue) treats the previous turns and the target as separate segments. Its [published comparison](https://github.com/dioarooj/emotion-in-dialogue#results) found almost no change in six-emotion macro F1 after adding context. We check what each turn actually contributes. We use no data or weights from either source.

Use the same frozen four-bit Qwen3.5-9B throughout. Give the current example alone, with speaker labels and four possible answers. Compare:

* **Complete the reply.** Ask the model to fill in omitted words from the preceding turn only where the reply accepts them. Don't generate a new quote. This is the only candidate.
* **Direct.** Keep the speaker labels, data, definitions, answer choices and decoding. Ask what the reply establishes without the instruction to fill in omitted words.
* **Reply only** and **previous turn only.** Omit one side at a time from the candidate. The missing input is an empty string. Every occurrence of the same visible words must give the same scores in this control. The earlier line alone can reveal what the question is about without telling us what the speaker actually said.

Ask in all four cyclic orders, once per order. Score the four next letters, undo each rotation and average the logits. A tie for highest mean leaves the claim open. Report all single orders for the candidate. Compare with the original `signals` projected onto the speaker's three kinds and the [earlier presence questions](presence.md), both raw and trained on 640 other exchanges. For the latter use the joint hidden-state and answer fit recorded as `both`. Count every extraneous kind, including a second answer. Count an abstention as a failed reading even when no signal was due. Do not penalize any method here for omitting a quote, target, basis or interpretation.

## Decide whether to collect new writing

Count exact replies, pairs with both right, and pairs where the right **speaker** answer changes, including changes to or from no claim. Report missed and extra kinds separately. A wrong positive costs one of each when a different kind was intended. Count mistaken needs and other people's feelings assigned to the speaker. Show every prediction, including those on the earlier controls.

Require at least 33 correct readings out of 39, more correct replies and more complete changing pairs than `signals`, no additional invented claims or false requirements, and no drop in the number of correct wishes, requirements or feelings. Require no loss in correct replies on either panel against `signals`. Require more correct replies overall than either missing-turn control and at least as many correct replies and complete changing pairs as the direct and two presence controls. An improvement over `signals` alone doesn't establish that filling in the words helped. If any check fails, stop at development. A pass permits one test on new writing, never a change to `signals`.

For a fresh test, freeze the method, controls and scoring first. Include both identical replies to different questions and different replies to exactly the same question. Include explicit rejection and questions that mention multiple alternatives. Test both members separately. Keep each writing session together when resampling. A gain on short, fictional replies would not establish usefulness on long notes or naturally occurring conversation.
