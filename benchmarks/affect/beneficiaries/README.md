# Whose needs did the speaker describe?

**Socialite missed every case where the speaker argued for someone else** in the main comparison. We tested `signals` on 192 messages in 148 negotiations written by people role-playing a camping trip. We counted both wishes and requirements. A request for supplies can describe what the speaker wants to get, even when somebody else needs the supplies. The two questions can have different answers.

We compared the role in the [CaSiNo annotation](../../../training/beneficiaries.md) with the person Socialite named in its answer. The earlier message was available for 180 turns. On the other 12, both conditions used the same reading. Adding context gained one match and lost 30. The mean of the two groups' match rates fell from **42.71% to 27.60%**, a change of −15.10 percentage points. The paired 95% interval was −20.00 to −10.45 points, resampling whole negotiations.

| Input | Argument for | Speaker | Someone else | Both | Neither | Abstained | Rejected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| With context | Speaker | 53 | 0 | 0 | 7 | 31 | 5 |
| With context | Someone else | 51 | 0 | 0 | 4 | 31 | 10 |
| Message alone | Speaker | 82 | 0 | 0 | 8 | 5 | 1 |
| Message alone | Someone else | 68 | 0 | 1 | 15 | 9 | 3 |

Each row contains 96 messages. Only one matching role earns credit. An abstention means the reader couldn't produce a valid, traceable answer. A rejected input failed a length or control-marker check. Both count as misses. With context, the reader rejected 15 inputs and abstained on 62 others. Even on the remaining 115 it never named someone else as the sole beneficiary.

## Counting only requirements changed one of the other-person answers

Ignoring wishes reduced matches from 53 to 35 with context and from 82 to 56 without it. On one message alone, the reader named both roles when counting wishes and requirements together. Counting only requirements left the correct other person. No other answer matched that role in either condition.

| Input | Argument for | Speaker | Someone else | Both | Neither | Abstained | Rejected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| With context | Speaker | 35 | 0 | 0 | 25 | 31 | 5 |
| With context | Someone else | 27 | 0 | 0 | 28 | 31 | 10 |
| Message alone | Speaker | 55 | 0 | 0 | 35 | 5 | 1 |
| Message alone | Someone else | 43 | 1 | 0 | 40 | 9 | 3 |

## A second question filled the gaps but often picked the wrong person

We [asked only about the role](../../../training/second_look.md) when the original answer failed the evidence checks. The narrower question got all nine missing roles right on earlier fictional exchanges. On the 62 negotiations without a usable answer, it got **31 right**, the same number as guessing “speaker” every time. The question without a trained correction got 35.

Of the 31 missing answers about someone else, the trained reader gave 26 to the speaker, matched three and picked neither person twice. We left all 15 rejected inputs alone. The [aggregate results](../presence/second-look.json) count roles only. The second question can’t recover a quote, identify the other person by name or establish what they need. We kept the original abstentions.

The labels describe negotiating strategies. They don't tell us whether the speaker actually needed anything or whether every claim in a message was correct. We used no participant profiles, sent no messages to outside readers and kept individual answers private. See the [aggregate counts](comparison.json), [source and license](../../../references.MD#who-is-the-speaker-negotiating-for) and [replay instructions](../../../training/README.md#check-whom-a-request-is-for).
