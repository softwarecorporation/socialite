# Whose reaction is it?

Socialite’s `writer` command picked the intended feeling in **242 of 256** new fictional messages. The original classifier picked it in 142. Most of the improvement came from asking about the writer directly: the question alone got **247** right. The trained correction fixed four answers and spoiled nine.

For 64 situations, the writer and another person trade reactions. A pair counts only when the reader gets both versions right. The other 128 messages stand alone. Each reader must choose one of eight labels, including neutral. [Try the pairs](https://socialite.tsc.hk/#writer) or [read the messages](../../../data/affect/focus.tsv).

## The question alone solved five more pairs

| Reader or setting | Messages / 256 | Pairs / 64 | Singles / 128 |
| --- | ---: | ---: | ---: |
| Claude Haiku 5.5, Claude Opus 5.5, GPT-6.2 Astra and Kimi K3.1 Pro, each | 256 | 64 | 128 |
| GLM 5.3 | 255 | 63 | 128 |
| GPT-6 Luna | 254 | 62 | 128 |
| Writer question alone | 247 | 58 | 125 |
| Socialite `writer` | 242 | 53 | 125 |
| Calibrated writer question | 241 | 55 | 122 |
| Correction using the internal state alone | 241 | 53 | 124 |
| Correction using the answer scores alone | 240 | 53 | 123 |
| Earlier Qwen question, balanced | 218 | 37 | 118 |
| Earlier question and classifier, balanced | 200 | 21 | 117 |
| Earlier Qwen question | 198 | 23 | 112 |
| Original classifier, balanced | 191 | 15 | 114 |
| VvG-1, balanced | 177 | 15 | 100 |
| Pipecat Tone | 167 | 16 | 91 |
| VvG-1 | 160 | 18 | 81 |
| Original classifier | 142 | 10 | 82 |

The [complete report](comparison.json) includes all 33 settings, every choice, confusion matrices, results by writer and paired intervals. The seven [Hugging Face classifiers](../../../references.MD#what-emotions-do-readers-hear-in-a-comment) normally support multiple labels. Here each takes its best of eight. The balanced versions adjust their scores on a different set of human comments. VvG-1 was the highest-scoring specialist on this writing, both before and after adjustment.

The new reader gained 39.06 percentage points over the original classifier. The simultaneous 95% interval was +33.59 to +47.27 points. Against the untrained question the gap was −1.95 points (−5.47 to +1.95). Against the correction using scores alone it was +0.78 (0 to +2.34). **Neither comparison establishes a benefit from the new weights.** We chose the joint correction before collecting this set and didn't switch to the best result afterwards.

## Four identical answers don't give four independent confirmations

Eight separate GPT-6.3 Astra sessions wrote the messages. Four more checked the intended readings before the comparison. The writing isn't a sample of everyday conversation. Related models may recognize the style. The paired intervals resample the eight writing sessions 10,000 times. That leaves little information about the tails.

Each outside route got two [anonymous batches](answers/) in separate sessions, one side of each pair at a time. Four routes returned the same 256 choices. These are requested model IDs, not independently verified checkpoints. Haiku's second reply included a trailing closing tag after the answers. We removed only that tag. MiMo's provider filtered the first batch. It has no score. Local readers saw one message at a time. No outside answer supplied a training target.

The [fit](fit.json) uses 128 human training comments per label. The writer question provides eight answer scores and 4,096 values from block 26 of the same 4-bit decoder. A single linear classifier combines them. Its extra 32,840 parameters don't change the decoder or add a second model download. On [2,312 development comments](development.json) `writer` got 1,394 right, the question alone 1,371 and the original classifier 1,965. The [method](../../../training/focus.md) gives each label equal weight for the development decision. That favors rare feelings over the more frequent neutral label.

## The original classifier did better on human comments

We took both answers from the same `writer` command back to the [2,346 GoEmotions test comments](test.json) used in the earlier eight-choice comparison. The result reversed. Of 1,606 comments labeled neutral, `writer` named a feeling in **746**. The original classifier did so in **100**. The difference on neutral comments alone accounts for more than the entire 622-answer gap.

| Reader | Correct / 2,346 | Accuracy | Mean recall across labels | False feelings / 1,606 |
| --- | ---: | ---: | ---: | ---: |
| Cirimus UltraBERT | 2,044 | 87.13% | 76.14% | 122 |
| VvG-1 | 2,019 | 86.06% | 78.07% | 164 |
| Original classifier | 2,001 | 85.29% | 68.10% | 100 |
| Writer question alone | 1,387 | 59.12% | 61.12% | 692 |
| Socialite `writer` | 1,379 | 58.78% | 67.18% | 746 |

The two writer outputs agreed on 1,760 comments. **Both were wrong on 569 of those.** Agreement alone would not make these readings safe to store as facts. A [separate attempt to combine the two readings](transfer.json) failed on development comments and did not enter the test. We had already seen the earlier readers' test results, so this is a transfer check, not another blind test. No human comments went to outside language models.

## Withholding uncertain answers still missed the target

We [learned a cutoff per label](../../../training/caution.md) from 2,312 development comments. For each new message we kept the writer's first choice only when it was the sole remaining option. The raters’ answer remained among the options for 90.96% of human comments, but each comment still had 2.99 options on average. **That 90.96% measures inclusion, not accuracy.**

| Writing | Answered | Correct among answers | Correct among all inputs | False feelings on neutral inputs |
| --- | ---: | ---: | ---: | ---: |
| Human comments | 539 of 2,346 | 440 of 539 (81.63%) | 18.76% | 80 of 1,606 |
| Fictional messages | 180 of 256 | 178 of 180 (98.89%) | 69.53% | 2 of 32 |

As a control, we let each reader take its most decisive answers up to the same count. The original classifier got **530 of 539** human comments right. The writer question alone got all 180 fictional messages right. This control needs the whole batch to set its limit. It cannot decide when to answer a single incoming message. The [12-reader comparison](caution.json) gives no reason to add this rule to `writer`.

## The new reader caught 61 of 64 indirect feelings

We went back to the [earlier messages](../#one-feeling-from-eight-choices) after choosing the new reader. It got all 64 direct statements, 61 indirect clues, 62 contrasts and 59 casual remarks right. The original got 62, 21, 46 and 41. The six outside readers got 249 to 254 messages right overall. On this familiar test the trained correction fixed seven of the question's answers and spoiled four. The simultaneous 95% interval for the change was −2.73 to +5.08 points. [See every choice and paired comparison](averaging.json).

| Method | Human comments / 2,346 | Earlier fiction / 256 | Newer fiction / 256 |
| --- | ---: | ---: | ---: |
| Original classifier | 2,001 | 170 | 142 |
| Writer question | 1,387 | 243 | 247 |
| Trained correction | 1,379 | 246 | 242 |
| Average of original and question | 1,941 | 215 | 228 |
| Average after calibration | 1,953 | 211 | 221 |
| Switch by distance | 1,963 | 190 | 162 |
| Switch by length | 1,989 | 186 | 181 |

We [calibrated each reading](../../../training/averaging.md) using separate human comments. That recovered 12 human answers at the expense of four and seven fictional answers. The lowest accuracy across the three sets fell from 82.74% to 82.42%.

We also tried [switching to the question](../../../training/nearness.md) for messages unlike the training comments. The distance rule switched only 26 of the 256 newer messages. It did worse on average than switching for messages longer than 25 words. [Neither rule](nearness.json) came close to always asking the question on fiction. These are comparisons on reused tests. They do not establish which reading to trust on new writing.

## Even a perfect switch missed six messages

The original classifier and the writer question **both missed six of the same 256 newer messages**. A switch that knew the answer key could get at most 250 right. All six outside readers got at least 254. On the earlier fiction, the same limit was 245, one below the trained correction. A reader needs to be able to give a third answer to close either gap.

Take [the election pair](../../../data/affect/focus.tsv#L247-L255). All 38 votes went to the same skater. In one version, “I was stunned when Rhys read out the count.” In the other, “Rhys was stunned when I read out the count.” The original classifier, the question and the trained writer all chose surprise both times. Only the first version says the writer was surprised. The second leaves the writer's reaction unstated.

We [trained a switch](../../../training/assignment.md) on the 766 development comments where only one of the two answers matched the raters. The original classifier won 680 of those disagreements. The question won 86. The switch used the strength of each answer and which pronouns appeared in the message. On five held-out folds it fixed five answers and spoiled three, with 120 false feelings instead of 123. Mean recall rose from 68.08% to 68.15%.

| Rule | Development / 2,312 | Human comments / 2,346 | Earlier fiction / 256 | Newer fiction / 256 | Both sides / 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original classifier | 1,965 | 2,001 | 170 | 142 | 10 |
| Writer question | 1,371 | 1,387 | 243 | 247 | 58 |
| Trained writer correction | 1,394 | 1,379 | 246 | 242 | 53 |
| Average of original and question | 1,904 | 1,941 | 215 | 228 | 52 |
| Keep neutral when it wins | 1,880 | 1,924 | 175 | 171 | 36 |
| Keep neutral at 0.5 | 1,797 | 1,854 | 175 | 180 | 38 |
| Keep neutral at the packaged cutoff | 1,791 | 1,835 | 177 | 183 | 39 |
| Switch by pronouns alone | 1,965 | 2,001 | 170 | 142 | 10 |
| Switch by scores alone | 1,966 | 2,001 | 174 | 152 | 16 |
| Switch by scores and pronouns | 1,967 | 2,000 | 179 | 163 | 22 |

The packaged cutoff used the full development set. The last three columns reuse earlier fiction, including the 64 pairs within the newer messages. The joint switch missed 71 feelings on each fictional set by saying neutral. It solved only 22 pairs against the required 53. We rejected it and kept both commands unchanged.

The [replay](../../../training/README.md#check-the-writers-own-reaction) produced the same report twice. Our `assignment.json` SHA-256 was `701b173e1eef57f6217ad99620ae588b5da56781a63bbfea3b8b99d478d89b86`. Last digits of fitted coefficients can vary across numerical libraries. Compare the decisions above if the bytes differ.

## When the feeling was hidden, the average fell behind

People described an event associated with a feeling. We used the [crowd-enVENT release](../../../references.MD#a-writer-and-a-reader-can-disagree) with emotion words masked. We chose the average of the original classifier and the writer question [before this test](../../../training/accounts.md). It got **142 of 336** right, 44 fewer than the question alone. The simultaneous 95% interval for that difference was −18.75 to −7.44 percentage points. We rejected the average.

| Reader | Correct / 336 | Accuracy | Correct on shared 330 | Feelings on 48 neutral accounts |
| --- | ---: | ---: | ---: | ---: |
| Socialite `writer` | 190 | 56.55% | 187 | 22 |
| Writer question alone | 186 | 55.36% | 182 | 12 |
| Average | 142 | 42.26% | 139 | 8 |
| Calibrated average | 138 | 41.07% | 135 | 8 |
| Original classifier | 102 | 30.36% | 102 | 8 |
| Pipecat Tone | 95 | 28.27% | 95 | 14 |

There were 48 accounts each for anger, disgust, fear, joy, sadness, surprise and no emotion. Readers could still choose amusement. Tone rejected six long accounts, including one neutral account. We counted rejections as misses and also scored everyone on the same 330 inputs.

The trained correction recognized 21 surprises versus five for the question alone, and 12 instances of anger versus 28. We didn't set out to compare those two directly here. **The four extra matches are descriptive**, not evidence that the correction wins on new writing. The [counts, confusion matrices and intervals](accounts.json) apply to this balanced sample. They don't account for repeated writers, whose identities we don't know. We kept individual texts and answers local.

[Repeat the comparison](../../../training/README.md#check-the-writers-own-reaction). This choice cannot tell whether a person expressed more than one feeling, wanted something, needed it or agreed to an action.
