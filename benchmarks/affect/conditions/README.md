# A wish can survive a change in the rules

Celia wants to use a machine to fold 200 inserts. It takes eight minutes. Folding by hand takes thirty. With the courier due in twelve minutes, she needs the machine. With forty minutes to spare, she can choose. If dispatch promises her at least ten minutes and won't say how many more, we don't know. Her preference hasn't changed.

In [48 situations](../../../data/affect/conditions.tsv), we varied the practical constraint and the person's preference independently. Each situation has nine versions. We gave the local reader the person's name, goal and one possible action. It had to judge **both** what the person wanted and whether they needed to take that action. Each decision had three choices, including “the passage doesn't tell us.” This is a development exercise. It doesn't test whether `signals` can find the person and the goal without help.

## Better at wishes, too quick to call something essential

The [two-question fit](../../../training/conditions.md) got both decisions right **318 times out of 432**, up from 155 for the direct questions. But it called an option essential in **39** passages where the evidence didn't support that. In 27 the person had a working alternative. In 12 the question was still open. The direct questions made seven such errors.

| How the reader judged the constraint | Both right /432 | All three constraints right /144 | All nine versions right /48 | Requirements found /144 | False requirements /288 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ask if the option is essential | 155 | 5 | 0 | 30 | 7 |
| Ask if the goal is possible without it | 192 | 15 | 0 | 43 | 12 |
| Fit on words and adjacent pairs | 205 | 9 | 2 | 62 | 79 |
| Fit on the direct question | 313 | 56 | 9 | 96 | 40 |
| Fit on the question about going without | 318 | 55 | 13 | 103 | 41 |
| Fit on the scores of both questions | 299 | 45 | 8 | 90 | 50 |
| Shuffle the second reading during training | 305 | 52 | 9 | 94 | 45 |
| Fit on both complete readings | 318 | 56 | 12 | 101 | 39 |

Each triple keeps the preference fixed. All three versions have to get both decisions right. For the entire situation all three preferences have to pass. The final five rows share a separate fit for preference. It identified 141 of 144 wishes, all 144 aversions and 139 of 144 open cases. Asking directly found all the stated preferences but guessed on 96 of the 144 open cases. The fit missed three wishes and failed the [rule against extra errors](../../../training/conditions.md#keep-every-version-of-a-situation-together) on both fields.

Fitting both constraint questions fixed 192 complete readings and spoiled 29 compared with asking directly. That gain was 37.73 percentage points. It tied the fit on the question about going without: 12 fixes and 12 losses. The interval for the difference in that comparison ran from −3.94 to +3.94 points. The second question hasn't shown an advantage over the better single question.

Each of [eight writing sessions](../../../training/condition_writers.md) contributed 54 passages. We held out a whole session for each fit. The two-question fit solved 48, 42, 41, 43, 41, 35, 34 and 34 of those passages respectively. We resampled whole sessions together 50,000 times and adjusted 95% intervals for all seven comparisons. The sets used for training overlap and the authors share a model family. These intervals describe this exercise, not a population of people. [Check every decision](comparison.json) or [repeat the fits](../../../training/README.md#separate-a-wish-from-a-requirement).

## The reader often agreed with opposite claims

Mira can stamp the seed packets herself. The workshop also has enough waterproof labels to meet the same rule. The labels give her another way to finish, even if she loves stamping every packet by hand.

We [asked about each claim separately](../../../training/support.md). In 201 of 432 passages the decoder agreed both that the person needed the option and that another route worked. That includes 91 of the 144 cases where a working alternative was explicit. We counted a contradiction as an error. Rejecting both claims meant the question was open.

| What the passage establishes | Essential | Another route works | Open | Both claims accepted |
| --- | ---: | ---: | ---: | ---: |
| The person needs this option | 79 | 6 | 4 | 55 |
| Another route works | 16 | 35 | 2 | 91 |
| The evidence doesn't settle it | 56 | 16 | 17 | 55 |

The decoder also endorsed both wanting and avoiding the option in 87 passages. Before training, the four checks got **both decisions right in 81 passages**, compared with 155 for the two direct questions. Changing only the person's preference changed the decision about necessity in 65 of 144 groups, up from 15.

## Training resolved conflicts but still invented requirements

We fitted a separate three-way classifier for each decision. Each could choose either claim or leave the question open. The [matched fit](support.json) got 430 preference decisions right. Both mistakes were invented wishes. It still called an option essential in 29 passages with a working alternative and 12 without enough evidence.

| What the fit saw for each decision | Both right /432 | All three constraints right /144 | All nine versions right /48 | Requirements found /144 | False requirements /288 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct question and first claim | 316 | 60 | 10 | 97 | 44 |
| Direct question and contrary claim | 322 | 59 | 11 | 98 | 35 |
| Only the three sets of answer scores | 284 | 42 | 5 | 83 | 51 |
| Both claims without the direct question | 316 | 63 | 12 | 104 | 42 |
| Direct question and shuffled checks | 297 | 49 | 8 | 95 | 56 |
| Direct question and both matching checks | 321 | 58 | 11 | 98 | 41 |

The matching checks beat shuffled checks by 5.56 percentage points on complete readings. The adjusted interval ran from +2.55 to +9.72 points. Adding the first claim to the contrary claim cost one reading. The interval for that difference ran from −2.55 to +2.78 points. The extra question didn't earn its place.

## A stricter cutoff ruled out more real needs than false ones

We [raised the threshold for calling an option essential](../../../training/necessity.md). A decision below the threshold became open. We set the threshold on seven other writing sessions each time, aiming to call at most 2% of the negative examples essential. This follow-up scores **necessity alone**. A triple now requires three correct constraint decisions, regardless of the preference answer.

| How we trained the reader | Correct /432 | Triples /144 | Requirements found /144 | False requirements /288 | False alternatives /288 | Open cases recognized /144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct question, no fit | 194 | 6 | 30 | 7 | 230 | 23 |
| Ask about going without, no fit | 237 | 19 | 43 | 12 | 176 | 56 |
| All examples count equally | 324 | 57 | 96 | 40 | 48 | 119 |
| Equal weight, stricter cutoff | 280 | 27 | 43 | 7 | 48 | 128 |
| Emphasize the hardest of three unrelated cases | 332 | 62 | 96 | 34 | 45 | 124 |
| Unrelated cases, stricter cutoff | 301 | 37 | 58 | 7 | 45 | 131 |
| Emphasize the hardest attitude under the same constraint | 330 | 61 | 98 | 37 | 47 | 122 |
| Same constraint, stricter cutoff | 283 | 28 | 44 | 6 | 47 | 129 |

The last row avoided 31 false requirements but missed 54 more real ones than the row above it. It missed 100 requirements in total, calling 32 avoidable and leaving 68 open. Of 288 cases with no established need, it called six essential (2.08%). Of the 50 requirements it reported, those same six were wrong (12%).

The stricter fit found only one more requirement than asking about going without. The adjusted interval for the recall difference ran from −9.03 to +14.58 percentage points. It also trailed the unrelated groups by 14 requirements. Neither the [full comparison](necessity.json) nor either earlier experiment qualified a change to `signals`.

## Even with the answers, one cutoff missed most requirements

The model often recognized which deadline made the machine essential. Its scores didn't carry over reliably from one situation to the next. We tried the [best possible cutoff with the answers visible](../../../training/necessity_order.md), allowing at most seven false requirements across all 432 passages. **These are ceilings, not usable prediction scores.**

| Reader | Ranked the need first /144 | Separated all nine /48 | Found with one cutoff /144 | Found with eight cutoffs /144 |
| --- | ---: | ---: | ---: | ---: |
| Direct question | 101 | 14 | 30 | 52 |
| Ask about going without | 101 | 18 | 36 | 50 |
| Both questions, trained | 136 | 27 | 48 | 77 |
| Add evidence checks | 129 | 29 | 40 | 82 |
| All examples count equally | 135 | 31 | 49 | 82 |
| Hardest of three unrelated cases | 136 | 28 | 61 | 85 |
| Hardest attitude under the same constraint | 136 | 32 | 54 | 81 |

For the first column we held the person's preference fixed. The real requirement had to score above both the working alternative and the unresolved case. The next column requires all three real requirements to outrank the other six versions, even when the person's wishes differ.

One global cutoff found at most 61 real requirements, short of the minimum of 72. A different cutoff for each writing session could find up to 85 at the same total cost. That calculation uses each session's answers twice, to choose its cutoff and to allocate the seven mistakes. It doesn't give a cutoff for a new writer. [Check every error budget from zero to seven](order.json).

## Agreement still left 19 false requirements

We [asked what would still work](../../../training/routes.md) if the person couldn't take the proposed action. Each question offered three answers. Every other route fails, a substitute works, or a missing fact could change the answer. We tried the same definitions with and without short names. We changed the order six ways, keeping the passage fixed.

| How the reader checked the alternatives | Correct /432 | Triples /144 | Requirements found /144 | False requirements /288 | False alternatives /288 | Open cases recognized /144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 194 | 6 | 30 | 7 | 230 | 23 |
| Ask what happens without it | 237 | 19 | 43 | 12 | 176 | 56 |
| Fit with matched groups | 283 | 28 | 44 | 6 | 47 | 129 |
| Fit with shuffled groups | 301 | 37 | 58 | 7 | 45 | 131 |
| Definitions, first order | 289 | 48 | 115 | 65 | 78 | 64 |
| Definitions, mean | 292 | 48 | 122 | 78 | 62 | 60 |
| Definitions, unanimous | 277 | 36 | 75 | 16 | 8 | 133 |
| Names, first order | 337 | 72 | 120 | 58 | 37 | 112 |
| Names, mean | 328 | 69 | 121 | 62 | 42 | 96 |
| Names, unanimous | 289 | 44 | 84 | 19 | 14 | 130 |

The last row was our candidate. We left the answer open whenever the six orders disagreed. They disagreed on **210 of 432 passages**, including 53 requirements and 57 working alternatives. Of the 19 false requirements that survived, 12 had a working alternative and seven lacked enough information. Changing only what someone wanted changed the answer about necessity in 36 of 144 groups.

The candidate found 54 more requirements than the direct question. Its recall rose by 37.50 percentage points, with an adjusted 95% interval of +21.53 to +50.69. But it exceeded our limit of seven false requirements. Compared with averaging the six scores, requiring agreement removed 43 false requirements at the cost of 37 real ones and 39 correct answers overall.

The first named order scored 337, the best of the six. Another order scored 248. The local reader tied its top scores on 165 of the 2,592 named questions. We broke ties in the fixed order “required”, “replaceable”, “unknown” before checking agreement. [All the votes and comparisons](routes/comparison.json) are available. None of these rules changed the note reader.

## Giving the hardest mistakes more weight still missed 85 requirements

Could we keep the extra clues about substitutes without making so many false claims? We [trained six classifiers](../../../training/priority.md) to rank genuine requirements above other cases. We tested one writing session at a time. None of its passages entered the fit or helped set its cutoff. The classifiers kept the earlier reader’s decision between “a substitute works” and “unclear” whenever they didn’t find a requirement.

| Training rule | Correct /432 | Triples /144 | Requirements found /144 | False requirements /288 | False alternatives /288 | Open cases recognized /144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four questions, individual | 278 | 23 | 37 | 6 | 45 | 129 |
| Four questions, all comparisons | 278 | 23 | 37 | 6 | 45 | 129 |
| Four questions, hard comparisons | 278 | 24 | 37 | 6 | 45 | 129 |
| With substitutes, individual | 296 | 40 | 55 | 8 | 45 | 129 |
| With substitutes, all comparisons | 298 | 41 | 56 | 7 | 44 | 130 |
| With substitutes, hard comparisons | 301 | 43 | 59 | 8 | 45 | 130 |

The last row was the candidate. It called seven optional actions essential and made one more claim without enough information. Of the 85 real requirements it missed, it called 32 optional and left 53 open. Changing only what someone wanted changed its answer about necessity in 28 of 144 groups.

It found **59 requirements at eight false claims**. We needed at least 72 at seven or fewer. Compared with asking what happens without the option, the adjusted 95% interval for the change in recall ran from −5.56 to +29.86 points. We can't credit the weighting or the extra questions with a reliable gain.

The candidate ranked a real requirement above both other versions of the same passage 141 times out of 144. Even choosing a single cutoff with all the answers visible would recover only 61 at seven false claims. The [216 fits and held-out results](priority/comparison.json) show why these scores still aren't safe to use as a decision rule across different situations.

## A stricter question discarded every real requirement

We revisited the **103 actions** that all six orders called essential, including the 19 mistakes. Could the reader prove the person needed that action? Could it show that another way would work? We asked about each conclusion twice, switching the order of yes and no. Both [four-question checks](../../../training/bridge.md) used 101,480 input tokens each. We left the other 329 decisions alone.

| Check | Correct /432 | Triples /144 | Requirements found /144 | False requirements /288 | False alternatives /288 | Open cases recognized /144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier agreement | 289 | 44 | 84 | 19 | 14 | 130 |
| Do the facts support the conclusion? | 223 | 10 | 11 | 0 | 15 | 137 |
| Is the argument complete without an extra fact? | 212 | 0 | 0 | 0 | 14 | 137 |

Asking directly kept 11 real requirements, called one replaceable and left 91 cases open. Asking about missing facts left **all 103 open**. That got rid of the false claims by discarding every correct one too. Neither check qualified for a new test. [Replay the letter scores](../../../training/README.md#check-the-evidence-for-both-conclusions) or [inspect the decisions](bridge/comparison.json).
