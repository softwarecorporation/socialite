# The tuner is grinning. Who wants to play the organ?

“Our tuner’s already grinning about tomorrow’s first notes. The pipes need a night to warm up or the pitch will be off. I’ve put her in the diary for ten.”

Change the last sentence to “I wish I could play that first chord right now.” Our broad joy group includes desire. In [pair A03](../../../data/affect/roles.tsv), the writer joins the tuner only in the second message. **The new fit got both answers backwards.** Each outside reader got both right. The requirement to warm the pipes never changes.

## The fit got four more pairs right than the local command

We asked the same 9B model two questions about each feeling: “Does the writer feel it?” and “Who feels it?” We trained a small rule to combine the answers without losing the distinction between “only someone else” and “both”. It used [220 earlier messages](../../../training/roles.md) and no answers from the other readers.

Macro F1 gives five feelings equal weight. Exact counts messages with every label right. Pairs require two exact answers. Extra and missed count individual labels. Shared counts how often the reader caught the writer joining the other person in a feeling, even if it missed a different label. It has 40 opportunities.

| Reader | Macro F1 | Exact /160 | Pairs /80 | Extra | Missed | Shared /40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-6.2 Astra | 100.00 | 160 | 80 | 0 | 0 | 40 |
| GLM 5.3 | 100.00 | 160 | 80 | 0 | 0 | 40 |
| Claude Opus 5.5 | 99.69 | 159 | 79 | 1 | 0 | 40 |
| **Both questions, separate roles** | 92.99 | 140 | 62 | 6 | 15 | 31 |
| Both questions, two margins | 92.75 | 139 | 61 | 8 | 14 | 32 |
| Yes or no, cutoffs | 91.66 | 137 | 58 | 7 | 18 | 30 |
| `writer --multiple` | 91.32 | 133 | 58 | 9 | 18 | 32 |
| Four choices, separate roles | 91.05 | 134 | 57 | 13 | 15 | 29 |
| Four choices, cutoffs | 90.75 | 134 | 56 | 13 | 16 | 32 |
| Yes or no, fitted | 90.53 | 135 | 56 | 7 | 21 | 28 |
| Four choices, pooled fit | 89.63 | 132 | 53 | 13 | 19 | 29 |
| Four choices | 86.97 | 125 | 49 | 41 | 6 | 31 |
| Combined classifier scores | 73.19 | 67 | 9 | 92 | 16 | 7 |
| `emotions --broad` | 69.91 | 61 | 7 | 104 | 19 | 7 |

The new rule used 20 readings per message. `writer --multiple` used ten. Against the command the adjusted 95% interval ran from **−3.48 to +6.79** macro F1 points. Against the two-margin fit at equal cost it ran from −1.62 to +2.06. We couldn’t establish either lead. The rule caught one fewer shared change than the command. We kept it out of the command.

Against `emotions --broad` the interval was +17.27 to +27.86. Against GPT-6.2 Astra and GLM 5.3 it was −11.33 to −3.27. Against Claude Opus 5.5 it was −10.38 to −3.24. All three outside readers saw one version per pair in each of two separate sessions. They answered in batches of 80. Socialite saw a single message at a time.

Eight AI sessions wrote the notes and one editor reviewed them. We resampled the sessions together 50,000 times and adjusted separately for ten local and three outside comparisons. That cannot account for common writing habits. These scores measure intended reactions in fiction, not human ratings or the ability to extract a requirement.

[Replay on CPU](../../../training/README.md#keep-the-requirement-fixed) · [First answers](answers/) · [All decisions](readings.json) · [Counts, gaps and omissions](comparison.json)

## Reading inside the model recovered five more pairs

When we reversed the choices, the model’s internal representation changed. Could that change help us find the writer’s feelings? We chose this [second experiment](../../../training/direction.md) after reading the notes but before opening the scores. It reuses the same 160 notes and the same training examples. It is **not an independent confirmation**.

Each fit used 20 readings per message. A margin measures how much the model favored attributing a feeling to the writer. We tried using the difference between the two internal representations at layer 26, their mean, or neither. We used ridge regression for all four fits.

| Inputs | Macro F1 | Exact /160 | Pairs /80 | Extra | Missed | Shared /40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Margins and means | 95.34 | 146 | 67 | 2 | 12 | 34 |
| **Margins and differences** | 95.11 | 145 | 67 | 4 | 11 | 34 |
| Differences alone | 95.11 | 145 | 67 | 4 | 11 | 34 |
| Margins alone | 93.97 | 142 | 63 | 2 | 16 | 31 |

The proposed fit solved nine more pairs than `writer --multiple` and five more than the first fit. Its adjusted 95% interval was +0.58 to +7.95 macro F1 points against the command and +0.06 to +5.26 against the first fit. It still got both versions of the organ story backwards. The outside readers solved 12 or 13 more pairs.

**We couldn’t credit the gain to differences between answer orders.** Against margins alone the interval ran from −1.38 to +4.08. Against means it ran from −1.69 to +1.47. Dropping the margins from the proposed fit left all 800 decisions unchanged. We adjusted for 14 local and three outside comparisons separately. The corrections cover neither the first experiment nor earlier choices of method.

[Four sets of decisions](direction/decisions.json) · [All 18 readers, paired intervals and omissions](direction/comparison.json)
