# A second question missed nine more comments

If someone writes that a train was late, it matters whether the delay cost them a connection or let them catch it. We asked the local 9B model about the effect of the event on the writer as well as the writer's feeling. A classifier learned how to combine the two answers on 1,024 comments. It saw no event ratings.

On **2,312 other comments**, the extra question lowered the number of correct answers from 1,394 to 1,385. It also attributed feelings to nine more of the 1,591 comments that raters marked neutral. These are development results. We stopped before trying this classifier on the reserved accounts.

| Input to the classifier | Right | Mean recall | Macro F1 | Called a feeling on neutral |
| --- | ---: | ---: | ---: | ---: |
| Writer question without training | 1,371 | 59.35% | 46.72% | 680 |
| Packaged `writer` | 1,394 | 68.18% | 49.72% | 715 |
| Repeat the writer input | 1,394 | 68.18% | 49.72% | 715 |
| Shuffle the second input during training | 1,332 | 67.34% | 48.01% | 772 |
| Add only the second answer scores | 1,368 | 66.95% | 48.67% | 731 |
| Add the second scores and internal state | 1,385 | 68.07% | 49.45% | 724 |

The second input beat a shuffled one. It still failed to improve on asking about the writer once. Repeating the first input left every decision unchanged. The [masked account study](../masked/) tests a different idea: predicting event ratings from just one reading, with supervision from writers during training.

[Decision rule](../../../training/appraisal.md) · [Fit checks](fit.json) · [Confusion tables](comparison.json) · [Reproduce the comparison](../../../training/README.md#check-the-writers-own-reaction)
