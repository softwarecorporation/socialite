# What did the evidence checks recover after fine-tuning?

The earlier [retention update](retention.md) made better use of context but sometimes called a suggestion a direct statement. The [quote and evidence checks](projection.md) learned to distinguish stated and implied readings on an earlier decoder block. We tried both changes together. They solved 17 of 20 context pairs on development, but missed one more implied item than the original reader. **We didn’t promote the combination.**

## Hold the decisions fixed

We tested one candidate: epoch four of `retain`, seed 42, with `projected-conservative`. The checks see the original text even when the generator uses a copy with straight quotes. They may suppress an answer or revise the stated or implied label. They can’t alter a surviving signal’s person, kind, quote, offsets or paraphrase. None of the other settings in the [comparison](../benchmarks/affect/composition/selection.json) could replace this candidate.

We required both [development checks](attribution.md#how-a-candidate-qualifies), more complete passages and pairs than the evidence reader, at least as many implied items and no more unmatched predictions. A survivor would need to pass the original checks again with seeds 43 and 44 before a fresh test. We set these requirements before running the combination, while the separate exchange test was still sealed.

| Reader on the same development set | Complete /96 | Pairs /20 | Several signals /24 | No claims /16 | Implied items /16 | Unmatched | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 58 | 9 | 17 | 8 | 14 | 26 | 12 |
| Evidence checks and original decoder | 72 | 12 | 21 | 11 | 14 | 19 | 4 |
| Retention update alone | 73 | 15 | 20 | 15 | 12 | 14 | 6 |
| Update and quote projection | 75 | 16 | 20 | 15 | 12 | 13 | 5 |
| Update, projection and passage check | 76 | 17 | 20 | 16 | 12 | 12 | 5 |
| Update, projection and both checks | 78 | 17 | 21 | 16 | 13 | 10 | 5 |

The combined reader passed 27 of the [34 earlier controls](../data/signals/dev.tsv). On the [development passages](../data/affect/dev.tsv), it got the wish to auction a brooch from “Absolutely.” In the other version, the reply confirmed worry about posting it. It identified the worry but called it stated, even though the question supplied the feeling. On another exchange it returned an empty list for the speaker’s preferred filming location. A classifier that only checks proposed quotes cannot recover a missing proposal.

After the [retention](retention.md) and [evidence](components.md) fits, run the comparison on Apple silicon. The CPU replay uses the [saved control readings](../benchmarks/affect/composition/control.json), the original retention answers and the recorded evidence margins.

```sh
python -m training.composition
cmp .cache/affect/composition/42/selection.json benchmarks/affect/composition/selection.json
python -m unittest discover -s tests -k test_projected_quotes -v
```
