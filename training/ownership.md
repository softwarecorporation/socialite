# Is the person behind the quote the person we’re talking about?

“I want the window left open.” In answer to “What would you like?” this is a statement by the speaker. In answer to “What did Dev’s note say?” those words could be Dev’s. The quote alone can’t settle ownership. A classifier trained to recognize the words of a direct request is answering the wrong question if it also decides whose request it was.

## The reader could rank two contexts better than it could judge one

When the person changed, the new check ranked the right context higher in 31 of 32 pairs. But it accepted only 11 of those 32 supported claims and also accepted four of the alternatives. Only seven pairs had both decisions right. In a real exchange the reader gets one context. Ranking two alternatives doesn't solve that problem.

| [Held-out writing](../benchmarks/affect/ownership/fit.json) | Right context higher /222 | Supported claims accepted /222 | Unsupported claims accepted /222 | Both decisions right /222 | Unchanged claims accepted /70 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Turns alone | 147 | 46 | 8 | 44 | 6 |
| Turns and proposed claim | 192 | 79 | 11 | 74 | 27 |

The candidate needed to accept at least 111 of the 222 supported claims. It also let one [development claim](../benchmarks/affect/ownership/selection.json) through as stated when the reference didn't support that upgrade. We kept the thresholds as planned, rejected the change and used neither control as a replacement.

| Policy for upgrading a claim with context | Complete /96 | Pairs /20 | Matched upgrades | Unmatched upgrades | Earlier controls /34 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keep all upgrades | 76 | 13 | 6 | 3 | 29 |
| Keep none | 70 | 11 | 0 | 0 | 27 |
| Check both turns | 74 | 12 | 4 | 0 | 27 |
| Check both turns and the claim | 74 | 12 | 4 | 1 | 27 |

The upgrade columns count only the nine development proposals with an earlier turn. The two checks also prevented both correct contextual upgrades on the 34 earlier controls.

## Separate the claim from its directness

The [reply-only check](directness.md) on the original generator raised 15 inferences to statements on 96 development passages. Twelve matched the person, kind, basis and cue. Three didn’t. All three had a previous turn. On the earlier 34 controls four of five matched. Vetoing every upgrade would reduce complete readings from 76 to 65 on development, and would lose two of the 13 correct pairs. Even a perfect veto can only protect against overstatement here: it cannot repair the wrong person or the wrong feeling. Those are still mistakes.

Run this experiment after the [matched demonstrations](demonstration.md) fail, without changing their result. Keep the original generator, reversible quote projection, passage check, reply-only directness check and its stricter threshold for turning an inference into a statement. Test one further requirement for an upgrade **when the passage has a previous turn**. The person, kind and quote must also be supported in that context. A rejection leaves the original inference intact. Text without a previous turn stays on the original reply-only rule. No changes to any name, kind, quote, offset, paraphrase, empty reading, abstention or other basis decision. No external reader or second decoder. No use of a published test or a review label in training or selection.

## Construct a contrast without changing the claim

In the 640 original and additional training passages there are 192 pairs with the same reply. Take a reference claim in one context and keep its person, kind, quote and reply fixed. Change only the previous turn. If the other context has no such person-kind claim and the named person would still be legal under the parser, use the pair in training. That negative means the writing doesn’t establish the claim in the alternate context. It does not imply the person actually feels the opposite. Exclude 88 claims for which the other name is unavailable. Keep both directions if both are eligible. The 222 contrasts come from 16 writing sessions. Check the 70 unchanged claims separately: a claim that still applies must not become a negative. These examples never enter the fit.

[Srikanth & Rudinger](https://aclanthology.org/2022.naacl-main.350/) checked fixed hypotheses under different contexts. [Ishii et al.](https://aclanthology.org/2023.emnlp-main.631/) discuss why an automatically substituted alternative can still be sensible. Our pairs come from two annotated interpretations of one reply. They’re fictional examples, often in a structured style. A correct annotation is a proxy for a generator proposal, not an observation of what the generator will get wrong.

## Compare support with two ways of ignoring evidence

Fit one linear support score on block 26 of Qwen3.5-9B using the same normalization, inverse-frequency weighting and logistic regression as the [two earlier checks](components.md). The input contains the two turns, kind, person and quote, never the paraphrase or directness label. Fit a second score using the turns alone and the same rows, targets, layer and optimizer. It can detect the difference between a performance and a real claim but can’t identify which of two claims belongs to which person. A reply-and-claim-only control must tie on every contrast because its input is byte-identical on both sides. Give ties half credit for ranking only.

Hold out each writer and all their contrasts together. Within the remaining 15 writers, hold out each writer in turn to obtain calibration scores. Set the cutoff to the smallest nonnegative observed boundary (including zero) that admits at most 5% of the calibration negatives. Accept only scores strictly above it. Each fit uses only its own rows for centering, scaling and training. Use all 16 held-out predictions in the same way for the final boundary, and refit on all 16 writers. Verify the exported linear coefficients against the kernel fit. Report held-out rankings, paired decisions (accept the supported side and reject the other), acceptance counts, and results by type of change. Grouping and nesting avoid using a writer’s own labels to set a threshold for them. They do not prove a deployment risk bound.

Require at least 80% correct ranking and a higher rank score than both controls, including a rank score above half where the person changes. Require more correctly separated pairs than the turns-only control, rejection of at least 90% of the held-out negatives and acceptance of at least half the positives. Report the unchanged claims even if the fit fails.

## Judge the actual upgrades

Compare leaving all upgrades in place, refusing all with context, the turns-only check and the full check on the same stored development and control proposals. Don’t choose between them. Only the full check can qualify. Require the [original improvement and retention checks](attribution.md#how-a-candidate-qualifies), at least 72 complete development passages, 12 complete pairs, 14 implied matches, 17 matched stated needs and at most 19 unmatched predictions. Require fewer unmatched upgrades than the original reply-only rule, no unmatched contextual upgrade on either split and at least one more matched contextual upgrade than refusing all of them on development. Count a promotion once per distinct person and kind. These are checks of the annotated structure and cue, not of the correctness of the paraphrase.

If both screens pass, verify the live reader separately on all 130 development and control passages. Freeze the reader before requesting a fresh [exchange comparison](exam.md) and [blind review of every interpretation](interpretations.md). A new unsupported or stronger unsupported claim still prevents adoption. Do not use either control as a fallback or search over additional thresholds.

## Reproduce the held-out scores

In the same MLX environment as the [directness study](directness.md#reproduce-the-comparison), run:

```sh
python -m training.ownership train
python -m training.ownership compare
cmp .cache/affect/ownership/fit.json benchmarks/affect/ownership/fit.json
cmp .cache/affect/ownership/selection.json benchmarks/affect/ownership/selection.json
```
