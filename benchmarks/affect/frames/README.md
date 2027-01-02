# What does “the sleeper carriage” mean?

Mum suggested it. I’m excited about it. I’d choose it over a daytime coach. We can’t reach the wedding on time without it. In [situation I1](../../../data/affect/frames.tsv), the local reader distinguished all four uses of the same words. It did that in **7 of 24 situations**. Asking the model directly solved eight.

We trained a filter on [72 earlier notes](../meaning/) to decide whether the writer currently stood behind the marked words. When the filter said yes, a second question chose between feeling, wish and need. The filter caught all 24 cases where the words didn’t express the writer’s present view. It also rejected **29 of 72 genuine views**. The direct question let through 14 unsupported claims but missed just one current view.

## Each row uses the same 96 notes

“All four” counts situations where every reading was correct. “Extra” counts false claims about a writer. “Missed” counts genuine views classified as absent. “Wrong kind” counts a feeling, wish or need mistaken for another. All readers returned valid answers. Each of the twelve local rules uses the same 4-bit Qwen3.5-9B.

| Reader | All four /24 | Notes /96 | Extra | Missed | Wrong kind |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5.5 | 24 | 96 | 0 | 0 | 0 |
| GPT-6.2 Astra | 24 | 96 | 0 | 0 | 0 |
| GLM 5.3 | 23 | 95 | 0 | 0 | 1 |
| Direct question | 8 | 76 | 14 | 1 | 5 |
| Hidden phrase (`masked`) | 8 | 75 | 0 | 17 | 4 |
| Visible line (`visible`) | 8 | 75 | 14 | 1 | 6 |
| Two-stage filter (`joined`) | 7 | 65 | 0 | 29 | 2 |
| Without pair training (`unpaired`) | 6 | 64 | 0 | 30 | 2 |
| Visible phrase state (`full`) | 6 | 61 | 1 | 33 | 1 |
| Trained on feelings (`transfer`) | 4 | 70 | 1 | 21 | 4 |
| Answer margins | 4 | 60 | 0 | 34 | 2 |
| Reverse order | 2 | 64 | 0 | 28 | 4 |
| No ownership check (`kind`) | 0 | 66 | 24 | 0 | 6 |
| Split question | 0 | 29 | 0 | 67 | 0 |
| First order | 0 | 24 | 0 | 72 | 0 |

The filter recognized 11 feelings, 14 wishes and 16 needs out of 24 each. The direct question recognized 22 of each. Of six withdrawn views it still assigned five to the writer. That matters if a reader might mistake a past request for a current one.

## The filter failed all three checks

Compared with the earlier fit on feelings, the new filter solved three more situations but five fewer notes. The adjusted 95% interval for the change in complete situations ran from −4 to +10. Against the direct question it ran from −7 to +5. Against GPT-6.2 Astra and Claude Opus 5.5 it ran from −21 to −13, and against GLM 5.3 from −20 to −13. We kept the existing reader.

The [plan](../../../training/frames.md) groups each pair of situations by writing session, adjusts eleven local comparisons separately from three outside comparisons and holds training fixed. The [full report](comparison.json) includes every interval, omitted-session difference and sign test. The filter used six passes per note; the direct question used two. The outside readers got four separate shuffled packets of 24 notes. A session never saw two versions of the same situation.

Six GPT-6.1 Sol sessions and six Grok 4.6 sessions wrote [new fiction](../../../training/frames_writers.md). We edited the notes before prediction. These labels describe the assignment, not how a person interpreted a real conversation. Every reader knew which phrase to interpret. No outside answers went into training.

[Reproduce the comparison](../../../training/README.md#read-one-phrase-in-four-contexts) · [First answers](answers/) · [Every decision](readings.json)
