# Does Friday come too soon?

Phoebe is fostering a dog for one night. On Wednesday her garden gate will be off its hinges. When the shelter says the dog will arrive on Friday, the risk has passed. Now put the repairs on Friday instead. The same news gives her a reason to worry.

We tested [48 situations](../../../data/affect/fortunes.tsv) like this. The reader had to change its answer when either date changed, and withhold a feeling when the repair date was missing. The trained reader solved all six versions of **five situations**. Training on a direct question alone solved three. The extra questions cost one more unsupported feeling, so we didn't advance this reader.

## The reader caught one change of date but missed the reverse

These are the six versions of `A01`, the first situation. Each prediction uses a fresh context. The reader doesn't see this table or the other versions.

| Gate off | Dog arrives | Intended | Question alone | Direct fit | Combined fit |
| --- | --- | --- | --- | --- | --- |
| Wednesday | Friday | Relief | Worry | Worry | Relief |
| Wednesday | Wednesday | Worry | Worry | Worry | Worry |
| Friday | Friday | Worry | Worry | Worry | Worry |
| Friday | Wednesday | Relief | Worry | Worry | Worry |
| No date | Friday | Unclear | Relief | Unclear | Unclear |
| No date | Wednesday | Unclear | Relief | Unclear | Unclear |

## Extra questions helped on some stories

We asked one local 9B model how the person would feel, whether the news went their way and what mattered to them. We trained on seven writing sessions and tested on the eighth, rotating through all eight. The direct fit used only the first question. The combined fit used all three, including products of the scores for the last two. The additive fit left out those products.

| Reader | All six /48 | All four reversals /48 | Right /288 | Guessed a feeling /96 | Missed a feeling /192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Question alone | 0 | 6 | 80 | 96 | 0 |
| Rule based on outcome and stake | 2 | 18 | 143 | 89 | 0 |
| Direct fit | 3 | 8 | 159 | 33 | 66 |
| Outcome and stake only | 5 | 10 | 162 | 38 | 56 |
| Additive fit | 5 | 12 | 168 | 37 | 47 |
| Shuffle the two extra answers together during training | 3 | 3 | 140 | 25 | 98 |
| Combined fit | 5 | 10 | 169 | 34 | 48 |
| Opening alone | 0 | 0 | 117 | 24 | 102 |
| News alone | 0 | 0 | 95 | 17 | 158 |

A reversal requires all four answers in the versions with enough evidence. The last two columns count specific mistakes: naming a feeling when the story is open, or choosing “unclear” when the story favors a feeling. Choosing the wrong feeling also loses the point but doesn't count as either of those mistakes.

The combined fit solved three situations the direct fit missed and lost one it got right. The difference was 4.17 percentage points, with an adjusted 95% interval of 0 to 12.50. Against the additive fit it gained one and lost one (−8.33 to +8.33 points). We can't credit the products with an improvement. Five of eight writing sessions contributed no complete successes for the combined reader.

The [selection rules](../../../training/fortunes.md) required no increase in guesses over the direct fit. The combined reader made 34 instead of 33. We stopped before ordering new test stories and left `signals` unchanged. These are development results on fiction, with overlapping training sets. A writer's intended reaction doesn't tell us what a real person felt.

[Reproduce the fits](../../../training/README.md#change-the-ending-as-well-as-the-opening) · [Inspect decisions, confusion matrices and intervals](comparison.json)
