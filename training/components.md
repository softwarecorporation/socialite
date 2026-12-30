# Separate the two decisions

Run this experiment only if all six original candidates fail the [attribution checks](attribution.md). It is exploratory. We have seen the errors on the 96 development passages, including several marking a directly named feeling as implied. Do not change the existing parser or use any of the new test messages for training or selection.

There are two questions a classifier can answer without writing a new quote. Does the passage make any claim about a real person now? Does this particular quote directly express a feeling, wish or need? The first question can rule out an entire performed line. The second can distinguish a named feeling from a physical clue. Neither question lets the classifier add a feeling or decide what someone should do.

Use the original extractor to propose signals. Keep its empty results and abstentions, including invalid quotes. Compare the two decisions separately and together. The first can only suppress the whole answer. The second can only change the stated or implied label. Always preserve the original person, kind, evidence, offsets and reading for each surviving item. Never use the reading or the original basis as an input to a classifier.

Use all 320 training passages and only their own labels. For each question encode its last prompt token at block 26 with the same frozen decoder, one question at a time. Fit the [linear classifier](interactions.py) separately for each question. Center and standardize the features within the fit. Use inverse class frequency to the power 0.45 and the same penalty as the linear call comparison. This fit has no random seed. Check the exported affine scores against the dual fit.

For calibration, hold out each of the eight training writers in turn. No other passage from a held-out writer supplies a label, normalization statistic or kernel column for that fold. Count true positives among qualifying signals, not just among passages. Keep each label with its entire passage and writer. Pool the predictions made for each held-out writer. Fit the final coefficients on all eight writers.

* For the passage, train a positive score for an empty answer. Suppress only above both zero and the largest score assigned to a passage that actually contained a signal in held-out training. This conservative boundary prioritizes not dropping real wishes and needs.
* For each claim, train a positive score for a directly stated signal. Choose the threshold with the highest mean of the two class recalls, keeping at least 95% of the indirect training items on the implied side in held-out predictions. Count ties together. Resolve equally good choices in favor of more implied answers.

Leave the generator, generation budget and evidence checks unchanged. Run the three policies in this order: passage only, basis only, both. Apply the original improvement and control checks, including the same minimum counts for pairs, implied items and controls. Apply the same ranking and break ties in that order. Independently replay every altered decision before judging a result. Check for lost implicit items, invented requirements and premature dismissal of an entire passage. Require a fresh, sealed comparison before replacing any reader.

## The two checks helped different passages

The passage check removed three invented claims without losing a correct reading. The basis check fixed ten passages but spoiled two. Combining them improved the total from 58 to 69, yet fell one pair and one implied item short of the development minimum. **No policy qualified.** Each kept the same 12 abstentions. We did not use a new test for these rules.

| Check | Complete /96 | Pairs /20 | Several signals /24 | No claims /16 | Implied items /16 | Unmatched items |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 58 | 9 | 17 | 8 | 14 | 26 |
| Passage | 61 | 10 | 17 | 11 | 14 | 23 |
| Stated or implied | 66 | 8 | 21 | 8 | 13 | 17 |
| Both | 69 | 11 | 21 | 11 | 13 | 14 |

The [calibration record](../benchmarks/affect/components/fit.json) includes one held-out score per training passage and per training item. The [development record](../benchmarks/affect/components/selection.json) gives the passage margin followed by one margin per item in the [original answers](../benchmarks/affect/attribution/dev/original.json). A positive margin means suppress the passage or mark that item stated, respectively. A zero stays on the other side of the decision.

After preparing the [original development reading](attribution.md#reproduce-the-development-runs), run:

```sh
python -m training.components fit
python -m training.components evaluate
```
