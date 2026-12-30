# Can one classifier use a short note without losing the conversation?

The two direct readings did better on individual calls. A short note from the same decoder helped on swaps, where the reader has to distinguish two replies in two situations. We kept both representations intact and trained **one classifier** to use them together. No other model writes the note. It stays in memory only during the reading.

## Select on development conversations

Use the [matched-call rules](matched.md#score-each-change-against-the-same-control) and the same 1,425 training calls. Fit the 9B classifier on the 8,192 direct features (`examples` and `evidence`, both at block 27). Then concatenate the 8,192 features from blocks 20 and 24 after a single `caption`. Keep the two direct inputs first. Train on all four blocks with the original L2 coefficient, 0.6.

Next, divide the regularization budget between the two halves. For a caption share *a*, penalize the direct weights at 0.6 / (1 − *a*) and the caption weights at 0.6 / *a*. If the two representations were identical, representing the same direction could cost exactly as much as before. This changes what the classifier learns, not how two predictions get averaged. Try 1/8, 1/4, 1/2, 3/4 and 7/8 in order. Finish with the caption-only control. Validate both controls against the earlier fits. Use one exchange at a time for all 160 supplementary development calls.

Use the highest mean over seeds 42–44, keeping the first exact tie. The 60/40 score must improve by at least 0.005 over the direct control, with at least two seed wins. Across three fits, require six more complete pairs and swaps combined, no loss of accuracy on the 160 calls and at most three more serious errors. Development examples have informed earlier choices. Their scores cannot establish a gain on unseen calls.

## Freeze before reading the new calls

Use the first qualifying study, not the best result after inspecting the test. Freeze the model weights for seeds 42–46, input digests, procedure and code before any test scoring. Keep seed 42 primary. Keep all five eleven-way classifiers unchanged. Compare the combined reader, the published two-view reader, the note alone, the first 9B reader and both CPU readers on identical inputs. The two-view reader is the primary comparison. The note alone tests whether adding the direct readings helps. Do not use these examples for demonstrations or calibration. Never pool the three tasks into one score.

| Test | Independent units | Primary measure |
| --- | ---: | --- |
| [Individual calls](../data/fusion/calls.tsv) | 240 calls | Mean of playful and serious recall |
| [Same last line](../data/fusion/history.tsv) | 64 pairs | Both answers correct |
| [Reply swaps](../data/fusion/crossed.tsv) | 40 scenarios | All four answers correct |

Measure both directions of disagreement. For 95% paired percentile intervals draw 10,000 samples with seed 907. Sample within each class for singles and resample whole scenarios for the other tasks. Report the range across seeds, results by writer, the effect of omitting each writer and counts of individual correct calls. Each of the ten sessions wrote one task. The two writing models recur across splits, so stylistic familiarity remains possible. The underlying calls are synthetic English, not recorded speech.

A clear gain requires a positive lower interval endpoint. Improvement on one task alone applies to that task only. To replace the default, require a clear gain on individual calls, at least as many complete pairs and swaps and no more than two additional serious errors. Otherwise keep the default. The new method needs two direct passes plus local note generation and a pass over the note. It has no new timing measurement. The published calls and outside answers are regression comparisons only. No outside model read these new scripts. A predicted intent never grants permission to store a memory or establishes a fact.
