# Which feeling prompted the story?

Writers described an experience in response to a prompt such as “pride” or “relief.” We gave each reader the description with emotion words masked. The trained local reader recovered **566 of 857 prompts**, up from 367 for the same 9B model without training. It still mistook pride for joy 20 times, and joy for pride 12 times.

**Training on comparable writing helped. We couldn't show that predicting event ratings helped.** A simpler classifier using the model’s hidden state got 579 right. We kept the reader chosen before we saw these results.

## The advantage depends on the comparison

Each model had to choose one of twelve labels. Macro F1 gives each label equal weight on a scale of 0 to 100. A false call means the reader assigned a feeling to one of the 52 descriptions prompted by “no emotion.” The gap is the selected reader’s macro F1 minus the other reader’s. The 95% intervals adjust for all eight comparisons in this table. A range across zero leaves the lead unsettled.

| Reader | Macro F1 | Mean recall | Right | False calls | Gap in points (adjusted 95%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hidden state alone | 65.60 | 66.25 | 579 | 20 | −1.73 (−5.95 to 2.48) |
| **Socialite, selected** | **63.86** | 64.62 | **566** | 20 | Reference |
| State and answer scores | 63.83 | 64.62 | 565 | 20 | 0.03 (−4.18 to 4.24) |
| State, scores and shuffled ratings | 63.19 | 63.88 | 559 | 19 | 0.67 (−3.54 to 4.88) |
| BamNLP DeBERTa-v3 | 59.78 | 60.22 | 529 | 27 | 4.08 (−0.13 to 8.29) |
| BamNLP XLM-R | 54.44 | 55.18 | 486 | 26 | 9.43 (5.22 to 13.64) |
| Predicted ratings alone | 53.98 | 54.76 | 476 | 24 | 9.89 (5.67 to 14.10) |
| Answer scores alone | 53.64 | 54.60 | 474 | 25 | 10.23 (6.01 to 14.44) |
| 9B question alone | 41.27 | 43.23 | 367 | 16 | 22.60 (18.38 to 26.81) |

The lead over XLM-R held up. The interval against DeBERTa-v3 includes a small loss. Both [Hugging Face specialists](../../../references.MD) trained on this collection. Their cards identify the corpus and seed but don't list the exact training rows. Neither specialist had to shorten any description. Both are much smaller than our decoder: 184 million and 278 million parameters, respectively, versus 9 billion.

## Trust and boredom account for much of the improvement

The counts below are correct first choices. The untrained question confused trust with relief 42 times and boredom with no emotion 42 times. The selected model recovered 92 more trust and boredom prompts, but lost seven relief and four joy prompts. It found fewer instances of sadness, surprise and trust than DeBERTa-v3.

| Prompt | Accounts | Selected | Question | DeBERTa-v3 | XLM-R |
| --- | ---: | ---: | ---: | ---: | ---: |
| Anger | 51 | 34 | 24 | 29 | 24 |
| Disgust | 51 | 33 | 24 | 30 | 32 |
| Fear | 52 | 39 | 16 | 39 | 30 |
| Joy | 50 | 27 | 31 | 20 | 22 |
| Sadness | 52 | 31 | 23 | 35 | 28 |
| Surprise | 52 | 24 | 5 | 26 | 23 |
| Shame or guilt | 100 | 76 | 53 | 63 | 47 |
| Trust | 100 | 67 | 14 | 72 | 67 |
| No emotion | 52 | 32 | 36 | 25 | 26 |
| Boredom | 100 | 84 | 45 | 79 | 77 |
| Pride | 97 | 57 | 27 | 51 | 51 |
| Relief | 100 | 62 | 69 | 60 | 59 |

## The new reader beat the packaged readers on seven shared choices

For 360 descriptions we could compare the earlier models too. Each reader could choose anger, disgust, fear, joy, sadness, surprise or no emotion. We restricted all the scores to these options without retraining. Four inputs exceeded Pipecat Tone’s limit. They count as misses. Restricting everyone to the other 356 left the same ordering.

| Reader | Macro F1 | Right of 360 | False calls | Gap in points (adjusted 95%) |
| --- | ---: | ---: | ---: | ---: |
| **Socialite, selected** | **68.13** | **246** | 13 | Reference |
| BamNLP DeBERTa-v3 | 65.50 | 235 | 18 | 2.63 (−4.47 to 9.74) |
| BamNLP XLM-R | 62.49 | 225 | 21 | 5.64 (−1.47 to 12.75) |
| Packaged `writer` | 57.68 | 210 | 15 | 10.45 (3.35 to 17.56) |
| Writer question alone | 55.76 | 207 | 6 | 12.37 (5.27 to 19.48) |
| Twelve-choice question, restricted | 48.86 | 181 | 12 | 19.28 (12.17 to 26.38) |
| Pipecat Tone | 25.46 | 100 | 12 | 42.68 (35.57 to 49.78) |
| Original `emotions` | 25.11 | 106 | 5 | 43.03 (35.92 to 50.13) |

The new model missed fewer feelings. It chose “no emotion” for 14 accounts prompted by a feeling, compared with 44 for `writer` and 215 for `emotions`. The original `emotions` also made eight fewer false calls. This is a forced choice on masked narratives, not a test of the usual multi-label output on everyday comments.

## Returning more feelings changes the cost of a mistake

We also ran the specialists with their published cutoffs and highest-score fallback. Each story has one reference. Offering two plausible feelings can improve recall while counting as a wrong set. “Missed” counts references left out. “Extra” counts all labels beyond the reference, including incorrect single choices.

| Reader | Macro F1 | Exact sets | Multiple | Missed | Extra | False calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected, one answer | 63.86 | 566 | 0 | 291 | 291 | 20 |
| BamNLP DeBERTa-v3 | 60.18 | 495 | 75 | 302 | 378 | 30 |
| BamNLP XLM-R | 55.18 | 402 | 189 | 321 | 515 | 34 |
| Local binary decisions | 63.22 | 473 | 165 | 248 | 426 | 23 |
| Local weighted decisions | 63.13 | 472 | 170 | 246 | 437 | 24 |

Against the specialists’ native sets, the selected reader led by 3.68 points (adjusted 95% interval 0.15 to 7.22) and 8.68 (5.15 to 12.21). These are separate comparisons from the forced-choice table.

In a [second, prespecified test](../../../training/cutoffs.md), we applied the specialists' loss and cutoff rules to the same local inputs. With one choice, weighting positive examples got 571 right (64.59 macro F1) versus 567 (64.03) without weighting. The weighted fit led both specialists in that comparison, but its gain over the unweighted fit was uncertain: 0.56 points (−3.11 to 4.24). With multiple answers, the gap was −0.10 (−3.34 to 3.15). Weighting also made one more false call than the primary reader with one answer, and four more with sets.

## What the test can establish

We used the released crowd-enVENT partitions. We trained on 4,822 accounts and selected on 543. From the 1,200 original test records we excluded all [336 accounts used earlier](../focus/) and seven records with repeated descriptions. We found no matches to the training, validation or GoEmotions text. The other 35 test records in the download repeat descriptions from the original 1,200. We didn't count them again.

We chose between fitting the state and answer scores together, and adding 21 predicted ratings of the event. The latter won 65.17 to 65.13 on validation. We estimated ratings for each training account from other folds. At inference the entire correction is one linear map with 49,308 parameters after a single frozen Qwen3.5-9B pass. No test rating goes into a prediction. The hidden-state control scored 67.67 on validation, but it wasn't a selection candidate. The slight gain from adding ratings didn't hold up against the controls.

The reference tells us which prompt the writer received. Other readings can be reasonable. We don't know whether a writer contributed to both partitions or what each model saw in pretraining. The 10,000 paired resamples preserve the number of accounts for each label. They don't account for repeated writers or variation across training seeds.

This is an aggregate research comparison. We keep the accounts, individual predictions and trained weights private. Nothing here changes `signals`, stores a memory or establishes a person's actual state of mind.

[Reproduce the comparison](../../../training/README.md#compare-twelve-feelings-on-masked-accounts) · [Protocol](../../../training/masked.md) · [Validation and selection](selection.json) · [All counts, intervals and errors](comparison.json) · [Sources and terms](../../../references.MD)
