# Which feelings did the readers recognize?

All seven specialists scored higher than Socialite on the 28-label GoEmotions test. On BRIGHTER English, Socialite placed second with its original cutoffs and first by macro F1 in a [five-group replay](#five-new-cutoffs-caught-more-feelings). Neither result separated the top two readers with confidence.

Each reader saw the same English text on each test. The labels describe what people perceived in the writing. They don't identify who feels something or establish whether that person needs help. The [exchange comparison](passages/) tests those questions separately.

## All 28 labels on 5,427 comments

We fixed one cutoff per label for each reader on validation comments. We then kept those cutoffs for the entire test. **Macro F1** gives every label equal weight. Micro F1 counts every decision together. Mean average precision (AP) measures ranking before any cutoff. Exact sets count comments where the reader matched all 28 decisions, including neutral. The last F1 column shows what happens with a common cutoff of 0.5 instead.

| Reader | Macro F1 | Micro F1 | Mean AP | Exact sets | F1 at 0.5 | Socialite gap (95%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cirimus UltraBERT | 55.75 | 61.09 | 56.07 | 2333 | 52.10 | −4.36 (−7.46 to −1.13) |
| EmoAxis | 55.36 | 61.23 | 54.69 | 2334 | 55.73 | −3.97 (−6.77 to −1.02) |
| Cirimus ModernBERT base | 55.36 | 61.75 | 55.37 | 2316 | 49.96 | −3.97 (−7.69 to −0.34) |
| Cirimus ModernBERT large | 53.89 | 61.38 | 54.09 | 2241 | 49.05 | −2.50 (−5.17 to +0.12) |
| VvG-1 | 53.47 | 61.43 | 53.58 | 2150 | 40.93 | −2.08 (−4.60 to +0.47) |
| Fyaronskiy ModernBERT large | 52.44 | 59.43 | 51.33 | 2154 | 47.60 | −1.05 (−3.84 to +1.73) |
| SamLowe RoBERTa | 51.61 | 60.20 | 51.30 | 2261 | 45.03 | −0.22 (−3.18 to +2.54) |
| Socialite | 51.39 | 58.72 | 51.09 | 1993 | 48.90 | Reference |

The gap is Socialite minus the other reader in percentage points, before rounding. A negative gap favors the other reader. The intervals exclude zero for UltraBERT, EmoAxis and ModernBERT base. Socialite also ranks last by mean AP, so moving cutoffs alone can't fix the ranking gap. See the [per-label results](test.json) and [cutoffs](calibration.json).

For each comparison we drew 10,000 paired samples, keeping copies of the same normalized text together. The tables use simultaneous 95% intervals with a Bonferroni correction within each test. The files also contain ordinary paired intervals. These describe uncertainty over the examples for the fitted readers. They don't account for pretraining exposure, retraining or every possible choice of raters.

## When a comment carries several feelings

Raters gave **667 comments** at least two non-neutral labels. Socialite matched the entire set on 120 and missed every named feeling on 159. It also gave multiple non-neutral labels to 944 of the other 4,760 comments. Predicting more feelings can recover a second one at the cost of adding others the evidence doesn't support.

| Reader | Exact | All plus extras | Some | None | Multiple on other comments |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cirimus UltraBERT | 151 | 18 | 372 | 126 | 789 |
| EmoAxis | 119 | 14 | 401 | 133 | 636 |
| Cirimus ModernBERT base | 126 | 11 | 391 | 139 | 623 |
| Cirimus ModernBERT large | 136 | 21 | 380 | 130 | 756 |
| VvG-1 | 137 | 29 | 378 | 123 | 831 |
| Fyaronskiy ModernBERT large | 134 | 33 | 368 | 132 | 979 |
| SamLowe RoBERTa | 122 | 33 | 376 | 136 | 828 |
| Socialite | 120 | 33 | 355 | 159 | 944 |

The first four counts partition the 667 comments. “Some” means at least one named feeling matched but the set lacked at least one reference label. Two people may have endorsed one feeling and two different people another. These [counts](mixed.json) reuse the original predictions. See the [counting rules](../../training/mixed.md).

## How closely did the scores follow the votes?

Two votes can put a feeling in the reference set whether two or five people read the comment. Here we compare each raw score with the fraction of people who chose that label. The first column gives the mean squared error. The Brier score compares the prediction with a single rater chosen at random for each comment. Both give every comment equal weight. Lower is better.

| Reader | Vote fraction error | Brier score |
| --- | ---: | ---: |
| VvG-1 | 0.010478 | 0.028479 |
| Cirimus ModernBERT base | 0.011949 | 0.029949 |
| Cirimus ModernBERT large | 0.012083 | 0.030084 |
| Cirimus UltraBERT | 0.012601 | 0.030601 |
| SamLowe RoBERTa | 0.012816 | 0.030817 |
| Fyaronskiy ModernBERT large | 0.014781 | 0.032781 |
| Socialite | 0.015926 | 0.033927 |
| Training mean | 0.020598 | 0.038598 |
| EmoAxis | 0.031821 | 0.049822 |

VvG-1 came closest to the [19,221 individual ratings](raters.json). The training mean assigns the same score to every comment for a given label. The gap between the two columns comes from rater disagreement. Neither score measures the likelihood that a person actually felt something.

## Five broader feelings on a different source

We applied the same cutoffs to BRIGHTER English without fitting on it. Google's label groups cover anger, fear, joy, sadness and surprise here. A group passes if any member passes. Direct F1 uses just the five matching names. Grouping can change the meaning: approval counts toward joy even when the writer never expresses happiness.

| Reader | Grouped F1 | Direct F1 | Grouped mean AP | Socialite gap (95%) |
| --- | ---: | ---: | ---: | ---: |
| Fyaronskiy ModernBERT large | 39.11 | 23.94 | 58.37 | −0.64 (−2.83 to +1.46) |
| Socialite | 38.47 | 20.78 | 63.99 | Reference |
| Cirimus UltraBERT | 37.41 | 22.53 | 60.94 | +1.06 (−1.16 to +3.16) |
| SamLowe RoBERTa | 36.93 | 21.76 | 59.20 | +1.54 (−0.64 to +3.74) |
| Cirimus ModernBERT large | 35.99 | 19.93 | 60.64 | +2.48 (+0.35 to +4.50) |
| VvG-1 | 35.96 | 18.68 | 63.78 | +2.51 (+0.45 to +4.62) |
| EmoAxis | 34.61 | 20.50 | 61.24 | +3.85 (+1.73 to +5.99) |
| Cirimus ModernBERT base | 32.13 | 17.37 | 58.41 | +6.33 (+4.11 to +8.51) |

The [pinned release](../../references.MD#what-emotions-do-readers-hear-in-a-comment) contains 5,528 test rows but only 2,762 distinct normalized texts. Two repeated texts have conflicting labels. We retained all rows and kept repeats together when resampling. The gaps refer to grouped macro F1. Socialite had the highest grouped mean AP, a secondary measure. This [transfer test](brighter.json) differs from the original shared task.

The [replay instructions](../../training/emotions.md#repeat-the-comparison-on-apple-silicon) cover the seven Hugging Face checkpoints and Socialite. The source comments, votes and individual predictions stay local.

## Five new cutoffs caught more feelings

The original rule found **426 of 3,088 fear labels**. It made just five false calls for fear. A lower cutoff on the larger of fear and nervousness caught 1,630 of those labels, with 271 false calls. The model ranked the same messages in the same order both times. The change was how often it answered yes.

We [fixed three rules](../../training/group_cutoffs.md) for all eight readers. The first column repeats the original result above. For the next two, we took the highest score in each group and fitted one cutoff per group on **5,414 GoEmotions validation comments**. One rule maximized F1. The other balanced the fraction of positives missed against the fraction of negatives called positive. We tested the balanced rule against the seven equally adjusted specialists and both local alternatives. We had already seen the original results on this writing.

| Reader | Original F1 | Group F1 fit | Balanced fit | Balanced micro F1 | Exact sets | Socialite gap (95%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Socialite | 38.47 | 41.78 | **56.21** | 58.98 | 1,536 | Reference |
| VvG-1 | 35.96 | 39.84 | 55.44 | 58.28 | 1,562 | +0.77 (−1.04 to +2.51) |
| Fyaronskiy ModernBERT large | 39.11 | 40.07 | 51.65 | 54.96 | 1,478 | +4.56 (+2.66 to +6.58) |
| Cirimus ModernBERT base | 32.13 | 36.14 | 51.62 | 53.84 | 1,347 | +4.59 (+2.64 to +6.45) |
| SamLowe RoBERTa | 36.93 | 38.82 | 50.54 | 51.74 | 1,307 | +5.67 (+3.83 to +7.63) |
| Cirimus UltraBERT | 37.41 | 38.83 | 50.12 | 51.79 | 1,188 | +6.09 (+4.31 to +7.90) |
| EmoAxis | 34.61 | 34.94 | 48.91 | 49.35 | 1,204 | +7.30 (+5.42 to +9.20) |
| Cirimus ModernBERT large | 35.99 | 36.71 | 47.90 | 48.52 | 1,271 | +8.31 (+6.41 to +10.24) |

The first three scores are macro F1. The gaps compare balanced fits, with simultaneous 95% intervals across nine comparisons. We drew 10,000 samples of the 2,762 normalized texts and kept duplicate rows together. Socialite gained 17.74 points over its original rule (+15.71 to +19.87) and 14.43 over the group F1 fit (+12.57 to +16.35). **The lead over VvG-1 is inconclusive.** VvG-1 matched 26 more complete sets.

| Socialite group | Human labels | Original matches | Balanced matches | Balanced false calls | Original F1 | Balanced F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Anger | 641 | 236 | 418 | 653 | 47.15 | 48.83 |
| Fear | 3,088 | 426 | 1,630 | 271 | 24.21 | 65.34 |
| Joy | 1,339 | 526 | 640 | 290 | 49.98 | 56.41 |
| Sadness | 1,758 | 491 | 1,341 | 652 | 42.02 | 71.50 |
| Surprise | 1,597 | 320 | 541 | 639 | 28.97 | 38.96 |

Across 8,423 positive labels, misses fell from 6,424 to 3,853. False calls rose from 749 to 2,505. Precision fell from 72.74% to 64.59%. `emotions --broad` opts into these five decisions. It leaves the original 28 labels and scores intact. A group match does not identify the person who felt something or establish a need.

The [replay command](../../training/emotions.md#replay-the-five-broad-decisions) writes the [fitted cutoffs, counts and intervals](group_cutoffs.json). Our `group_cutoffs.json` SHA-256 was `4db3dc339cbc672d31dca382286d43975dfe4b674e0958277114c5f4b7dfbd46`. PyArrow and a local Snappy decoder produced identical reports from the pinned Parquet file. Every reader reproduced its original counts and average precision. A separate calculation reproduced all 80 new cutoffs, 120 binary confusion matrices and all nine intervals.

## Should nervousness count toward fear?

Suppose the reader gives fear 0.3 and nervousness 0.2. Taking the maximum discards the second clue. The mean gives 0.25. A rule called noisy OR gives 0.44 by subtracting 0.7 × 0.8 from one. Both scores may reflect the same words, so 0.44 doesn't mean a 44% chance that the writer feels afraid.

We [picked noisy OR in advance](../../training/within_group.md) and compared it with the maximum, the mean and the direct score for each group. Each reader used its own scores. We fitted all [160 cutoffs](within_group/cutoffs.json) on the same 5,414 GoEmotions validation comments. Here is macro F1 on the **same 5,528 BRIGHTER rows**. The last column compares Socialite with each reader using noisy OR for both.

| Reader | Direct | Maximum | Mean | Noisy OR | Adjusted 95% interval for Socialite minus reader, points |
| --- | ---: | ---: | ---: | ---: | ---: |
| VvG-1 | 58.55 | 55.44 | 57.73 | 57.83 | −2.36 to +1.83 |
| Socialite | 54.33 | 56.21 | 57.91 | 57.58 | Reference |
| EmoAxis | 52.10 | 48.91 | 55.71 | 55.19 | +0.22 to +4.61 |
| SamLowe RoBERTa | 52.36 | 50.54 | 52.83 | 53.73 | +1.64 to +6.12 |
| Cirimus ModernBERT base | 51.77 | 51.62 | 53.57 | 52.92 | +2.48 to +6.90 |
| Fyaronskiy ModernBERT large | 52.69 | 51.65 | 52.53 | 52.71 | +2.62 to +6.99 |
| Cirimus UltraBERT | 52.86 | 50.12 | 52.53 | 52.57 | +2.91 to +7.15 |
| Cirimus ModernBERT large | 53.75 | 47.90 | 51.43 | 50.98 | +4.45 to +8.84 |

Compared with the packaged maximum, Socialite gained **1.37 points** (+0.22 to +2.51). Micro F1 rose from 58.98 to 60.66. Whole sets rose from 1,536 to 1,657. Socialite found 238 labels it had missed and lost 218 it had found. It added 158 false calls and removed 543. For fear alone, it found 152 more real labels at the cost of 76 more false calls.

On the 5,427 GoEmotions test comments, grouped macro F1 rose from 49.76 to 50.52. The model made 306 fewer false calls but missed 45 more labels. We had already used both tests. The [full comparison](within_group/comparison.json) keeps repeated texts together across 25,000 paired draws and adjusts for 31 comparisons per test. A separate calculation verified all 62 gaps and 124 intervals.

This result justifies a fresh test. **The difference from VvG-1 is inconclusive.** The mean scored higher for Socialite, but it was a control. We kept `emotions --broad` unchanged. [Replay all four rules](../../training/emotions.md#replay-the-five-broad-decisions) from the same eight sets of scores.

## One feeling from eight choices

Each reader chose between neutral, joy, amusement, anger, sadness, fear, surprise and disgust. The classifiers used their highest score among those eight without a cutoff. For the text models we [asked about the writer](answers/). Six outside readers completed the task. They saw only [new fiction](../../data/affect/eight.tsv), in batches. Local readers saw one message at a time. The [writing sessions](../../data/README.md#one-feeling-per-message) supplied the intended meanings. Some readers and writers share a model family.

Socialite got 62 of the 64 direct messages right, but only **21 of the 64 indirect ones**. Asking the same 9B decoder directly got 55 indirect messages right. Every outside reader got at least 61. The four columns each count 64 messages. The gaps here and below compare accuracy in percentage points, with simultaneous intervals. We resampled the eight writing sessions as units, so these intervals are coarse.

| Reader | Correct | Direct | Indirect | Contrast | Casual | Socialite gap (95%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kimi K3.1 Pro | 254 | 63 | 63 | 64 | 64 | −32.81 (−47.27 to −19.53) |
| Claude Opus 5.5 | 253 | 63 | 63 | 64 | 63 | −32.42 (−47.27 to −19.53) |
| GLM 5.3 | 253 | 63 | 62 | 64 | 64 | −32.42 (−46.09 to −19.53) |
| GPT-6.2 Astra | 253 | 63 | 63 | 64 | 63 | −32.42 (−46.09 to −19.53) |
| GPT-6 Luna | 252 | 63 | 62 | 64 | 63 | −32.03 (−46.09 to −19.53) |
| Claude Haiku 5.5 | 249 | 63 | 61 | 64 | 61 | −30.86 (−43.49 to −19.40) |
| Qwen3.5-9B, direct question | 224 | 59 | 55 | 56 | 54 | −21.09 (−34.38 to −10.16) |
| Tone and both CPU readers | 187 | 63 | 35 | 48 | 41 | −6.64 (−9.38 to −3.91) |
| VvG-1 | 179 | 62 | 26 | 50 | 41 | −3.52 (−8.20 to −0.39) |
| Socialite | 170 | 62 | 21 | 46 | 41 | Reference |
| Fyaronskiy ModernBERT large | 156 | 56 | 17 | 47 | 36 | +5.47 (+0.39 to +10.94) |
| EmoAxis | 152 | 56 | 18 | 42 | 36 | +7.03 (+0.39 to +15.23) |
| Cirimus ModernBERT large | 151 | 56 | 16 | 44 | 35 | +7.42 (+3.52 to +12.11) |
| SamLowe RoBERTa | 149 | 55 | 17 | 44 | 33 | +8.20 (+3.12 to +14.84) |
| Cirimus UltraBERT | 145 | 58 | 17 | 43 | 27 | +9.77 (+2.73 to +17.58) |
| Cirimus ModernBERT base | 138 | 51 | 15 | 41 | 31 | +12.50 (+7.81 to +17.58) |

The [fiction report](eight-eight.json) includes each decision, an eight-by-eight confusion matrix for every reader and the range of gaps after leaving out each writer. The [comment result](eight-test.json) uses 2,346 of the 5,427 GoEmotions test comments above. Each has just one label from the eight, with no additional labels. **1,606 are neutral.** A reader can score 68.46% accuracy by always saying “neutral”. Mean recall gives each feeling equal weight, so that same guess scores 12.50%.

| Reader | Comments correct | Accuracy | Mean recall | Socialite gap (95%) |
| --- | ---: | ---: | ---: | ---: |
| Cirimus UltraBERT | 2044 | 87.13 | 76.14 | −1.83 (−3.62 to −0.09) |
| Cirimus ModernBERT large | 2036 | 86.79 | 74.18 | −1.49 (−3.28 to +0.17) |
| Cirimus ModernBERT base | 2020 | 86.10 | 74.77 | −0.81 (−2.64 to +0.94) |
| VvG-1 | 2019 | 86.06 | 78.07 | −0.77 (−2.68 to +0.98) |
| SamLowe RoBERTa | 2009 | 85.64 | 73.78 | −0.34 (−2.17 to +1.41) |
| Socialite | 2001 | 85.29 | 68.10 | Reference |
| EmoAxis | 2000 | 85.25 | 74.34 | +0.04 (−1.87 to +1.84) |
| Fyaronskiy ModernBERT large | 1975 | 84.19 | 70.30 | +1.11 (−0.72 to +2.86) |
| Tone and both CPU readers | 1274 | 54.31 | 59.03 | +30.99 (+27.89 to +33.93) |
| Qwen3.5-9B, direct question | 736 | 31.37 | 54.43 | +53.92 (+50.87 to +57.18) |

The [follow-up](choice-fusion/) asks whether a separate calibration or a combination of the two readings helps. Neither changes these original choices. See the [test rules](../../training/eight.md) and [replay commands](../../training/README.md).
