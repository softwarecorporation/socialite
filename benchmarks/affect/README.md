# Which feelings did the readers recognize?

All seven specialists scored higher than Socialite on the 28-label GoEmotions test. On a different source, BRIGHTER English, Socialite placed second. The difference from first place there was too small to call.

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
