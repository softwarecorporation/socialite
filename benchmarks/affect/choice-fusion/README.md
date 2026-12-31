# Does a second reading help?

The same 9B model read each message twice. One pass scored feelings with the trained classifier. The other answered a question about the writer. Combining the scores got **212 of 256** fictional messages right. Calibrating the classifier alone got 200. Asking the question alone and calibrating its answers got **233**.

On 2,346 human comments the combination gained 35 correct answers and lost 34 compared with the separately calibrated classifier. Mean recall rose by 0.82 percentage points. The simultaneous 95% interval runs from −0.89 to +2.55 points, so this test doesn't establish a gain. Every separately calibrated specialist had higher mean recall than the combination.

## The same adjustment for each reader

We fit the adjustments on 2,312 validation comments, then froze them for both tests. Each row below gives all eight labels equal weight during fitting except the second, which gives every comment equal weight. The validation column reports mean recall on held-out folds. Recall and accuracy are percentages. The indirect column counts 64 of the 256 fictional messages.

| Calibration | Validation recall | Fiction correct | Indirect | Comment recall | Comment accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined, equal weight per label | 79.41 | 212 | 40 | 77.25 | 74.34 |
| Combined, equal weight per comment | 64.36 | 168 | 21 | 63.76 | 85.00 |
| Socialite | 78.58 | 200 | 37 | 76.43 | 74.30 |
| Qwen3.5-9B, direct question | 58.53 | 233 | 55 | 58.97 | 42.20 |
| Tone and both CPU readers | 60.72 | 182 | 33 | 59.92 | 57.08 |
| SamLowe RoBERTa | 78.78 | 171 | 25 | 80.27 | 75.11 |
| Cirimus ModernBERT base | 81.82 | 170 | 27 | 82.89 | 77.45 |
| Cirimus ModernBERT large | 81.58 | 185 | 26 | 81.59 | 76.90 |
| Fyaronskiy ModernBERT large | 77.99 | 190 | 31 | 78.61 | 72.63 |
| EmoAxis | 80.78 | 182 | 30 | 81.05 | 75.62 |
| Cirimus UltraBERT | 80.25 | 182 | 28 | 80.83 | 75.32 |
| VvG-1 | 82.12 | 190 | 29 | 81.93 | 76.98 |

## More feelings, more false alarms

The [unadjusted classifier](../#one-feeling-from-eight-choices) got 495 of 740 non-neutral comments right. The combined reading got 585. But it correctly identified only 1,159 of 1,606 neutral comments, down from 1,506. In total it got 1,744 right, down from 2,001. This tradeoff matters for any reader that might put a feeling into someone's memory. We kept the combination experimental.

The [selection file](selection.json) records the fitted coefficients and development checks. The [fiction](eight.json) and [human comment](test.json) reports include the paired comparisons against the adjusted and original answers. See the [fitting procedure](../../../training/choice_fusion.md) and [replay commands](../../../training/README.md#check-the-emotion-comparisons). The model never used outside readers' answers as inputs.
