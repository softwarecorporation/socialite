# Is it easier to predict “fear” than “F”?

A reader can recognize fear and still choose the wrong letter. Conversely, a model trained to answer multiple-choice questions may give letters better scores than the words they stand for. [Alzahrani et al.](https://aclanthology.org/2024.acl-long.744/) report a disadvantage for scoring the answer text on MMLU. Their answers could be several tokens long. [Zhao et al.](https://aclanthology.org/2026.oracle-main.35/) find a small, inconclusive gain for semantic answers on a Chinese inference task. Neither comparison establishes what works for English emotions.

## Ask once, score both formats

Use all 2,312 eligible GoEmotions validation comments from the [eight-choice comparison](choice_fusion.md). Keep the original first two lines of the question, including the mapping of A through H to the eight feelings and the explanation of neutral. Change only “one letter” to “one answer”. Read the final prompt token once on the frozen 4-bit 9B decoder. Score the eight letter continuations and the eight lowercase English names from that same vector. Include the leading space in each continuation. Verify that appending each one adds one token without changing any earlier token, and that all 16 token IDs are distinct. [Mind the Gap](https://arxiv.org/html/2509.15020#S5.T1) shows why the boundary matters.

Take the highest logit in each set of eight, resolving ties in the original feeling order. Also report the original question that explicitly requests a letter. Record ties, full confusion matrices, gains and losses. Count which set contains the higher maximum and how often those maxima tie. These are restricted decisions. The reader might freely generate something else.

## Decide on validation alone

The primary comparison is the difference in macro F1 between names and letters with the same prompt. For each feeling, divide twice the number of correct predictions by the number of predictions plus the number of references. Average equally across the eight feelings. Report accuracy and mean recall too. Resample groups of identical normalized comments with replacement 10,000 times, using seed 1776. Keep all readers together. For the two differences between names and a letter control, give the paired 95% percentile intervals and 97.5% intervals to account for two comparisons. These are development intervals for fixed decisions, not a test of an unseen population.

Separately, apply the existing balanced calibration to each set of eight scores. Give all three readers the same five held-out folds and one positive scale and eight intercepts per fit. There is no search over answer words, prompts or priors. Do not inspect either test, tune to other readers’ answers, or average choices. To advance, the unadjusted name scores must beat both letter controls with a positive lower bound on both simultaneous intervals. They must also beat both on macro F1 after each has its own calibration, with no loss in mean recall against the original question after calibration. A failure ends this experiment. Success requires a separate trial on entirely new writing before changing a reader. Neither result can establish a benefit for comments with several feelings or for claims about who wants what.

## Name scores missed nearly all the amusement

Of 2,312 comments, 1,591 had the label `neutral`. Switching from letters to names under the same question raised the number of correct neutral answers from 305 to 1,160. It cut correct `amusement` answers from 172 to **3 of 208**. The highest letter score exceeded the highest name score on every comment. The table compares choices within each set, not what the model would type unprompted.

| Question and scores | Correct | Macro F1 | Mean recall | Calibrated correct | Calibrated macro F1 | Calibrated mean recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, letters | 711 | 34.02 | 52.31% | 967 | 37.66 | 58.53% |
| Revised, letters | 770 | 35.63 | 53.60% | 922 | 36.26 | 57.17% |
| Revised, names | 1,423 | 38.99 | 47.47% | 1,064 | 39.79 | 57.76% |

The unadjusted macro F1 gain over letters was 3.36 points under the same question (simultaneous interval +0.73 to +5.94) and 4.97 points over the original (+2.38 to +7.62). Calibration recovered much of the lost recall. The original question still had higher calibrated mean recall, so the name substitution failed the last check. We did not take it to the test set. [Inspect the counts, fits and paired differences](../benchmarks/affect/choice-fusion/answer-names/comparison.json).

After the [original validation fit](README.md#check-the-emotion-comparisons), run these commands in the MLX environment:

```sh
python -m training.answer_names extract
python -m training.answer_names compare
cmp .cache/goemotions/choice-fusion/answer-names/comparison.json benchmarks/affect/choice-fusion/answer-names/comparison.json
```
