# Can the readers pick the same eight feelings?

The original CPU reader, the new 28-label reader and a general language model do different jobs. Here we give each one the same narrower job: choose **one** of neutral, joy, amusement, anger, sadness, fear, surprise or disgust. These are the eight closest one-to-one matches between Tone and GoEmotions. This comparison cannot measure coincident feelings, intensity, wishes or needs.

## Two separate tests

1. Keep GoEmotions test comments with exactly one reference label and that label among the eight. Keep the original class proportions. This is a diagnostic on a subset of the primary test, not a third independent source. The comments stay local.
2. Eight independent writing sessions each contribute 32 original English messages, one of every combination of eight feelings and four forms: direct, indirect, contrast and casual. The contrast can mention someone else's reaction or a feeling that does not apply. The target is what the author expresses. The labels come from the writers, not a survey of readers. This set is balanced by design. It does not represent the frequency of any feeling in real life.

Check new writing against training, development and earlier tests for text repeats before predicting anything. Reject malformed or repeated inputs, not difficult decisions. Keep all eight sets out of every round of training, model selection, threshold fitting and prompt design. Never show the answer key or class counts to an outside reader. No Reddit post or BRIGHTER text goes to another model provider.

## One forced answer, no new fitting

* Socialite and each of the seven [emotion classifiers](emotions.md) take the **highest raw score among the eight labels**. No cutoffs, prevalence adjustment or abstention. This is not Socialite's default multi-label behavior. A preference for frequent labels such as neutral can hurt on the balanced test.
* Tone's corresponding columns are neutral, happy, amused, angry, sad, afraid, surprised and disgusted, in that order. Exclude contemptuous, which has no direct counterpart. Verify the logits of both earlier Socialite CPU readers against the original Tone graph on the same inputs. When identical, show them as one result. Break exact ties for all classifiers by the common label order.
* The original 4-bit Qwen3.5-9B model gets the same question as the outside readers, one message at a time. Take the largest next-token logit among the eight answer letters. Outside sessions receive only the fictional messages, with anonymous numbers in a fixed shuffled order. Keep the first responses and identify any unavailable or incomplete routes. A session can see more than one message. No reader gets feedback or another reader's answers.

The primary score here is the fraction correct. Also report recall by label, the average of those recalls, and the four form scores on the writing test. Compare scores only within one test. Estimate differences in accuracy using 10,000 paired resamples with seed 1776. For the human data keep copies of the same normalized comment together. For the fictional data resample whole writing sessions and show the range after leaving each writer out. Report ordinary 95% intervals and Bonferroni intervals for all comparisons with Socialite within a test. With only eight writers the second interval is coarse. One better point estimate is not conclusive.
