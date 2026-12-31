# How much does a remark tell us about the speaker?

The local model picked **anger in 138 of 300 situations**, but the reference answer was anger only 52 times. It called 38 of the 69 surprises anger. Even with the full situation, the local reader got just five surprises right.

The [CEI authors](../../../references.MD#what-does-a-speaker-feel-behind-an-indirect-remark) asked three people to choose a speaker's primary emotion. They could pick joy, trust, fear, surprise, sadness, disgust, anger or anticipation. There was no neutral option. The raters agreed unanimously on 43 situations. In 163 they picked two different emotions. In **94** they picked three. We count agreement both with the final answer and with the individual votes.

## Without CEI training, no clear lead over another model

We ran the 4-bit Qwen3.5-9B decoder locally with the authors' question. We checked the [seven archived runs](../../../training/cei.json) against exactly the same prompts and reference answers. The providers used different response constraints. We count an unreadable or out-of-list answer as a miss. The archive had four such misses. In four other responses the JSON ended early but the emotion was complete, so we counted it as the authors did.

| Reader | Right /300 | Accuracy | Matched votes /900 | Missing | Local minus reader, points (95%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Grok 4.1 Fast, non-reasoning | 89 | 29.67% | 234 | 0 | −3.33 (−10.33 to +3.67) |
| Socialite, local Qwen3.5-9B | 79 | 26.33% | 218 | 0 | Reference |
| Gemini 2.5 Flash | 74 | 24.67% | 212 | 0 | +1.67 (−4.67 to +8.00) |
| GPT-5 mini | 69 | 23.00% | 200 | 0 | +3.33 (−3.33 to +10.33) |
| Llama 3.1 70B Instruct | 68 | 22.67% | 199 | 0 | +3.67 (−2.67 to +10.33) |
| Qwen2.5-7B Instruct | 68 | 22.67% | 193 | 0 | +3.67 (−3.67 to +11.00) |
| Claude Sonnet 4.5 | 65 | 21.67% | 184 | 3 | +4.67 (−2.00 to +11.67) |
| DeepSeek V3.1 | 64 | 21.33% | 190 | 1 | +5.00 (−1.67 to +12.00) |
| Local, words only | 62 | 20.67% | 183 | 0 | +5.67 (0.00 to +11.67) |
| Local, situation and roles only | 53 | 17.67% | 172 | 0 | +8.67 (+1.00 to +16.67) |

Adding the words to the situation fixed 50 answers and lost 24. Adding the situation to the words fixed 30 and lost 13. Only the first change cleared the [predefined test](../../../training/cei.md). The second interval touches zero. These controls remove evidence. They don't test whether the model changes its mind when the same words take on a different meaning.

The full model got 22 of 60 polite remarks right, 17 deflections, 17 mixed signals, 12 instances of sarcasm or irony and 11 cases of passive aggression. No reader had to provide evidence or identify a want or need here. Do not compare these scores with the [writer test](../focus/), which has different questions and labels.

## Training helped the model estimate the vote shares

We trained one classifier to predict how the votes split on 211 situations. We checked it on [48 validation situations](fit.json) and froze the weights before running the remaining 41. The primary score sums the eight squared errors in the predicted vote shares per situation, then averages across situations. **Lower is better.** We didn't infer a distribution from any archived answer.

| Local reading | Validation error | Test error | Right /41 | Right with alternate key /41 |
| --- | ---: | ---: | ---: | ---: |
| Three votes, state and scores | 0.39134 | 0.32735 | 13 | 12 |
| Final answer, state and scores | 0.39629 | 0.33299 | 10 | 11 |
| Three votes, scores only | 0.40735 | 0.32752 | 12 | 13 |
| Three votes, words only | 0.39264 | 0.34697 | 9 | 8 |
| Untrained choice scores | 0.76783 | 0.71794 | 8 | 7 |
| Average training vote shares | 0.43614 | 0.38229 | 9 | 9 |
| Most frequent training answer | N/A | N/A | 9 | 9 |

The vote fit cut error by 0.391 against the untrained scores (simultaneous 95% interval 0.227 to 0.558) and by 0.055 against the training average (0.007 to 0.115). The reduction against final-answer training was only 0.006 (−0.013 to +0.024). We can't tell whether retaining disagreement or adding the decoder state helped. Changing one disputed test answer to match the split release reverses the order of the vote fit and the scores-only fit on accuracy.

The vote fit corrected nine top choices and lost four relative to untrained Qwen. No top-choice advantage cleared the test. The seven archived models got five to ten of these 41 right **without this training**. The [full results](comparison.json) show each count, confusion matrix, subgroup and alternative answer key.

All intervals use 50,000 paired draws of situations, keeping the five categories in proportion. We adjust for nine untrained accuracy comparisons, five error comparisons and thirteen held-out accuracy comparisons separately. The intervals don't cover new raters or prior exposure to public text. [Repeat the study](../../../training/README.md#check-the-speakers-emotion-in-context). Neither fit replaces the packaged readers.
