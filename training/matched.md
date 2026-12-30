# Can the reader tell which reply fits?

In the second round Socialite missed 22 sarcastic remarks and gave the same answer to all four calls in 17 of 48 reply swaps. A reader can often tell whether a story is funny without checking what the last speaker said. These experiments test ways to make that shortcut less useful.

Both published rounds are now regression tests. None of their answers, the human studies or the source tests can select a model. The experiments use the [second 9B classifier](../benchmarks/replication/selection.json) as a control. They keep the decoder, both prompts, block 27, the eleven-way classifier and the optimizer settings fixed. Each prediction uses one exchange. The classifier cannot compare it with another example at inference.

## Score each change against the same control

Use seeds 42, 43 and 44. For each seed fit the classifier on 1,425 calls, then fit it again without the 358 calls from six writers. Calibrate the temperature on the same 368 development calls for both fits. The [previous score](replication.md#choose-on-development-and-training-calls-only) gives 65% weight to the full fit on development calls and 35% to the reduced fit on the omitted writers.

The first experiment uses that score. The others add a [separate screen](../data/matched/dev.tsv) of 160 calls from four more writers. These examples never supply training labels, feature statistics or calibration data. Give 60% weight to the previous score and 40% to accuracy on the screen minus 0.1 times its log loss. Scores using different screens are not comparable.

Choose the highest three-seed mean within each experiment, keeping the first exact tie. Require a gain of at least 0.005 and a higher score in at least two of three seeds. Apply the additional requirements below to counts averaged over seeds. A complete pair requires both readings. A complete swap requires all four. Count each complete pair or swap once when combining the two tasks.

### Keep the reply and change the history

Try 575 [Tone training pairs](contrasts.py) with identical replies and opposite unanimous sarcasm votes. Then try 1,103 short pairs from Socialite’s intent training files outside the call training set. These switch between a literal reading and a joke (688) or sarcasm (415). Both sides have a preceding line. Finally, combine the two sources with equal weight.

After the unmodified control, try each source choice in order with ranking weights 0.1, 0.35 and 1.0. The [ranking loss](readout.py) rewards a higher centered playful logit for the sarcastic or joking side. A negative sarcasm vote alone does not establish a literal reading.

Require higher sarcasm recall on the omitted writers and at most a one percentage point drop in their serious recall. Allow at most one lost answer on each development measure: correct singles, complete pairs and complete swaps.

### Remove what the reply or the history predicts alone

For each prompt, start with the normalized state of the full call. Subtract `a` times the state of the reply without history and `b` times the state of the history with “I see.” in place of the reply. Try all combinations of 0, 0.25, 0.5 and 1 in that order, varying `b` first. Use the same coefficients for both prompts. Standardize after subtraction. The zero setting must reproduce the original fit.

Require at least two more complete pairs and swaps combined, no drop in accuracy on the separate screen and at most one additional serious error there. A nonzero coefficient costs two more decoder passes per call.

### Keep the history and change the reply

Add [192 conversations with two endings each](../data/matched/endings.tsv) to both fits. One ending is sincere. The other is sarcastic in 96 conversations and a joke in 96. After the control, append one, two or four copies of these rows. Repeat those three settings with an extra loss of 0.3 times the mean `softplus(1 − gap)`. The gap is the playful ending’s log odds of play minus the sincere ending’s log odds, before dropout or calibration. Each conversation contributes once to this term.

Require two more correct answers on the separate screen, at most one additional serious error there and at least one more complete pair or swap overall.

### Penalize a cue that both readings share

After the first three experiments failed, we tested three penalties during training only. The original training calls contain 412 pairs with the same reply and 264 with the same history. Each admits opposite readings. A four-call scenario contributes two pairs of each kind.

1. `midpoint`: minimize the mean squared midpoint of the two log odds of play for each pair.
2. `all`: minimize the variance of the log odds on distinct replies without history, and separately on distinct histories ending with “I see.” Give the two variances equal weight.
3. `shared`: repeat the variance penalty using only the replies and histories that occur with both readings.

Use the original training statistics for scaling. Compute each penalty before dropout and calibration. Exclude the omitted writers even when counting distinct cues in a reduced fit. After the control, try weights 0.003, 0.03 and 0.3 for each penalty in order. Use the same requirements as for subtraction. The extra inputs never run at inference.

### Constrain how much the classifier can learn from each feature

The [earlier search](../benchmarks/replication/tune.json) stopped at a regularization coefficient of 0.6. It was the highest value we tried for the two-view reader and gave the highest score. We extended the range to 2, 6, 20 and 60. Test all five settings first on the original data, then with one copy of both new endings and no ranking term. Use the same requirements as for subtraction. Repeat both 0.6 settings as controls.

## None of the five changes earned a new test

The closest candidate added one example of each new ending. On average it got two more of the 160 separate calls right, but solved fewer complete scenarios. We kept the published reader. These are exploratory comparisons on reused development data. The counts sum three fits on the same examples, so a difference of three means one more correct answer per fit on average.

| Best setting per experiment | Mean score change | Change in complete pairs | Change in complete swaps | Change on 160 calls | Reason to stop |
| --- | ---: | ---: | ---: | ---: | --- |
| [Both short sources, 0.1](../benchmarks/matched/pairs.json) | +0.000216 | +1 | 0 | Not used | Below 0.005. Caught 234 sarcastic lines instead of 238 on omitted writers. |
| [Subtract 0.25 of the reply](../benchmarks/matched/subtract.json) | +0.001514 | −1 | +4 | +1 | Below 0.005 and fewer than six extra complete groups. |
| [One copy of both endings](../benchmarks/matched/endings.json) | +0.005073 | −7 | +3 | +6 | Lost four complete groups overall. |
| [Shared cues, 0.003](../benchmarks/matched/bias.json) | +0.001550 | 0 | 0 | +2 | Below 0.005. No gain on complete groups. |
| [Both endings, 0.6](../benchmarks/matched/strength.json) | +0.005073 | −7 | +3 | +6 | The same control won again. Stronger regularization did not fix the loss of complete groups. |

## What if longer replies had two readings too?

In single-row training scenarios, 65 of 99 sarcastic replies had at least 40 characters. Among replies with two settings, only 28 of 198 sarcastic replies did. We left out 30 sarcastic lines from conversations with two endings. A classifier could exploit the length of the reply. After the [combined reader](fusion.md) test, we tried [198 new settings](../data/README.md#a-second-conversation-for-the-same-reply) that reversed the meaning without changing a word of the reply.

Start with the same control. Add the new settings once, then try two and four copies of both sides. Count the original training row as the first copy of its side. Repeat with a ranking weight of 0.3 on the playful versus serious log odds. Withhold both sides of a pair together. This leaves 198 additions in the full fit and 34 in the reduced fit before repetition. Use the same requirements as for subtraction.

The [control won](../benchmarks/matched/mirrors.json). Adding the new settings once without a ranking loss came closest. The mean score fell from 0.86338 to 0.84986. Over three fits it solved two more pairs but six fewer swaps. On the separate screen, it still recognized 114 of 120 sarcastic remarks and missed nine more serious ones. We stopped before testing on unseen calls. The result leaves open whether the classifier used length as a shortcut.

## Reserve new tests for a change that passes

If several changes pass, prefer one with unchanged inference cost. Between training-only changes, prefer the higher mean on the previous score. Break remaining ties by cost, then experiment order. A failed change gets no test score.

Freeze the winning recipe and seeds 42 through 46 before evaluating new scripts from separate writing sessions. Use seed 42 as primary. Report the two class rates, their mean, complete pairs, complete swaps and both directions of disagreement. Draw 10,000 paired bootstrap samples within class for single calls and resample intact scenarios for the other tasks. An interval spanning zero leaves the direction uncertain. Keep comparisons with existing outside answers separate from new evidence.

## Repeat the experiments

Prepare the [two environments and source files](README.md#replay-the-call-and-intent-comparisons). Install `training/requirements.txt` in the CPU environment. From the repository root, run:

```sh
for form in examples evidence; do
  "$M" -m training.represent --size 9B --form "$form" --layers 27
done
for study in pairs subtract endings bias strength mirrors; do
  "$M" -m training.matched extract "$study"
  "$P" -m training.matched compare "$study"
done
```

The first loop reproduces the original training batches. The second processes each additional input alone. Different batch shapes can change the decoder states. The reports in `.cache/matched` include every recipe, its three scores and the decision for each requirement. For `pairs`, the sarcasm and serious counts refer to the omitted writers. For the other experiments they refer to the separate screen.
