# Does the reader retrieve the part of the conversation that matters?

Run this comparison only if both the opposing readings and the writing-session study fail their development checks. The reader normally uses the final token of two prompts. Instead of adding a third prompt, test whether the target words in the examples prompt point to useful earlier turns.

## Match the reply to earlier turns

Take block 24, the last full-attention block before the classifier reads block 27. Use the existing `examples` prompt. Select the tokens of the repeated reply in the closing question. Exclude speaker markers and instructions from the earlier turns. A token counts if its text overlaps the spoken words. Process each call on its own.

For each of 16 attention heads, take Qwen's rotated, normalized queries and keys before the attention gate. Each group of four query heads shares a key and value head. Multiply each query by each earlier key and divide by 16, the square root of the head width. For each query take the mean of the exponentiated scores within each turn, then normalize the turn weights to sum to one. This gives equally relevant turns the same weight even if their lengths differ. Average over target tokens.

Subtract the uniform weight from each turn. Weight the mean value vector of each turn by this difference and add the vectors. Concatenate all heads, yielding 4,096 additional coordinates. This is a new measurement from the projections. It does not reproduce the layer output or identify the speaker's true intent.

## Keep the model and comparisons fixed

Use exactly the [same training and development inputs](readings.md). Fit the original classifier first. Then append the extra coordinates from a control that rotates the values by two turns while leaving the attention weights fixed. This moves each turn to another turn by the same speaker. Two-turn histories stay unchanged. Finally append the actual coordinates instead. Both additions use the same number of inputs and the same dropout draws. Keep the two original states, training batches, loss and calibration fixed. Standardize on fitting rows only.

Check whether the scores depend on which earlier facts the weights select. In all 40 development swaps, the first eight turns change and the last four do not. Swap each of turns seven and eight with the same speaker's next turn. For a control, swap turns nine and ten with eleven and twelve. Both interventions move the same number of value vectors the same distance. Apply them only to the added coordinates after fitting, with the queries, keys and two original readings fixed. The unchanged turns still depend on the earlier history, so this checks position sensitivity, not a causal explanation of the language model.

## Decide before any new test

Use the full and reduced fits for seeds 42, 43 and 44 on all three settings. Require all [seven development checks](readings.md#decide-without-test-calls) against the original, plus a higher mean score and at least as many complete pairs and swaps combined as the rotated control. In each four-call scenario, compute the mean log odds of play on the two playful replies minus that on the two serious replies. Require swapping changed turns to reduce this difference more than swapping unchanged turns in a majority of the 40 scenarios after averaging the three fits, and on average for at least two of the three seeds.

Do not search over layers, positions, regularization, folds or thresholds. If a requirement fails, leave the reserved test unscored. A pass qualifies the method only for a frozen test using the original reader as the control. Do not use either external ranking to choose a classifier.
