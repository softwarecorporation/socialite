# Do any of the writer's own words get lost?

The 28-label reader uses the final token of a question. A reader can get the general subject right and still miss the writer's choice of a word. We test whether common words, pairs of adjacent words and fragments of words carry information beyond the comment's 28 scores. For example, “I want to see it” and “I don't want to see it” share most words but differ in nearby pairs. The extra input is a feature of the same comment, not an external dictionary, another model's predictions or the writer's history.

## Use only training comments to learn the correction

Use the 43,252 [filtered training comments](emotions.md). For each of seeds 42, 43 and 44, take the [epoch-ten predictions](continuation.md) on the training comments the corresponding head had not seen. Keep the checked original labels. Fit the correction once across those held-out training scores. The base that we evaluate on development comments trained on the whole training set. The held-out training predictions may therefore be less accurate than the scores we adjust. Neither development labels nor scores from the public test enter the fit.

Case-fold and split into words including internal apostrophes, and individual punctuation marks. Count a feature at most once per comment. Include adjacent token pairs, and character triples and quadruples within words with a boundary mark at each end. Keep features present in at least ten training comments. Give words and adjacent pairs weight one, and pieces weight one third. Store 64-bit identifiers, not the vocabulary. Include an intercept.

Clip probabilities to [0.000001, 0.999999] and convert to log odds. Add the sum of the active coefficients for each of the 28 decisions, independently. Minimize summed binary cross-entropy plus the sum of squared coefficients including the intercept. Use double precision and report the largest absolute gradient in the original coordinates. Reject any fit with a gradient above 0.001. Refit the same baseline and four alternatives with the same label order and cutoff procedure:

1. Original: no correction. Reproduce the archived scores and all four development metrics for each seed.
2. Text alone: start at the log odds of the training frequencies instead of decoder scores. This control has no seed dependence.
3. Shuffled text: use the candidate's design but permute the training text rows with that seed, leaving scores and targets together. Use the unshuffled held-out text at evaluation. This controls for coefficient count and changes in overall label rates.
4. Words: keep words and pairs but omit the character pieces.
5. Joint: correct the decoder's scores with the matched text including pieces. Only this arm is a candidate.

## Decide on validation before any replay

Use the original five-fold cutoff procedure on the 5,414 development comments. Report macro and micro F1, mean average precision, exact sets overall and exact sets on comments with several labels. Every seed must improve both macro F1 and mean AP against the original and the shuffle. Require mean gains against the original of at least half a point in both measures without a mean drop in micro F1 or multi-label exact sets. Check the gain against text alone separately. Report the difference to words without substituting that control. Do not attribute an improvement to character pieces if the words control already explains it.

These are screening criteria. We have used these development and test sets before. If the joint model qualifies, freeze seed 42 before repeating single-message validation, calibrate only on validation, then replay the original GoEmotions and BRIGHTER comparisons against every reader. Keep the original results, pair by normalized comment, and adjust the family of intervals for all eight comparisons per test. Never describe that as a new blind test or a claim about a particular person's feelings. No change to the production reader until verified on its intended use.
