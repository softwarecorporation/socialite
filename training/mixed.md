# Does the reader find both feelings in one comment?

The main comparison scores one label at a time. It could credit a reader that finds excitement and nervousness in different comments, but never together. This diagnostic uses the same frozen predictions, after the primary GoEmotions test. It cannot choose a model, change a cutoff or count as an independent test.

Keep comments that received at least two non-neutral labels under the original two-vote rule. A neutral label alone, or alongside one named emotion, doesn't qualify. Count the comments where each reader selected every reference label and no other label. Count separately those where it found them all with extras, missed some, or found none of the named emotions. Keep **all 28** decisions, including neutral, when checking an exact match. A reader can give several labels to every comment. To show the cost, also count how often it predicts two or more non-neutral labels on the remaining comments.

Report counts for all eight classifiers. Check each classifier's revision and prediction digest against the original study. Do not export any comments, author metadata, annotator records or per-comment decisions. Two labels can reflect different readers' judgments of the same sentence. They don't establish what the writer felt or whether any single rater agreed with both.
