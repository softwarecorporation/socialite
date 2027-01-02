# What might the speaker have felt?

The [writer question](voices.md) counts current feelings and excludes events alone. It missed 263 labels on a [sample of 256 comments](comments.md). The [BRIGHTER instructions](https://arxiv.org/html/2502.11926v4#A3.SS1) allow readers to infer what a speaker may have felt from a factual description. They don't ask for a reaction in the reader or another character. Does asking the local decoder about that judgment work better?

## Keep human material local

Use the existing frozen 4-bit decoder. Ask about each of the five English emotions twice. Describe the specific feeling and ask whether it comes across in the speaker's account. Reverse the letters for present and absent. Use the sum of the two present scores minus the two absent scores, with zero treated as absent. Both orders together are the only candidate. Keep each single order as a control. No training, calibration, examples, retrieval, or explanations. The question changes several things at once, including the definitions, tense, length and answer labels. A gain won't isolate any one of them.

Give every reader the same complete messages. Check all 6,400 prompts, the token limits, the decoder revision, the English release, and every classifier's score file and order. Stop on any mismatch. Use [all four existing rules](within_group.md) for each of the eight classifiers. Keep their original cutoffs from GoEmotions. A classifier needs one reading per message. The two-order questions need ten. Report the extra cost in readings. Use these data only for local research. Publish aggregates only. Keep every text, identifier, rating, prompt and individual answer off the site and out of version control.

## Separate the two samples before reading any answers

Repeat the same permutation of 5,528 rows as the earlier writer check, using NumPy's default generator and seed 1776. Keep positions 1 through 256 for a secondary replay. To form the main sample, walk the remaining permutation and take the first 384 rows whose normalized text didn't occur among the original 256. Keep duplicates within the new sample, with all original ratings. Don't look at labels to select comments. The new questions have never run on either sample, but the 32 classifier rules have already run on this full panel. This is a follow-up, not an untouched dataset.

Use the main sample for the comparison with classifiers. On the secondary sample also compare against the existing two-order writer question. Verify its decisions and the 16 previously reported classifier results before accepting this replay. Don't select questions or cutoffs from the results of either sample. Keep both sets of results even if only one looks favorable.

## What counts as a gain?

Measure macro F1 across all five emotions. Also count exact sets, micro F1, extra and missed labels and the true positives per emotion. Resample 25,000 times per sample, seed 1776. Keep every copy of a normalized text together with all readers' decisions. Give 95% ordinary and simultaneous percentile intervals for the difference in macro F1, adjusting both tails by the number of comparisons on that sample (34 main, 35 replay). Keep absent groups at zero F1 if the denominator is zero.

Count a lead against any one rule only with a positive simultaneous lower bound. Count a lead over a classifier only with a lead over all four of its rules. To justify another test, also require leads over the local maximum and noisy OR on the main sample, more exact sets, at least as high micro F1 and no extra false calls relative to the maximum. For the narrower comparison with the writer question, require a lead and more exact sets on the replay. Neither decision changes the packaged reader or turns a judgment about the speaker into a fact or permission to act.
