# Does this look like the writing the classifier learned from?

The original classifier learned from short comments. The writer question asks about one person's reaction explicitly. [Averaging](averaging.md) makes them compromise even when one answer fits the message better. Here we try to tell when the message is unlike the original comments. This is an experiment with the same decoder, not a claim that we can detect all unfamiliar writing.

## Fit without using any fictional writing

Use the normalized block 26 state at the end of the [writer question](focus.md). Compare it with the 1,024 stored states of the writer classifier's training comments. Do not use their labels. Take one minus the fifth largest cosine similarity as the distance. For the 2,312 human development comments compute the nearest-rank 95th percentile of this distance. If a new message is farther than that cutoff, take the writer question's uncorrected answer. Otherwise take the original classifier's strongest of the same eight labels. Use strict inequality, so ties stay with the original. Keep the anchor states local and never publish comment text, nearest neighbors or per-comment scores.

[Sun et al.](https://proceedings.mlr.press/v162/sun22d.html) used nearest neighbors to recognize unfamiliar inputs in image classification. We chose five neighbors in advance to reduce reliance on any one comment. We do not search for the best neighbor count, label distribution or cutoff. The cutoff only controls how many development comments change hands. It need not work for a different sample, or even predict a better answer.

## Check for a shortcut

Compare with taking the original answer every time, taking the writer question every time, switching on whitespace word count above its development 95th percentile and the two earlier probability averages. Check whether a change helped on each of the two fictional panels as well as on human comments. Count switches, corrections, losses, both-wrong disagreements, false emotions and missed feelings, and report the original per-label denominators. Report the perfect-choice ceiling as a bound, never as a model result.

Use the same acceptance conditions as the averaging study, also requiring better mean and minimum accuracy than the length shortcut and calibrated average. Count a mean only after giving each panel equal weight. No data source ID, split-wide statistic or future decision may enter prediction. The evaluation texts have all been used before. Even a pass would need replication on fresh writing. Do not change the local commands or turn this decision into evidence about anyone.
