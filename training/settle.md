# When two readings disagree, can the classifier decide?

On the [384 comments](perceived.md) the same speaker question scored 64.00 macro F1 with “present” first and 55.69 with it second. Adding the scores in both orders gave 61.08. We know those results. Test one alternative on those comments and the earlier 256. Both samples are replays. Neither supplies training data or a new cutoff.

## Give the trained classifier one vote

Use the two stored answers per group. A positive present-minus-absent margin is a vote for present. Ties count as absent. If the answers agree, keep that answer. If they disagree, use the [noisy OR rule](within_group.md) on the same 9B model’s 28 emotion scores. The five thresholds come from GoEmotions development. This equals a majority vote among three correlated decisions. It uses no outside reader and never treats the votes as independent.

Keep both single orders, the original sum of margins, all 32 classifier settings, and on the 256 comments the original writer question. Verify every published count before comparing. The speaker questions take ten readings per message. The proposed tie breaker costs one more reading on a message with any disagreement. Report how often it is needed, how many group decisions it changes, and which fixes and new mistakes it causes. For context report correct decisions within disagreements for both single orders, the earlier sum, and the tie breaker. No other rule gets selected.

## Keep the two replays separate

Repeat the two samples, groups, five labels, scoring and paired resampling from the [speaker question](perceived.md). Use 25,000 draws of normalized texts per sample, with all readers and copies kept together and seed 1776. Report ordinary and simultaneous 95% percentile intervals on the difference in macro F1, adjusting both tails over 35 comparisons for 384 comments and 36 for 256. Also count exact sets, micro F1, extra and missed feelings. Neither sample measures personal truth or consent.

Count a lead over a setting only for a positive simultaneous lower bound. Require all four settings for a lead over a classifier. To justify testing on fresh data, require leads on the 384 against the summed question, both single orders and the classifier’s noisy OR and maximum. Compared with the summed question on 384, also require more exact sets without lower micro F1, more extra labels or more missed labels. On 256 require nondecreasing macro F1 and exact matches relative to the sum. No change to the packaged reader. Report only aggregates and keep source comments, human labels, per-message scores and individual decisions local.
