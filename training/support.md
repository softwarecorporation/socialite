# Missing evidence is different from a refusal

“I asked for a quote from the movers. My sister would rather drive the van.” We know what the sister prefers. We don't know whether the speaker wants to hire the movers. And even a strong preference for the movers wouldn't tell us whether the van will do.

Only run this follow-up if the [first comparison](conditions.md) doesn't qualify. Keep its eight writing groups and all 432 passages. This is a second development experiment on those groups. No answers from new writing enter either fit.

## Test each claim separately

The [binary DeBERTa model](https://huggingface.co/MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary) groups contradiction with missing evidence. Testing only “they want this” wouldn't tell us which one we saw. Instead ask the local decoder four independent questions. Does the passage support a wish for this option? A preference to avoid it? A need for it? Another workable route? Avoidance is a positive claim in its own right. Missing evidence for a wish doesn't establish avoidance.

[Ghosal et al., Table 3](https://aclanthology.org/2022.emnlp-main.691/) found that training on individual options improved DeBERTa Large on CosmosQA but hurt it on SocialIQA. [Wang et al., Table 1](https://aclanthology.org/2025.coling-main.390/) found models sometimes accepted distractors even on questions they consistently got right. Count both yes and both no for each pair of checks before fitting. Count both yes as a conflict, never as a correct answer on the untrained checks. Neither paper nor the model supplies examples, labels or weights.

## Keep the three outcomes

Use the original direct question per field. Each check adds the unit vector at block 26 and the difference between the one-token Yes and No scores. Repeat the same three-way regularized fit, normalization, penalty, stopping test and writer holdouts as before. Both fields can still return the third answer. Input groups in order:

| Fit | Groups per field |
| --- | --- |
| First claim | Direct state and three scores, first check's state and score difference |
| Contrary | Direct state and scores, contrary check's state and difference |
| Scores | Direct scores and two differences, no internal states |
| Checks | Two checks' states and differences, no direct question |
| Shuffled | All six groups, with both checks moved together to another training row order |
| Matched | Direct state and scores, first state and difference, contrary state and difference |

Shuffle with seed 1776 plus the zero-based fold. Use the same permutation for both fields. Keep the correct alignment at prediction time. Report all six fits alongside the eight original readers. Keep all three and nine version groups. Compare the matched fit with every other method in 50,000 paired draws of entire writing sessions, with seed 1776 and simultaneous intervals across all 13 differences. Show the results of dropping each session separately.

Only matched can advance. Require more complete readings, at least as many complete constraint triples, no extra unsupported positives or missed positives and no loss of unresolved answers on either field against the untrained direct and reversed readings, the trained direct reading and the earlier candidate. Require more complete readings than words alone and at least as many as every other method. To credit both checks require a positive simultaneous lower bound over both one-check fits, the direct fit and the shuffle. No credit for choosing a fit after seeing its results. An eligible fit still has to pass the independent comparison in the original protocol. Finding a goal in a note and deciding whether to record it remain separate problems.
