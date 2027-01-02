# What would this person choose now?

“I volunteered to do the accounts last year. I’ve asked to be left off the rota this time.” A plan can change. The treasurer might still need help. Neither fact tells us who volunteered this year.

The [first experiment](conditions.md) improved preference recognition on its own development exercises. It also invented too many requirements. This follow-up tests **only the preference decision** on new writing. We chose this question after seeing the earlier results. A strong score can't qualify the joint reader, settle whether an option is essential, or authorize a memory write.

## Fit once before asking for new writing

Use the original 432 passages from eight sessions and the same frozen, four-bit Qwen3.5-9B. Retain the person, goal and option as given. Ask the unchanged preference question once per passage. In order, the choices are: would like to use the option, would rather avoid it, and neither preference established. Keep these five readings:

1. The highest of the three answer scores, with no training.
2. A fit using words and adjacent word pairs from at least two training situations.
3. A fit using just the three scores, centered within each passage.
4. A fit using just the unit vector at block 26.
5. The original preference fit on the vector and scores together. This is the only candidate.

Use the [same training method](scene.py) throughout. Standardize each group on the 432 passages, divide by the square root of its width times the number of groups, and fit the three classes with unit penalty. Break ties in question order. Keep the weights local. Freeze their digests, the training set, the question and the scoring code before commissioning the test. Give no test writer an example, a reader response or a training story.

## Test changes of mind and changes of speaker

[PrefEval, Figure 9](https://arxiv.org/html/2502.09597#S3.F9) put the target preference later in a conversation than a conflicting one. [LongMemEval](https://github.com/xiaowu0162/LongMemEval#-dataset-format) tests updates and questions that can't be answered. We vary which fact comes last and who it describes. We use no examples from either benchmark. This is a test of short passages, not of retrieving an item from a long history or putting a preference into practice.

Ask eight new [writing sessions](preference_writers.md) to supply six situations each in unrelated settings. For each, the person, goal and option stay fixed. One version supports each of the three answers. The six tasks are a correction, a change of speaker, an external constraint, a change of circumstance, a voluntary choice and quoted speech. Require an independent review of ambiguous wording, separation from earlier text and a check of all model inputs before scoring. Do not change a story after a reader sees it.

Use three separately shuffled packets. Each has one version of each situation and no information about the writer, task, earlier version or key. Each reader gets the same information, question and three choices. Ask the twelve [previously requested readers](stakes.md) in fresh sessions through existing connections. Local inference sees one passage at a time. Outside readers can see other questions in the same packet and have their own instructions and budgets. Record first decisions. Count missing, duplicate and invalid decisions as mistakes. Record sessions that couldn't run separately. Don't fill a gap with a different version or choose a second attempt over a poor answer.

## Count an update only if all three decisions match

The main measure is the number of complete situations out of 48. Also count individual decisions, reversals between favor and avoid, unsupported wishes and aversions, missed preferences, guesses when the passage is open, invalid answers, and the full table of answers. Show results for each type and writing session. Draw 50,000 paired samples of eight writing sessions with replacement using seed 1776. Give ordinary and Bonferroni-adjusted 95% percentile intervals for the gap in complete situations. Report all omissions of one session. Adjust across four local comparisons and separately across all completed outside comparisons. These intervals describe the eight sessions, which may share a model family and writing style.

To conclude the fitted reader improved on asking directly, require a positive adjusted lower bound and a positive gap with any one session omitted. Require more correct individual readings and no increase in unsupported wishes, unsupported aversions, opposite readings or guesses about open passages. It must also solve more situations than the words alone. To credit **both** kinds of features, require a positive adjusted lower bound against each separate fit. Count any outside lead separately and require a positive adjusted lower bound for that claim too. Don't infer equivalence from a small gap. A successful experiment still can't infer an unmentioned wish or permission, or replace the open-ended `signals` reader.
