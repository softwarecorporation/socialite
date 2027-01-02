# Does the writer mean it now?

The same first-person line can be a character’s speech, an old reaction or something the writer means today. Holding that line fixed removes a shortcut. A reader that looks only at the quotation has to give the same answer to two messages that require different answers.

In [the earlier comparison](holder.md), a control that offered four choices and used five cutoffs solved 38 of 40 situations. We selected that rule **after** seeing those results. The 38 is a reason to test it again, not independent confirmation. This is the next test. We fix the candidate, contrasts and acceptance rules before asking for new stories. Keep the [writing instructions](quoted_writers.md) with the data.

## Keep every word inside the quotation

Eight new writing sessions supply one story per feeling: anger, fear, joy, sadness and surprise. Each story crosses two changes. Change the frame around an identical quote to change whether the writer expresses the feeling now. Separately change a named companion’s reaction, which should leave the answer about the writer alone. Combine both versions of each change. This gives 40 stories and 160 messages.

* **Speaker** changes whose words they are. The other speaker is distinct from the companion.
* **Time** contrasts a feeling that has passed with a current one.
* **Performance** contrasts a fictional or performed line with a sincere one.
* **Possibility** contrasts a response to an unrealized scenario with an actual reaction.

Use ten stories per frame, two per feeling in each frame. Half the quoted lines name the feeling. The others convey it indirectly. Keep all four versions natural. Inspect them together before prediction. Resolve ambiguous or inconsistent cues, check normalized duplicates and lock the messages. Do not edit a case because a reader missed it. The intended answers come from commissioned fiction, not human ratings.

## Repeat the old readings without learning from the stories

Give each reader one named group and the full message. Judge the writer’s own current feeling, not the truth of the quoted line, whether it contains a feeling word or whether anyone in the scene feels it. All local rules use the same frozen 9B model. Reuse both questions, their reversed orders and [the 60 calibration messages](../data/affect/sharing_calibration.tsv). The only candidate is the four-choice question with the original group cutoffs. Keep the maximum, both raw questions, calibrated binary question, equal sum, two single fits and joint fit. Use the original [scoring rules](holder.md#fit-one-decision-from-two-readings-of-the-same-model) for all nine. Never tune on the new writing or on outside answers.

Use the same outside readers as before: GPT-6.2 Astra, Claude Opus 5.5 and GLM 5.3. Give each four independent packets with one version of each story per packet. Shuffle with the `quoted` key, separately from the earlier comparison. Keep first answers only, no feedback or answer key. Count an invalid or absent line as wrong and report incomplete packets without a score. Outside readers get batches of 40. Socialite gets one message at a time. Inference budgets and system instructions differ. Only the new fiction can leave the machine.

## Count a story only when all four answers are right

The primary outcome is complete stories out of 40. Count individual decisions and complete stories by writing session and frame. Count false claims about the writer when only the companion of the two reacts, misses when both react and flips when only the companion changes. A missing or malformed line fails its pair and story. Track whether the reader correctly changes its answer across both frames with each companion reaction held fixed. Those 80 changes are distinct from the 80 pairs in which the answer should stay fixed.

Use the [same paired intervals and omissions](holder.md#test-the-whole-situation) as before, with eight local comparisons and up to three outside comparisons. Also enumerate the 256 ways to exchange a reader and the candidate within whole writing sessions. Report the fraction with an absolute gap at least as large as the observed one. Treat this as a sensitivity check under exchangeability. Sessions from related AI models need not be independent. The intervals don’t account for earlier experiments or variation in the calibration sample.

To count a lead, require a positive simultaneous lower bound, a positive difference after dropping any one session, at least as many individual answers right and a two-sided exchange fraction of at most 0.05. For an outside reader require at most 0.05 divided by the number of complete outside readers. To justify a further trial against the two packaged alternatives, require leads over both the maximum and binary question, no more false claims, shared misses or flips than binary, and at least as many correct context changes. Credit the cutoffs only with a lead against raw four choices. Credit the question format only with a lead against calibrated binary. Do not substitute a winning control or change a default. A correct answer is not a verified fact about a person or permission to act.
