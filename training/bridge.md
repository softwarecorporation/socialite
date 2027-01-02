# What fact would settle the question?

The lift works, but nobody has measured the doorway. Can a loaded crate go through it? A proof that the ramp is essential needs a fact about the lift. A proof that the lift is a substitute needs one too.

The [substitute check](routes.md) called 103 options essential. Only 84 were. [Training against the hardest mistakes](priority.md) didn't meet the original targets. Can the same local reader tell which of these 103 conclusions would require an assumption? We know the earlier results. This is another development experiment on the same 432 passages.

[ABED, §3](https://aclanthology.org/2026.emnlp-main.2193/) looks for missing assumptions under a claim and its opposite. We borrow that question. We don't generate proofs, ask a symbolic solver to check them or use that paper's examples. This experiment doesn't reproduce the full method.

## Check both conclusions independently

Take all and only the 103 passages where the six named orders previously agreed the option was required. Select them from the published decisions, never by correctness. Don't show the previous answer, the other passage versions or either answer key to the reader. Keep the other 329 decisions exactly as they were.

Give the same 9B model two conclusions in separate contexts. One says every way to meet the goal requires the action. The other says there is a workable way without it. Both the candidate and its control take four readings per selected passage, in addition to the original six. Reverse the Yes and No letters for each conclusion and average the two Yes-minus-No margins after undoing the reversal. A positive margin supports the conclusion. Treat exact ties as insufficient support. Count ties and disagreements. Report the actual input token totals as well as the number of readings.

* **Direct check.** Ask whether the facts in the passage support each conclusion. This controls for asking about the two conclusions separately and using four more readings.
* **Missing premise.** Ask if the argument for each conclusion is complete without supplying an extra fact. The passage, claims, common instructions, answer choices and number of questions stay fixed. Only the question about support changes. Only this version can advance.

Keep a requirement only if the first conclusion alone has support. Report an alternative only if the second alone has support. If both or neither have support, leave the answer open. Keep the four scores and the classification of every selected passage. A tie in one question doesn't decide the other.

## Count what the extra questions cost

Score all 432 decisions. Report genuine and false requirements, false alternatives, open cases recognized, exact triples, changes under a different preference, and the confusion tables. For the 103 claims, report both, neither, essential only and alternative only, by true status. Count how many of the 84 real requirements were lost and how many of the 19 unsupported requirements remain. Compare against the earlier agreement, both original questions, both calibrated fits, the harder ranking fit and the new direct check. For recall, accuracy and false requirement rate among the 288 non-required passages, resample eight whole writing sessions 50,000 times with seed 1776. Report ordinary and simultaneous 95% paired intervals across seven comparisons per measure and differences after omitting each session. For false claims a negative difference favors the candidate.

Keep the targets of 72 genuine requirements and at most seven false ones. Also require no drop in correct answers or complete triples and no increase in false alternatives against the original agreement and the direct check. Require positive adjusted lower bounds for recall and accuracy against both original questions. Don't advance if the simpler direct check finds at least as many real requirements with no more false ones. Only credit the missing-premise wording with reducing false claims if the adjusted upper bound against the direct check is below zero with no loss in genuine requirements. A pass permits an independent test, not a change to the note reader. A failure rules out this procedure, not all approaches to verifying a requirement.
