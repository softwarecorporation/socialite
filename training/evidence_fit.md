# Can the reader learn which claims to leave open?

“They put Noa on the flight to Cork.” Did Noa ask for it? A seat assignment alone leaves both answers possible. On [144 earlier passages](preferences.md), our trained reader got the direction right 93 times out of 96 when we told it an opinion existed. It also supplied a preference in 22 of the 48 passages that left it open. The first result uses the answers and isn't an achievable score on its own.

Try learning the difference between evidence and circumstances without changing how the reader chooses a direction. The original classifier learned from 432 separate passages. Keep it fixed. Use the 144 passages as **development** now. They contain corrections, reported speech, obligations and choices between viable options. Don't use outside predictions, author names, story identifiers, other versions of a passage or the key at inference.

## Give each decision its own job

Keep the first [preference question](conditions.md) and its trained `combined` classifier. When reporting a preference, use whichever of its first two scores is higher. A tie leaves it unclear. In a separate pass ask the first [evidence question](basis.md) in all four rotations. Read the unit vector from block 26 and the four letter logits in each pass. Restore the original answer meanings before averaging scores. Center the four scores within each passage. Average the four state vectors without renormalizing them. The direct view has 4,096 state values and three centered scores. The evidence view has 4,096 state values and four centered scores.

**Candidate:** learn to distinguish an open passage from one with a preference, using both views. Each of the two views contributes its state and score groups. The classifier sees one record per passage, not one per prompt. Use the [original standardized softmax fit](scene.py) with unit penalty. To give the two classes equal influence, include each open passage twice in the fitting rows only, including for normalization. Prefer an open answer on a tie. One deployed reading would take five passes of the same 9B decoder and two linear classifiers. No other model supplies features.

Use eight folds. In each, keep all 18 passages from one writing session out of every fit and normalization step. The seven other sessions supply 84 supported preferences and 42 open passages. Use identical folds for:

* A three-answer classifier trained on the direct view, and one trained on both views. Give each of the original three classes its 42 examples once. Each decides the direction itself. These check how much the new training examples alone help.
* A separate open decision on the direct view only, on the evidence view only, and on just the seven answer scores of the two views. Keep the same trained direction. These isolate whether a second question and 8,192 state values are worth using.
* A control that shuffles the evidence view across training passages before duplicating open passages. Keep the state and scores together. Use the original evidence at prediction time. Use NumPy's default generator with seed 1776 plus the index of the held-out session, counting from zero.

Keep the original question and the two trained readers from the [independent test](preferences.md), the two stronger reminder controls and the untrained four-way evidence rule from [the separate prompt test](basis.md). Also try that untrained rule with the fixed trained direction. Compare all on the same 144 passages. This is a new training study. No earlier result changes and we don't treat the old test as fresh.

## Require a useful margin before asking for new writing

Report complete situations, individual decisions and the full confusion tables. Use [the original paired resampling](preferences.md) on whole sessions. Adjust intervals jointly across all comparisons. These describe the observed answers conditional on fits with overlapping training data. They don't measure the variance of retraining. Report what happens when each session is left out of the scores in turn.

To qualify for an independent test the candidate must solve at least 32 situations, get at least 124 individual passages right, guess at most ten times on open passages, recognize at least 45 wishes and 42 aversions, and reverse at most three preferences. Require strictly more complete situations than the original question, both original trained fits, the two reminder controls, the direct three-answer refit and the shuffled control. Against each of those require at least as many individual answers correct, fewer guesses, and no more unsupported wishes or aversions. Require the lead in complete situations over each original trained fit to survive omitting any session. Don't advance if any new, unshuffled control gets as many situations and individual decisions right with no more guesses or reversals.

A pass permits freezing the candidate and controls on all eight sessions before requesting new unrelated situations. It doesn't establish that the architecture helped, identify a need or change any user's memory. To attribute a gain to a specific change, require a positive adjusted lower bound against the control missing only that change on a fresh comparison, with no more guesses or reversals.
