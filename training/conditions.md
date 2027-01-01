# Would they choose it? Can they avoid it?

Someone would rather not hire a van. The lockers have to reach the hall by six. A neighbor offers a truck. Does the speaker need the van? That depends on whether the truck can get there in time. “I don’t want to” leaves that question open.

This exercise gives the reader **a person, a goal and one option** along with a passage. Ask whether the person favors that option, would rather avoid it, or has expressed neither view. Separately ask whether that person must use it to reach the goal, has another workable route, or lacks enough information to tell. Record what the passage establishes. Silence about an alternative doesn't establish a requirement. A goal doesn't establish enthusiasm for any particular way of reaching it.

## Change the circumstances without changing the person's wishes

Use eight independent [writing sessions](condition_writers.md), six situations each. In every situation hold the goal and opening fixed. Cross the three attitudes with the three types of access evidence. Read all nine versions individually, each in a fresh context. Alternate which fact comes first by situation and reverse the order for every other writer. All nine versions of each situation keep that order. The reader sees the passage, person, goal, option and one question. It never sees a case number, key or another version. All 432 passages are new fiction. Have separate readers check that all combinations make sense. Resolve ambiguous language and check overlap before running a model. Never replace an example in response to a prediction.

The distinction between a wish and a requirement follows [Baker et al., Figure 2](https://aclanthology.org/L10-1309.pdf). We keep both answers instead of taking the first applicable one. [Essential Step Detection](https://aclanthology.org/2023.emnlp-main.246/) asks whether failure of a step implies failure of the goal. The [Heuristic Override Benchmark](https://huggingface.co/datasets/yubol/Heuristic_Override_Benchmark) includes versions that remove a constraint. None of these sources supplied text, labels or weights. Our unresolved case distinguishes a missing fact from a known alternative.

## Read the same message three ways

Give the frozen four-bit Qwen3.5-9B a preference question, a requirement question and a question about what happens without the option. Only the last question reverses the polarity of the first two answer positions. Keep uncertainty in the third position. Read the three single-token letter scores and the same unit vector at block 26 in each pass. Check an independent calculation on the first question of every 64. No outside predictions, user profiles, author names, later messages or chat history enter the fit.

Compare the direct and reversed answers without training. Check how far word choice alone gets us. For this control, fit separate linear classifiers for preference and necessity. Use the presence of case-folded words and adjacent word pairs within the passage, name, goal and option. Keep terms found in at least two distinct training situations. Repeated versions of the same situation count once. Treat each set of word features as one group.

For the following fits, train one three-way linear readout for preference, using the first question’s state and centered letter scores. These five readers share it. Train a separate three-way readout for necessity, using:

1. The direct question’s state and centered scores.
2. The reversed question’s state and centered scores.
3. The two sets of centered scores without either state.
4. Both full questions, but shuffle the reversed reading across training passages using seed 1776 plus the zero-based fold index. Don't shuffle at prediction time.
5. Both full questions, correctly paired. This is the only candidate.

Use the [existing linear fit](scene.py) with penalty one. Standardize each feature group within training only. Divide again by the square root of its width times the number of groups, both inside the square root. Minimize the sum of cross-entropies plus half the sum of squared coefficients including the intercept. Initialize at zero and reject any fit with a maximum absolute derivative above 0.0001. Do not tune the penalty or a threshold. Break ties in the original question order for untrained answers and in label order for trained predictions.

## Keep every version of a situation together

Hold out one whole writing session at a time. This excludes all 54 versions from a setting and its author. A model family can still contribute to several sessions. Count how often both answers match. For each fixed attitude, count all three versions correct only if both decisions match under every constraint. Repeat with the constraint fixed. Report complete nine-version sets, confusions, unsupported wishes and requirements, missed positive answers, and changes on the fixed field. Never count 432 independent situations. Draw 50,000 paired samples of the eight writing sessions with seed 1776. Report descriptive percentile intervals on the gap in complete readings, adjusting for all seven comparisons. Repeat each difference with one session omitted.

Require more complete readings and at least as many complete constraint triples as both untrained questions and the trained direct question. Against each of those controls allow no more unsupported positive claims, no more missed positives and no loss on unresolved cases, separately for each field. Require more complete readings than the words alone and no fewer than each remaining control. Only call the second question helpful if the combination beats both single-question fits and the shuffle with positive simultaneous lower bounds. A calibration gain alone wouldn't show that a second question helped.

A pass permits a new, blinded comparison. First fit on all eight sessions, fix the data, weights, prompts and scoring code, then commission 48 unrelated settings from eight new writing sessions. Vary access in groups of three with a fixed preference. Require fresh, independently phrased notes, with no reuse of the training format or settings. Give each new session of an outside reader only one version of each situation. Use the same direct questions, information and choices. Include the untrained, direct and reversed controls. Count missing or malformed decisions as errors, and record unavailable readers separately. Keep the primary measure of both answers right and repeat the group analysis. Do not promote using the training exercise alone. Neither question can find an unmentioned goal, establish someone's true wishes, supply consent, change a record or authorize an action.
