# When does the same news change a person's mind?

Two people see the same timetable. One is trying to get somewhere before the last bus. The other needs to stay at the station until a relative turns up. Even knowing what each wants, we can't tell how the new times will affect them until we see the schedule.

This is a training study for one named person's likely reaction to news. A reader gets a short story and a name. It can choose **relief, worry, pride, disappointment, gratitude, anger or unclear**. “Unclear” means the story doesn't favor one of the six reactions. It does not say the person felt nothing. The task cannot establish how a real person feels.

## Neither part of a story settles it

Use eight separate [writing sessions](fortune_writers.md). Each contributes six situations. Cross three openings with two endings in every situation. Two openings describe different personal stakes. In the four resulting stories, changing either the opening or the ending reverses which reaction fits. The third opening leaves the person's interest open, so neither ending settles the answer. Have separate readers check the combinations. Resolve ambiguity before any inference. Reject repeated stories and check against the earlier writing and training sources. Use no real notes or outside answers.

There are 192 directed stories and 96 deliberately unresolved ones. Each of the six reactions occurs 32 times. A single part can suggest a type of concern or a writing pattern without identifying the answer. [Schäfer and Klinger, Table 6](https://aclanthology.org/2026.lrec-1.757/) found that a backstory could carry much of the signal in their generated cases. Keep both a backstory-only and a news-only control here. Neither can solve all four directed versions if the exact same input gives the same output.

## Ask about consequences without throwing away the story

In [Hofmann et al., Table 5](https://aclanthology.org/2020.coling-main.11/) a pipeline using predicted appraisals trailed the text model. [Debnath et al., Tables 1 and 6](https://aclanthology.org/2025.conll-1.16/) reported a gain when including appraisal information with text on their task. Do the additional questions help on different stories? We use our own questions and writing, not the papers' data, answers or weights.

Use the pinned four-bit Qwen3.5-9B locally. Give it each story independently without a version, author, boundaries between story parts or another answer. Read three questions in fresh contexts: the likely reaction, whether the news goes the person's way, and what is at stake. Keep the last token's unit vector at block 26 for the first question. Take the one-token letter scores for all three questions, centering each set within the story. Form a fourth set of 12 numbers by multiplying each of the three direction scores by each of the four stake scores. They let the same news count differently for someone awaiting a result of their work or depending on someone else.

* **Question:** take the highest of the seven reaction scores, without training.
* **Rule:** combine the two other answers without training. Risk gives relief or worry. Own work gives pride or disappointment. Another person's treatment gives gratitude or anger. If either answer is open, return unclear. This rule encodes the writers' contrasts and may not hold elsewhere.
* **Direct:** train on the state and seven reaction scores only.
* **Appraisals:** train on direction, stake and their products alone. No state or direct scores.
* **Additive:** train on the direct features and both extra score groups without products.
* **Shuffled:** use all five groups but move the three appraisal groups together to a different row order in training, using seed 1776 plus the zero-based fold index. Use the correct pairing at prediction time.
* **Together:** train on all five groups in the correct order. This is the only candidate. Fit the same method again with just the opening and just the ending, training on the corresponding partial stories too.

Fit a seven-way [linear classifier](scene.py) for each trained reader. Standardize on training alone. Divide each standardized coordinate by the square root of its group's width times the number of groups, both inside the root. Minimize summed cross-entropy plus half the squared norm of coefficients and intercepts. Start from zero, reject a maximum absolute derivative above 0.0001 and break ties in listed order. Don't choose a cutoff or a penalty from the scores.

## Hold out every story from one writer

Fit on seven sessions, predict the eighth and rotate. Hold out all versions together. Count a situation as complete only for **four correct changes of fortune and two correct decisions to withhold a feeling**. Also count complete four-story reversals, individual answers, false feelings, unwarranted abstentions, each confusion matrix and all eight session totals. Resample whole writing sessions together across readers for 50,000 draws with seed 1776. Give ordinary and Bonferroni-adjusted 95% percentile intervals for the difference in complete situations and show the results of omitting each session. These are descriptive checks with few writers and overlapping training sets.

To proceed, require more complete situations and more correct individual answers than the untrained question and fitted direct reader, with no extra false feelings or lost complete reversals against either. Require more complete situations than shuffled and at least as many as every other control. Only credit the interaction if the adjusted lower bound against additive is positive. Don't treat the writing format as evidence of generalization.

If these checks pass, fit on all eight sessions. Freeze the weights, prompts, score and baseline before commissioning any test stories. Use eight fresh writing sessions, unseen situations and different phrasing. Include uncertainty from missing outcomes as well as missing stakes. Ask outside readers the same direct question on separate packets. Never give any model both sides in the same context. Count missing and malformed answers as errors. Show all implementations, including the untrained rule. A gain here can't change `signals`, establish a fact about a user, grant consent or write a memory.
