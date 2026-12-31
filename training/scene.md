# Which person has which reaction?

A lantern goes out. The campers can finally see the stars. The caretaker starts patting his pockets for the spare matches. Calling the whole scene happy or frightening loses a distinction. What changed for each person?

## The same event can prompt two readings

[CHIARO](https://github.com/cincynlp/Chiaro/tree/a1a3616dd88ba68b7e15087052116987aa06e151) by Divyesh Bommana, Mohammad Saim and Tianyu Jiang supplies 1,000 English scenes and two roles per scene. GPT-5.2 generated the scenes from Reddit narratives. Two annotators labeled the reactions and resolved disagreements together. We use the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) release locally. We turn each scene into two questions and publish aggregate results. We don't fetch source posts, send scenes to a service or train on other readers' answers.

Keep both roles in the same official split. Use the 800 training scenes to fit a head, the 100 validation scenes to select it and the 100 test scenes once for comparison. Use `human_gold_a` and `human_gold_b` throughout. The [original training study](https://github.com/cincynlp/Chiaro/blob/a1a3616dd88ba68b7e15087052116987aa06e151/training/README.md) scored the emotions the generator aimed for. Those scores answer a different question.

## The model doesn't get the answer lists

Ask the same frozen 4-bit Qwen3.5-9B once per role. Give it the scene, the person of interest and the other person. Exchange the two roles for the second question. Use the same ten choices in alphabetical order every time. Exclude identifiers, source option order, the generation target, polarity hints and annotations. Read the ten letter scores and the final token's normalized state at block 26. Check each letter adds a distinct token and compare samples with separate decoder calls. As in `emotions`, store the normalized state in half precision. Keep the answer scores in single precision. Convert both to double precision before fitting or scoring.

Use the ten scores after subtracting their within-question mean. Compare four fits:

* **Answers:** the target's ten scores and the other person's ten scores.
* **One person:** the target's state and ten scores.
* **Both people:** the two states' mean and signed half-difference, then the target's scores and the other person's scores. Swapping the roles must swap the predictions.
* **Shared scene:** the two states' mean and the two sets of scores' mean. This control sees both questions but cannot distinguish the roles. It cannot become the candidate.

[Wegge et al.](https://aclanthology.org/2022.nlpcss-1.3/) compared marking the person with treating every person alike. [Maiya et al.](https://aclanthology.org/2025.acl-long.444/) used differences between model states to judge preferences between answers. Here we keep the mean as well. A detail shared by both questions can still help distinguish joy from relief.

For each group, standardize coordinates on the training split using sample standard deviations floored at 0.0000001. Divide by the square root of the group width times the number of groups, both inside the root. Fit a ten-class linear map with double precision L-BFGS from zero. Minimize summed cross-entropy plus half the squared norm of weights and biases times a penalty of 1, 0.1 or 0.01. Check the gradient and the exported scores. For each fit choose the penalty with the best ten-way validation macro F1, breaking ties by complete scenes and then stronger regularization. Choose among the first three fits the same way, preferring the smaller head on a tie in both scores. Freeze the choice before opening the test results or outside predictions. Report controls even when they win.

## A five-way answer gives away part of the problem

Each scene has one positive and one negative reaction. The published comparison gives each person the five options of the right polarity. Use these option sets only to restrict the ten scores after inference. Also show the unaided ten-way decisions separately. In both cases compare against the same decoder's direct answer and the original Socialite classifier on the scene. Count people correct, scenes with both right, missing answers, and macro F1. Average F1 over all ten emotions, assigning zero to an absent class. The two-person task forces a choice. It cannot show that either person feels anything, rule out mixed feelings or establish a need.

Re-score the authors' eleven archived prediction files on precisely the 100 test scenes, using decoded emotion names. Reject ambiguous or duplicate matches. Join on normalized sentence and role, never by row position, option letter or reference emotion. Count missing answers as misses in the primary score and report coverage and answered-only scores. These are published runs, not fresh API calls. The outside models lacked our in-domain fitting, and the language models answered jointly.

Compare differences in five-choice macro F1 with 50,000 paired bootstrap samples of 100 whole scenes, seed 1776. Recompute F1 each time with both people and every reader together. Report ordinary 95% intervals and Bonferroni intervals over all comparisons to the selected head. The intervals reflect variation among scenes for fixed models, not different training sets or reruns. Use the same draws for a separate ten-choice comparison among local readers. [Bestgen](https://aclanthology.org/2022.lrec-1.640/) explains why the difference matters.

The primary comparison is with untrained local Qwen under the published five-choice rule. Require a positive ordinary lower bound, more complete scenes and a higher ten-way macro F1 before treating the fit as an improvement. Require a positive adjusted lower bound to claim an advantage over any other reader. No change to `signals`, `emotions`, memory, or consent follows from the score.
