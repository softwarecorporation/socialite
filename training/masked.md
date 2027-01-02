# Can a reader recover the masked feeling?

The lift stopped between floors. One passenger had feared it would fall. Another had pressed the emergency stop to help someone. A description can suggest relief or pride without ever naming the feeling. Can a classifier learn from the way writers describe **what they expected, what they could control and who was responsible**?

This is a local research comparison on masked accounts. We test agreement with the category that prompted each description. It needn't be the only reasonable reading. Don't use these results or fits to assess people, store claims about them or change permissions. Keep all accounts, identifiers, features, predictions and fitted weights local. Publish the recipe, hashes and aggregate results only.

## Keep the test separate

Use the writer side of [crowd-enVENT](https://doi.org/10.1162/coli_a_00461) from the [BamNLP Emotion Hub](https://www.emotionanalysis.de/datasets/#crowd-envent@writer). Respect its [research use guidance](https://www.emotionanalysis.de/ethics/). Use the released splits, not a reconstruction from the paper. Never send an account to a service. Use only the released masked text as input. Use all twelve categories from the two full checkpoints. The source asks about thirteen: map shame and guilt to one answer and `no-emotion` to `none`. Don't turn a missing output into `none`.

* Train on the training partition only. Exclude normalized matches to either later split. Keep duplicates within training in the same fold. Use the validation partition to choose a fit, excluding normalized matches to test. BamNLP used validation for its thresholds and checkpoints too. Neither side gets credit for a win on validation.
* Reserve the 1,200 records marked `paper_test_set`. Exclude repeated descriptions within this group, matches with the released training or validation text, matches to any of the three official GoEmotions partitions and all [336 earlier accounts](accounts.md). Omit the other 35 test records. Normalize with Unicode NFKC, case folding and removal of everything except letters and numbers for comparisons only. Don't edit model inputs. Require at least 40 examples per final label. Check the original masked panel hash before excluding it.
* The earlier sample covered only seven categories. Removing it changes the class mix. Give counts, per-label recall, mean recall, accuracy and macro F1, never the pooled percentage as a proxy for emotion prevalence. A writer may contribute multiple accounts. The release has no worker IDs. We can't show that different people wrote the training and test accounts or exclude exposure during pretraining.

The [original study, §§4.2–4.3 and 6.1](https://doi.org/10.1162/coli_a_00461) had five people read each of 1,200 descriptions. Those 6,000 judgments concern the same texts. We use the writer's label once per eligible description. The paper reports 4,860 training and 540 validation descriptions. The download assigns 4,822 to `train`, 543 to `validation` and 1,235 to `test`. All 35 additional test records match a description from the original 1,200 after normalization. Twelve match verbatim. We don't count any of the 35 as new evidence.

The [Hub documents the split policy](https://www.emotionanalysis.de/technical-details/). Both specialist cards name the training corpus and seed but omit a data revision and a list or checksum of the rows used. We can verify the split we used and which texts we give both specialists. We can't independently establish their exact training and validation membership.

## Fit one answer per description

Ask the frozen 4-bit Qwen3.5-9B about the writer's own reaction. No examples, gold ratings or example identifiers enter the question. Check every token budget, answer boundary and resumption key. Keep the unit vector from block 26 and the twelve letter logits at the same position, centering logits within each account. The highest logit is the untrained control.

One training question takes 601 tokens. The twelve-choice experiment allows 1,024 tokens so it can keep the entire description. All validation and test questions fit the usual 512-token limit. No local answer uses truncated text.

Predict the writer's 21 event ratings by ridge regression from the state alone. Fit on training accounts with complete ratings only. Center each rating. Standardize each coordinate using the fit subset's sample deviation (floor 0.0000001), divide by 64, and use a unit penalty with an unpenalized intercept. For each training row, predict using the other four of five folds. Assign folds by the first eight bytes of SHA-256 of the normalized text, read as a big-endian integer, modulo five. Predict validation and test values with all training rows that have ratings. Don't clip or discretize these estimates. Repeat with one random permutation of complete training rating vectors **within each training fold**, seed 1776, to preserve their distribution without showing a held-out fold's answers. Keep ratings, even the predicted ones, out of the question.

Train the following single-choice classifiers with the same [penalized softmax fit](scene.py). Standardize every group on the training set and divide by the square root of its width times the group count. Use summed cross-entropy, penalizing coefficients and intercepts by half their squared norm times either 1 or 0.1. Require maximum absolute gradient below 0.0001. Resolve tied class scores in the order on the model cards.

1. The twelve centered scores alone.
2. The 4,096 state coordinates alone.
3. The scores and the state together.
4. The 21 predicted ratings alone.
5. The scores, state and ratings predicted from shuffled training targets.
6. The scores, state and ratings predicted from correctly aligned training targets.

Choose each method's penalty by validation macro F1. Break ties by fewer false feelings on `none`, then more correct answers, then larger penalty. Choose the local candidate by the same order between 3 and 6 only, preferring 3 on an exact tie. Keep all the controls. Fold the predicted ratings into the last linear layer and check its scores against the explicit two-stage calculation. At test time the candidate uses one model pass and one linear classifier. Freeze weights, model inputs and the selection record **before** scoring the new accounts. No substitution after that point.

## Compare with the released specialists

Run the [DeBERTa-v3](https://huggingface.co/bamnlp/emotionhub-deberta-v3-base-full-crowd-envent-writer) and [XLM-R](https://huggingface.co/bamnlp/emotionhub-xlmr-base-full-crowd-envent-writer) seed-13 full-category checkpoints from BamNLP locally. Check their labels, parameters and card thresholds. Record any text beyond the cards' 256-token budget. Keep every row and report a separate common-length sensitivity check if needed. For the primary one-answer comparison take the largest of the twelve logits for every reader. Separately use each specialist's published sigmoid thresholds with the top-label fallback. Score those sets against the same single reference, reporting macro F1, exact matches, multi-answer counts and extra predictions. Validation figures on the cards describe a different measurement. Show the local single-answer set in the same table.

On the seven labels shared with the earlier local readers, compare the same candidate, question and both specialists with the packaged `writer`, the uncorrected writer question, the original `emotions` classifier and Pipecat Tone. Restrict each reader's scores to those seven choices, with no new fit. Count overlong Tone inputs as misses and give an all-readable sensitivity check. Keep this separate from the [eight-choice transfer experiment](appraisal.md). The number of options, training sources and potential mistakes differ.

Sample accounts within each reference label with replacement, keeping predictions together for 10,000 draws (seed 1776). For each task show a 95% interval for every macro F1 and simultaneous intervals for differences from the selected reader. Use the 95th percentile of the maximum absolute centered gap error across comparisons. These intervals address account sampling, not repeated writers, developer choices or different training seeds. Call a pairwise advantage only if its entire simultaneous interval is positive. Claim that the ratings helped only if 6 won selection and beats both 3 and 5 by this rule. Report missed feelings and false calls on `none` even if a score goes up. A lead on masked accounts doesn't establish a lead in conversation.
