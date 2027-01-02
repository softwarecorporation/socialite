# Which feelings does a comment express?

“I got the flat! I keep checking the deposit deadline.” Excitement and nervousness can coexist. A single label can hide half the answer. This experiment asks how well one local decoder ranks and identifies each of the 28 [GoEmotions](https://aclanthology.org/2020.acl-main.372/) labels, including neutral.

The labels describe what raters perceived in a comment. They don’t establish who feels something, what that person needs, or whether the feeling is current. The [attribution study](attribution.md) tests those questions on different writing.

## A fair comparison needs the same decisions

We use Google’s original English splits and label order. The [data preparation](goemotions.py) checks each source file, keeps the entire 5,427-comment test set and removes repeated text from earlier splits. We ignore case and differences in whitespace when checking for repeats. This leaves 43,252 training rows and 5,414 validation rows. The other checkpoints may have seen all 43,410 official training rows. We cannot inspect their pretraining data or rule out prior exposure to this public test.

The test compares Socialite with seven [pinned Hugging Face checkpoints](specialists.py). Each gets the complete comment in the same order, without the reference labels, author metadata, or a previous turn. Each uses its own tokenizer. Process batches locally, without network access or Python from the model repositories. Check out-of-order single examples against batch predictions before accepting a run. Reject incomplete or nonfinite predictions. Record any missing reader and the reason.

* The primary score is **macro F1**. Compute F1 separately for each label, counting a missing or extra label against the reader, then average the 28 values. A rare emotion such as relief carries the same weight as neutral.
* Use the same [threshold procedure](affect.py) for every reader. On validation alone, choose the cutoff that maximizes each label’s F1. Keep tied scores together. If two cutoffs give the same F1, choose fewer predictions. Place the cutoff halfway between accepted and rejected scores. Use the same cutoffs for every test comment. Do not force a winning label or suppress neutral when another passes.
* Also report micro F1 across all decisions, exact label sets, per-label counts, and mean average precision. Average precision measures ranking without choosing a cutoff. Report an additional fixed 0.5 threshold because the checkpoints assign different meanings to their scores. Thresholds quoted on model cards are not test targets.
* For each gap in macro F1, draw 10,000 paired bootstrap samples with replacement, seed 1776. Each draw resamples normalized comments and brings along every matching row for every reader. Report the middle 95% and a Bonferroni interval for simultaneous comparisons against Socialite. Do not call Socialite better than all tested models unless its gap is positive against every reader even at the simultaneous lower bound. The intervals condition on these trained readers and this dataset. They don’t include model selection or all uncertainty about annotators.

## What the reader learns from disagreement

The [original ratings](goemotions.py) let us tell the difference between unanimous support and a narrow win. We exclude unclear and blank ratings. The retained training comments have 152,968 usable ratings. We check that two or more votes reconstruct every retained official training label. Each comment contributes one training example, even when more people rated it. No evaluation vote enters training.

| Target | Training examples | What counts for each label |
| --- | ---: | --- |
| `hard` | 43,252 | One for at least two votes, otherwise zero |
| `votes` | 43,252 | Fraction of that comment’s raters who selected the label |
| `blend` | 43,252 | Average of the first two targets |
| `expanded` | 46,855 | Fractions on the original training comments and 3,603 extra comments with 15,706 ratings and no label reaching two votes |

The extra comments have at least two usable ratings. Their IDs and normalized texts are absent from all official splits. The use of fractions follows [VvG-1](https://huggingface.co/willt-dc/VvG-1). Including disputed comments is a separate experiment. We do not use another model’s validation or test answers as training labels.

### Do the scores reflect disagreement?

Two out of five votes and five out of five both count as a positive label. A reader can get both decisions right without capturing that difference. After freezing every model, we reconstruct the votes on the test split separately. For each comment and label we compare the original score, before any cutoff, to the fraction of raters who chose the label. We report the mean squared difference. As a control, we predict the same training mean for each comment, separately for each label.

We also report the Brier score for a uniformly chosen rater of each comment. This is the squared difference above plus the average disagreement, `share × (1 − share)`. Lower is better. Every comment has equal weight. These are secondary diagnostics. They do not change the ranking by macro F1 or imply that an emotion score is a probability of someone’s mental state.

## Choose the readout on validation only

The [encoder](emotion_states.py) records the last prompt token after blocks 20, 26 and 31 of the same frozen 4-bit Qwen3.5-9B decoder. It stores each unit vector at 16-bit precision. At inference the reader uses only the selected blocks. The [trainer](tune_emotions.py) centers and scales each feature using the training rows alone.

For each target compare a linear readout of block 26, a linear readout of all three blocks, and a 128-unit SiLU hidden layer on all three. Optimize independent binary cross-entropies with AdamW, weight decay 0.03, batches of 512, 50% input dropout and 20% hidden dropout. Starting rates are 0.0006 for the linear readouts and 0.0003 for the hidden layer. Reduce each by a cosine schedule to a tenth of its original value over ten epochs. Use seed 42.

Score epochs two, five and ten. Split validation into five folds by the first four bytes of the normalized text’s SHA-256, big-endian, modulo five. Learn cutoffs on four folds and predict the fifth. Pool the five held-out decisions. Rank the 36 candidates by the mean of that macro F1 and mean average precision. Break ties by micro F1, then the listed readout, target and epoch order. Repeat the winning recipe with seeds 43 and 44 as stability checks. Never switch to a luckier seed. These are development comparisons, not new test sets.

Freeze the final recipe, weights and full-validation cutoffs before test scoring. If the initial alternatives trail a specialist on validation, record the result and a new hypothesis before comparing more development candidates. Do not alter the test or present a later fit on the same public test as blind.

The [final replay](predict_emotions.py) processes one comment at a time, just as a person using the reader would. A quantized decoder can round differently in a batch. Refit the selected model’s cutoffs on these single-comment validation scores, then keep them fixed. Record the selected batch and single-comment development results separately. For each split, repeat five cases out of order with the packaged weights before accepting the run.

## The linear readout beat the hidden layers on validation

The first 36 candidates left a gap on both measures. Cirimus ModernBERT large scored 54.91 macro F1 and 56.48 mean average precision. Five specialists exceeded the selected candidate on both measures at every stage. We kept the original candidates and the same selection rule in each [follow-up](../benchmarks/affect/selection.json).

| Development stage | Candidates so far | Selected readout | Macro F1 | Mean AP |
| --- | ---: | --- | ---: | ---: |
| Four targets and three views | 36 | Three blocks, blend | 52.24 | 51.42 |
| [Training frequency and label ranking](rare.md) | 63 | Three blocks, ranking | 52.24 | 51.49 |
| [Separate votes and consensus](auxiliary.md) | 66 | Same | 52.24 | 51.49 |
| [Shared projection across blocks](pooling.md) | 72 | Same | 52.24 | 51.49 |

The selected classifier has **344,092 trainable parameters**: 28 weights for each of 12,288 features and 28 biases. It reads blocks 20, 26 and 31. It trained on the 43,252 filtered comments for ten epochs. No disputed comment enters this fit. The ranking loss rewards scores that put a comment’s labeled emotions above its other labels.

The difference between the two leading recipes is smaller than the variation between [repeat fits](../benchmarks/affect/repeats). On the same validation batches, seeds 42, 43 and 44 scored 52.24, 52.21 and 52.12 macro F1, and 51.49, 51.28 and 51.05 mean average precision. This comparison does not establish an advantage for the ranking loss. We kept seed 42 as planned.

With one comment per call, the [packaged classifier](../socialite/emotions.npz) scored **51.92 macro F1 and 51.58 mean average precision** on the same 5,414 validation comments. Its weights, label names, decoder revision, block numbers and [28 cutoffs](../benchmarks/affect/calibration.json) occupy 1,379,950 bytes. This is the version used in the test, including when the input contains more than one feeling.

The four least frequent training labels were grief, pride, relief and nervousness. Only 13, 15, 18 and 21 validation comments carried those labels. Their average F1 was 42.35 for the selected batch reader and 44.76 for ModernBERT large. The gap extends to common labels. For example, on the 488 validation comments labeled admiration and the other comments where that label would be an error, the two F1 scores were 66.32 and 75.28.

We also tried [thirty more epochs](continuation.md) on separate groups of the training comments. Training loss fell, but the gains on held-out comments varied by seed and missed both thresholds. We stopped that experiment before testing.

## Will the same decisions travel?

Use [BRIGHTER English](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories/tree/419566ac8f46f951b51584be36c13e5363008144/eng) as a secondary test. Keep the 5,528 test texts except for normalized overlaps with any of the GoEmotions partitions or extra training comments. This is the repository release, whose sizes differ from the shared task. Use categories with both binary values in the English training split. No BRIGHTER label chooses a model or a cutoff.

[Google’s mapping](https://github.com/google-research/google-research/blob/7951440944924ac61b6e2f9a2a3c715834005c40/goemotions/data/ekman_mapping.json) groups the 27 non-neutral labels into six broader categories. Mark a group present if at least one member passes its GoEmotions cutoff. For average precision use the highest member score. Report a second reading restricted to the directly named labels because the grouping is imperfect. For example, approval counts toward joy in the mapping, even though a person can approve of a decision without feeling happy. Report paired gaps for the grouped version separately from the primary study.

We collect the comparison readers’ scores without consulting either set of test judgments. This lets us run and discard a large checkpoint before downloading the next one. Only validation results can guide further experiments. We record the input order, label order and checkpoint revision together in a digest for each prediction file. Changing even one comment invalidates the replay. The readers run locally; no comment goes to a hosted API.

## Repeat the comparison on Apple silicon

Use Python 3.12 from the repository root. The [requirements](requirements-emotions.txt) include the local MLX reader, PyTorch for the seven comparison models and PyArrow for the BRIGHTER files. You don't need PyTorch or PyArrow to use Socialite. Check the [sources and terms](../references.MD#what-emotions-do-readers-hear-in-a-comment) before downloading the datasets. Keep the source text, votes and per-comment predictions under `.cache/`.

```sh
python3.12 -m venv .cache/mlx
M=.cache/mlx/bin/python
"$M" -m pip install -r training/requirements-emotions.txt
"$M" -m socialite.context prepare
"$M" -m training.goemotions
"$M" -m training.brighter
```

Run one specialist at a time. `prepare` downloads the pinned files and checks their digests. The second command needs no network. If you interrupt a run, pass just the missing split names to the second command. We used PyTorch on Apple silicon (`mps`). The CPU is also supported. A different backend can round scores differently.

```sh
for model in vvg modern-large modern-english ultra modern-base roberta emoaxis; do
    "$M" -m training.specialists "$model" prepare || break
    "$M" -m training.specialists "$model" dev test brighter eight --device mps || break
done
"$M" -m training.compare_emotions dev
```

We checked every token ID and mask bit against the corresponding offline Transformers tokenizer for every split. For each model we compared CPU and MPS predictions on 97 validation comments chosen across the length range. The largest absolute score difference was below 0.000011. We didn’t cap inputs at 128 tokens. That would cut off one GoEmotions test comment for six of the readers.

Use the packaged reader for the replay below. To retrain it instead, follow the next section **before** freezing the cutoffs. `freeze` recalculates each validation cutoff and checks the packaged values. A different decoder revision, hardware or arithmetic precision can change the scores. The comparison stops if it cannot reconstruct the saved cutoffs.

```sh
"$M" -m training.predict_emotions dev
"$M" -m training.compare_emotions freeze
for split in test brighter eight; do
    "$M" -m training.predict_emotions "$split" || break
done
"$M" -m training.compare_emotions test
"$M" -m training.mixed
"$M" -m training.compare_emotions brighter
"$M" -m training.compare_emotions raters
```

The last command downloads the original rating files again, checks each digest and deletes each temporary copy after counting the test votes. Compare `test.json`, [mixed.json](mixed.md), `brighter.json` and `raters.json` under `.cache/goemotions/` with the published reports. The [eight-choice test](eight.md) also needs the original CPU readers.

### Replay the five broad decisions

Keep the eight sets of development and BRIGHTER scores from the comparison above. The [group cutoff study](group_cutoffs.md) fits the new cutoffs on GoEmotions before opening the transfer panel. It checks every reader's original cutoffs, prediction counts and ranking. The report contains aggregate counts and paired intervals. The script uses NumPy and PyArrow and makes no model calls.

```sh
"$M" -m training.group_cutoffs > .cache/goemotions/group_cutoffs.json
shasum -a 256 .cache/goemotions/group_cutoffs.json
```

For the [four rules for combining scores](within_group.md), also keep the original GoEmotions test scores. Fit the cutoffs before either replay. These commands run on CPU with no network access or decoder calls:

```sh
"$M" -m training.within_group fit
"$M" -m training.within_group compare
cmp .cache/goemotions/within_group/cutoffs.json benchmarks/affect/within_group/cutoffs.json
cmp .cache/goemotions/within_group/comparison.json benchmarks/affect/within_group/comparison.json
```

Each `gaps` entry compares Socialite using noisy OR with the named reader and rule. An unqualified reader name also means noisy OR. In `changes`, `gained` and `lost` count true labels. `added` and `removed` count false calls. The reference is each reader's own maximum rule.

## Retrain the readout

Use a separate checkout. The final command below writes `socialite/emotions.npz`. You can restart the encoder after an interruption. It checks each completed batch against the exact input, decoder revision and block numbers before reusing it.

```sh
for split in train disputed dev; do
    "$M" -m training.emotion_states "$split" || break
done
"$M" -m training.tune_emotions fit
"$M" -m training.tune_emotions select
"$M" -m training.tune_emotions fit --target weighted ranking joint
"$M" -m training.tune_emotions extended
"$M" -m training.tune_emotions fit --view hidden --target auxiliary
"$M" -m training.tune_emotions auxiliary
"$M" -m training.tune_emotions fit --view average rectify --target votes
"$M" -m training.tune_emotions pooling
```

Read the selected architecture, target and epoch from `.cache/goemotions/fits/pooling.json`. This final record includes the previous stages. Keep the seed-42 fit for the replay. The two other seeds measure how much a new fit changes the result.

```sh
set -- $("$M" -c 'import json; r=json.load(open(".cache/goemotions/fits/pooling.json"))["selected"]; print(r["view"], r["target"], r["epoch"])')
for seed in 43 44; do
    "$M" -m training.tune_emotions fit --view "$1" --target "$2" --seed "$seed" || break
done
"$M" -m training.predict_emotions dev --candidate ".cache/goemotions/fits/$1-$2-42/$3.npz"
```
