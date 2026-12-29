# Reproduce the comparison

Run these commands from the repository root with Python 3.12. The [new protocol](contrast.md) separates model selection from the fresh tests. The [original protocol](protocol.md) covers the two ONNX readers. See the [data guide](../data/README.md) for the groups and [references.MD](../references.MD) for licenses and changes to the original tasks.

## Check the external comparisons on a CPU

You can verify the table without downloading the decoder or calling a model provider. The test checks the frozen inputs and weights, orders the original scripts, and scores the [anonymous responses](../benchmarks/contrast/answers) against the same labels. It recovers Socialite's choices from the saved probabilities. This checks the arithmetic and the pairing of calls with answers. To regenerate those probabilities, run the full replay below.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -k test_call_scores_replay -v
```

## Replay the call and intent comparisons

The local context reader uses MLX on Apple silicon. The two older readers run on the CPU. Use separate environments because the original training code and MLX use different versions of `tokenizers`. They share `.cache` in the repository root.

```sh
python3.12 -m venv .venv
python3.12 -m venv .cache/mlx
P=.venv/bin/python
M=.cache/mlx/bin/python
"$P" -m pip install -r requirements.txt
"$M" -m pip install -r requirements-mlx.txt
"$P" -m socialite prepare
"$P" - <<'PY'
from pathlib import Path
from socialite.assets import CACHE, assemble
assemble(CACHE, Path('benchmarks/mean.onnx'), CACHE / 'mean.onnx')
PY
"$M" -m socialite.context prepare
"$P" -m training.data --references
"$P" -m unittest discover -s tests -v
"$M" -m training.replay
```

The first run downloads the pinned model files and research materials. The replay checks the data, weights, and recorded answers before inference. It scores each distinct input alone and reuses its decoder state across the five fits. The repeat fits measure sensitivity to training noise. The reader never averages their predictions.

Compare `.cache/replay` with [the published results](../benchmarks/contrast). To replay only the binary tests, use `"$M" -m training.replay --only contrast/calls contrast/history`. Each letter in `models.<name>.decisions` corresponds to one entry in `cases`. `J` means playful. `S` means serious. The [external runs](../benchmarks/contrast/answers) are fixed responses. Replay scores those responses locally without contacting any provider.

The dedicated binary classifier also reports `playful_probability` in case order. `brier` is the mean squared difference from the answer, with playful coded as 1 and serious as 0. Lower is better. Always giving a 50% probability scores 0.25. `correct_at_least_90` counts correct choices among the `at_least_90` calls where either answer had probability 0.90 or higher. The other systems supplied choices, not comparable probabilities.

`panel.json` reports the eleven-way test. `comparison` measures the difference against the simpler reader. `vs_original` measures it against Socialite v1. `context_effect` removes the previous line from Socialite itself. Each interval resamples complete scenarios. `readings.json` contains the individual choices. The [call protocol](contrast.md) explains why forcing the same classifier to choose between two alternatives is a different test.

`head_ece_10` groups the highest probability into ten equal-width bins. It averages the absolute difference between accuracy and confidence in each bin, weighted by the number of examples. It includes the choices the reader withheld. `confirmation_dev.json` repeats this check on examples from three other writers who did not supply the calibration data.

## Repeat the decoder selection and training

Keep `P` and `M` from the previous commands. Model selection needs both downloads, about 9 GB together, plus the intermediate states and Python environments. The extraction batches up to 2,048 tokens for 4B and 1,024 for 9B, including right padding. Replay and live inference always process a single input at a time. To refit only the published recipe, skip the screening and tuning steps as described below.

```sh
"$P" -m pip install -r training/requirements.txt
for size in 4B 9B; do
  for form in labels frame; do
    "$M" -m training.represent --directory ".cache/$size" --download \
      --size "$size" --form "$form" --pilot --layers 16 20 24 27 30 32
  done
  for form in judge match; do
    "$M" -m training.represent --directory ".cache/$size" --download \
      --size "$size" --form "$form" --layers 16 20 24 27 30 32
  done
done
"$P" -m training.select screen
```

Read the `selected` entry in `.cache/selection/screen.json`. The next step extracts the full intent training set at the two shortlisted blocks, plus the relative comparisons from Tone and Fig-QA. The binary screen already computed every training call.

```sh
"$P" - <<'PY'
import json, subprocess
from pathlib import Path
spec = json.loads(Path('.cache/selection/screen.json').read_text())['selected']
intent = spec['intent']
subprocess.run(['.cache/mlx/bin/python', '-m', 'training.represent',
                '--directory', '.cache/' + spec['size'], '--size', spec['size'],
                '--form', intent['form'], '--ranking', '--layers', *map(str, intent['layers'])], check=True)
PY
"$P" -m training.select tune
"$P" -m training.readout --recipe .cache/selection/recipe.json
```

To **refit only the published recipe**, use the two prepared environments and install `training/requirements.txt` in the CPU environment. Run this block instead of the two loops, screening and tuning. It uses the decoder from `socialite.context prepare`.

```sh
"$P" - <<'PY'
import json, subprocess
from pathlib import Path
spec = json.loads(Path('benchmarks/contrast/selection.json').read_text())['recipe']
for task in ('intent', 'call'):
    part = spec[task]
    extra = ['--ranking'] if part['loss'].get('ranking') else []
    subprocess.run(['.cache/mlx/bin/python', '-m', 'training.represent',
                    '--size', spec['size'], '--form', part['form'], *extra,
                    '--layers', *map(str, part['layers'])], check=True)
Path('.cache/recipe.json').write_text(json.dumps(spec))
PY
"$P" -m training.readout --recipe .cache/recipe.json
```

Compare `.cache/fitted/fit.json` with [the selection record](../benchmarks/contrast/selection.json). Check the decoder revision, input digests, feature digests, development counts and weight digests, in that order. `context-42.npz` is the primary fit. Changing hardware, kernels, precision or batch shape can change floating-point results. `training.replay` uses the frozen weights in the checkout, never a newer fit from `.cache`.

## Score the original ONNX readers

For this comparison alone, you don't need a GPU, a text generation server or the training dependencies.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m socialite prepare
python -m training.data
python -m unittest discover -s tests -v
python -m training.evaluate
```

`prepare` downloads the pinned tokenizer and base model once, checks their digests, and builds `.cache/reader.onnx`. The evaluator uses ONNX Runtime on the CPU. The tests replay every published decision on the primary comparison and check the selected weights against the [frozen development results](../benchmarks/selection.json).

Build the simpler reader from the same base. Run both models on the same turns. Compare the per-turn file with [the published decisions](../benchmarks/readings.json).

```sh
python - <<'PY'
from pathlib import Path
from socialite.assets import CACHE, assemble
assemble(CACHE, Path('benchmarks/mean.onnx'), CACHE / 'mean.onnx')
PY
python -m training.evaluate --reference .cache/mean.onnx \
    --readings .cache/readings.json > .cache/test.json
cmp .cache/readings.json benchmarks/readings.json
for split in stress spoken dictated casual; do
    python -m training.evaluate --split "$split" --reference .cache/mean.onnx > ".cache/$split.json"
done
```

The primary summary also includes the optional teacher comparison below. It does not change any entry in `readings.json`. The `comparison` field compares the two models. Each model’s `context_effect` compares that model with itself after removing the previous turn.

The four additional tests ask different questions. In `stress`, check `crossed_all_four`: each of two replies appears in two situations and each situation supports both meanings. `spoken` tests written imitations of speech. `dictated` has only notes. `casual` mixes changes of meaning with distracting context. `consensus` counts only groups where two extra model sessions agreed with the writer on every line. It never replaces the full result.

## Check how much the training run mattered

Each row compares two fits with the same seed on the same 1,104 examples. The last column counts pairs where the model got both meanings of an identical reply right, out of 192. Seed 42 supplies the published models. The other runs check how much the results vary.

| Seed | Socialite | Reply alone | Simpler model | Pairs right, Socialite vs. simpler |
| --- | ---: | ---: | ---: | ---: |
| [42](../benchmarks/test.json) | 733 | 541 | 763 | 65 vs. 80 |
| [43](../benchmarks/seeds/43.json) | 753 | 539 | 758 | 78 vs. 82 |
| [44](../benchmarks/seeds/44.json) | 767 | 540 | 748 | 87 vs. 77 |
| [45](../benchmarks/seeds/45.json) | 754 | 517 | 767 | 80 vs. 84 |
| [46](../benchmarks/seeds/46.json) | 773 | 526 | 762 | 87 vs. 79 |

Context helped on every run. Socialite beat the simpler model on two runs and trailed it on three. The median difference was five fewer correct answers, four fewer complete pairs and two more false literal readings. Repeating training does not give us five independent test sets.

## Check the external materials

Assemble the simpler reader as shown above. These commands download public research materials into `.cache`, verify their SHA-256 digests and use only the specified conditions. They do not send model inputs to a service.

```sh
python -m training.data --references
python -m training.transfer > .cache/transfer.json
python -m training.transfer --reader .cache/mean.onnx > .cache/transfer-mean.json
python -m training.source_checks > .cache/sources.json
```

Compare [Socialite](../benchmarks/transfer.json) and the [simpler reader](../benchmarks/transfer-mean.json) on the same pairs. The website adds the six irony conditions across four studies. It uses `caption_description` for jokes and picture descriptions. Don't pool the two caption comparisons or add any restricted subset back into its parent set.

`ranked` counts pairs where the relevant intent score rose. `both` requires an exact label on each side under the actual decision rule. An increase from 0.01 to 0.02 can earn the first point without earning the second. For irony, `only_ironic_side_flagged` counts a positive sarcasm call and no such call on the control. The latter could still be an abstention.

The source checks compare the five original outputs with the unmodified encoder on the source test batches. The binary sarcasm check excludes every turn that overlaps any candidate's training text. The metaphor check uses the source development set because its test labels are hidden. It measures the figurative score, not multiple-choice accuracy.

## Fit the original ONNX readers

Install the training dependencies and check the input files before fitting. The recorded fits used Python 3.12.13 and PyTorch 2.8.0 on Apple silicon. Use `--device cpu` on other platforms. Hardware and library versions can affect weights and the selected epoch. Compare actual predictions as well as graph digests.

```sh
python -m pip install -r training/requirements.txt
python -m training.data --references
```

The nine finalists share 7,337 turns. The selected recipe adds 888 examples from `play`, for 8,225 turns in 4,482 scenarios. Of these, 1,384 are standalone notes. The trainer also removes the setup from 2,045 ambiguous replies. It assigns 30% of the target to each of the two intended labels and spreads the remaining 40% uniformly over all eleven classes. Those extra rows receive weight 0.25. The model never trains on an `unknown` label.

To fit Socialite v1, run the first command. For the simpler reader, run the second. The two runs use the same examples, objective and seed.

```sh
python -m training.fit --out .cache/selected-42 --device mps --seed 42 \
    --supplement --crossed --alternatives --play --depth 4 --pooling joint \
    --paired joint --masked 0.25
python -m training.fit --out .cache/mean-42 --device mps --seed 42 \
    --supplement --crossed --alternatives --play --depth 4 --pooling mean \
    --paired joint --masked 0.25
```

The original encoder stays frozen. Both models share its first two layers with their intent branch. Each branch starts with a copy of the last four layers and fine-tunes that copy. The original five predictions still use all six unmodified layers.

Socialite v1 learns where to look with four attention queries. One reads the reply, one reads the preceding line and two can read both. A missing preceding line contributes zeros to its pool. The simpler model averages all unpadded token states with `--pooling mean`. This changes the classifier input from 1,536 values to 384. The comparison therefore tests two designs with different capacities: 7,498,763 trainable parameters in v1’s branch and 7,200,011 in the control.

The trainer keeps related examples together. `--paired joint` compares the two intended labels within each exchange and gives more weight to the harder side. `--paired rank` compares each label across the two examples. Both objectives supplement cross-entropy. Each fit selects its epoch and temperature on development, checks exported probabilities and decisions, and writes `fit.json`, `intent.onnx` and `reader.onnx` into the output directory.

Use a different output directory for each fit. To try the other recipes, start with the first command and remove `--play`. The resulting command trains the nearest development competitor. For all nine finalists, [print each command from the selection record](#replay-the-selection-record).

| Experiment | Change |
| --- | --- |
| Paired ranking | Replace `--paired joint` with `--paired rank`. |
| More standalone notes | Use paired ranking and add `--standalone`. |
| Understatement pilot | Use paired ranking and add `--standalone --dry`. |
| External comparisons | Use paired ranking and add `--contrasts tone figures`. |
| Soft teacher targets | Add `--qwen` to the matching recipe after preparing scores below. |

For the external experiment, the trainer adds 16,490 comparisons. It uses a separate ranking term for one intent per source. A negative sarcasm judgment does not become a `literal` training label. This run holds the frozen token states for the expanded corpus in memory. Allow at least 6 GB for that array alone.

## Repeat the teacher experiment

Put `llama-server` on your path. The teacher script downloads a pinned 1.7B-parameter model, starts a private server on loopback, scores the named files and stops the server. Cached scores depend on the weights, prompt, label order and file digest. Only training files supply teacher targets.

```sh
python -m training.teacher --split train supplement crossed alternatives standalone
```

These five files cover every finalist that uses the teacher. Add `dry` only for the understatement pilot. To compare your training inputs with ours, check `teacher.training` in the [selection record](../benchmarks/selection.json). The input fingerprint identifies the model, prompt, labels and file. `scores_sha256` hashes the raw probabilities before softening, in row order and then label order, as little-endian 32-bit floats. A different inference backend can give slightly different scores even when the fingerprints match.

After choosing the reader, score the held-out examples once with the same teacher prompt. This command uses the two graphs assembled above.

```sh
python -m training.teacher --split test
python -m training.evaluate --reference .cache/mean.onnx --qwen \
    --readings .cache/readings.json > .cache/test.json
```

Compare `qwen_top1` with `head_top1`. Both must pick one of eleven labels. The `with_tone` variants apply the same raw sarcasm override. The regular `correct` count uses the deployed abstention rule. Mixing forced and selective answers makes the comparison misleading.

## Replay the selection record

The [record](../benchmarks/selection.json) stores the arguments, selected epochs and weight digests. The following command **prints** the training commands. The first two reproduce the published reader and its control. Run the rest to repeat the five matched fits and the other eight candidates. Prepare the training scores above before running any command that includes `--qwen`.

```sh
python - <<'PY'
import json
from pathlib import Path

plan = json.loads(Path('benchmarks/selection.json').read_text())
common = plan['common_args']
selected = plan['selected']
for seed in plan['selection_seeds'] + plan['stability_only_seeds']:
    for name, flags in [('selected', plan['finalists'][selected]['args']), ('mean', plan['reference_args'])]:
        print(f'python -m training.fit {common} {flags} --seed {seed} --out .cache/{name}-{seed}')
for i, (name, trial) in enumerate(plan['finalists'].items()):
    if name != selected:
        for seed in plan['selection_seeds']:
            print(f"python -m training.fit {common} {trial['args']} --seed {seed} --out .cache/trial-{i}-{seed}")
PY
```

Compare each run's `fit.json` with the corresponding entry. Average `best.score` over the first three seeds only. To score a matched fit, supply its two graphs explicitly:

```sh
python -m training.evaluate --reader .cache/selected-42/reader.onnx \
    --reference .cache/mean-42/reader.onnx --readings .cache/replay.json
cmp .cache/replay.json benchmarks/readings.json
```
