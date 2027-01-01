# Reproduce the comparison

Run these commands from the repository root with Python 3.12. We tested [two ONNX readers](protocol.md), then [one decoder with two classifiers](contrast.md). In the [second round](replication.md) we changed only how the decoder judges calls. The [data guide](../data/README.md) lists the groups. See [references and licenses](../references.MD) for what we used and how we changed the original tasks.

The emotion tests answer different questions. Use the same test for both models you want to compare.

| Question | What to reproduce |
| --- | --- |
| What does each person feel, want or need? | [Labels, exact quotes and complete passages](signals.md), [training on different contexts](attribution.md) and [the independent exchange test](exam.md) |
| Which feelings does one comment express? | [28 labels, human votes and transfer to a second dataset](emotions.md) |
| What if every reader must choose one answer? | [Eight feelings shared with the older models](eight.md) and [combining two readings from the same decoder](choice_fusion.md) |
| Which reaction belongs to the writer? | [One question per message](focus.md), [64 role swaps](../benchmarks/affect/focus/) and [transfer to human comments](writer_transfer.md) |
| Can the writer express two feelings at once? | [Change one feeling in a pair](voices.md) and [replay all the readings](#check-several-feelings-in-one-message) |
| Can two people share a feeling? | [Four possible answers](sharing.md) and [the comparison with yes or no](#change-who-feels-it) |
| Can someone else’s reaction change the answer about the writer? | [The four versions](holder.md) and [the fitted combination](#vary-the-two-reactions-independently) |
| Is the writer reading a line or admitting a feeling? | [The same words in different contexts](quoted.md) and [the replay](#keep-the-quotation-fixed) |
| Is a quoted line a feeling, wish or need? | [Changing the situation](meaning.md) and [a local comparison](#interpret-one-marked-line) |
| What if the task stays the same but the writer changes their mind? | [Two questions about each feeling](roles.md), [internal states](direction.md) and [both replays](#keep-the-requirement-fixed) |
| Can a reader recover a hidden feeling? | [Learn from writers' event ratings](masked.md) and [compare two specialists](#compare-twelve-feelings-on-masked-accounts) |
| Does the situation change how a remark sounds? | [The speaker's emotion on CEI](cei.md) and [the steps to reproduce it](#check-the-speakers-emotion-in-context) |
| What made the person feel that way? | [Paired answers on EmoBench](emobench.md) and [the exact questions and order](#recreate-the-emotion-and-cause-comparison) |
| Which event mattered to the person? | [Change the person's goal](stakes.md) and [replay all four answers in each pair](#change-the-opening-and-keep-the-ending) |
| Who benefits from a request? | [People negotiating for themselves or someone else](beneficiaries.md) |
| Can someone dislike an option and still need it? | [Separate preference from necessity](conditions.md) and [hold out all nine versions together](#separate-a-wish-from-a-requirement) |
| What if someone changes their mind? | [Check the current preference](preferences.md) and [replay the three versions](#check-which-preference-still-holds) |
| Does a wish or requirement belong to the speaker? | [Six questions about the speaker and other people](presence.md) |
| How do two people react to one event? | [Two roles in CHIARO](scene.md) and [a change to one person's circumstances](together.md) |
| Can the reader recognize two positive reactions at once? | [Changing who gets paired in training](mixed_roles.md) and [testing the result on shared events](events.md) |

On development passages we tested [averaging three updates](mean_update.md), [adding dialogue instead of repeating the original examples](additional.md) and [showing the same reply under two questions](demonstration.md). To check [whose claim it is](ownership.md), we compared [what the previous turn adds](context_delta.md) and [the model's yes or no answer](../benchmarks/affect/ownership/confirmation/).

For emotion labels we checked [how scores affect each other](other_scores.md), [when to choose neutral](neutral.md), [whether the order of answers matters](answer_order.md) and [what changes if we score names instead of letters](answer_names.md). Keep those development checks separate from [the test of who felt what](focus.md).

## Give the kind of claim, its owner and its basis more weight

First reproduce the [reply-only check](directness.md#reproduce-the-comparison) and the [eight-pass control](additional.md#repeat-the-comparison). Keep the same MLX environment. The [field comparison](fields.md) trains six adapters, one pair for each of three seeds. Both adapters see the same messages in the same order. Only the loss on specific parts of the answer changes.

```sh
python -m training.fields train
python -m training.fields evaluate
python -m training.fields compare
```

Compare `.cache/affect/fields/comparison.json` with the [six recorded runs](../benchmarks/affect/fields/). `panels` contains the results for each seed in order. `totals` counts repeated readings of the same 96 passages. The intervals keep those repetitions together. `qualified` tests whether the weighted reader can proceed to new writing. It never changes the installed reader.

### Check whether a second reading can rule out a claim

Replay [the two checks](withdraw.md) on CPU. One looks for a claim about the same person in the original answer. The other asks whether anyone in that role expressed a feeling, wish or need. The second check can't distinguish two people other than the speaker.

```sh
python -m training.withdraw compare
cmp .cache/affect/withdraw/comparison.json benchmarks/affect/withdraw/comparison.json
```

Compare `both` with `trained` for each seed. `removed` lists positions in the original response, starting at zero. `limit` shows what deleting claims could achieve **if we knew the right answers**. To regenerate the role decisions, [reproduce the six questions](#check-six-questions-about-the-speaker-and-other-people), run `python -m training.withdraw roles`, then pass `--roles .cache/affect/withdraw/roles.json` to `compare`.

### Train the two versions of a reply together

Keep the three equal-weight controls from the field experiment. The [paired experiment](hard_side.md) puts both versions of a reply into the same batch. `together` scores each answer independently. `hard` gives more weight to the answer the reader finds harder. Both see the same passages in the same order.

```sh
python -m training.hard_side train
python -m training.hard_side evaluate
python -m training.hard_side compare
```

Compare `.cache/affect/fields/hard.json` with the [recorded comparison](../benchmarks/affect/fields/hard.json). `changes` lists the passages gained and lost against each control. Read `checks` before interpreting a gain in one column. A reader can match both versions more often and still miss more needs.

## Recreate the emotion and cause comparison

Use the [MLX environment](../requirements-mlx.txt) on Apple silicon. Prepare the decoder and fetch the [pinned files](emobench.json) once. The archive stays in `.cache/affect/emobench`. No command runs the authors' code or contacts the models they tested.

```sh
python -m socialite.context prepare
python -m training.emobench fetch
python -m training.emobench check
```

The check covers 11,200 questions. It verifies the four recorded choice orders, every possible follow-up and the versions without the story. The longest input has 478 tokens. The question digest is `d8e8a0ff55812b3ca30f685c23c0934bb9b5425ef89259d5a10ecb4bab7a3125`.

Run the local reader before scoring. If the run stops, repeat `read`. It checks completed targets against the inputs and the saved answers' digests before reusing them. `compare` requires all 200 and won't fill in a missing answer.

```sh
python -m training.emobench read
python -m training.emobench compare
python -m training.emobench_groups
cmp .cache/affect/emobench/comparison.json benchmarks/affect/emobench/comparison.json
cmp .cache/affect/emobench/groups.json benchmarks/affect/emobench/groups.json
```

In `.cache/affect/emobench/comparison.json`, `matched` covers the 193 targets whose answer choices match the release. `reconstruction` includes seven more with different wording. Compare `free` against `first/` for individual answers. Keep `vote/` and the local rules that combine multiple questions separate. See the [scoring rules](emobench.md) for what each reader saw.

`emobench_groups` checks all 12 English Base scores in [Table 1](https://arxiv.org/html/2402.12071v3#S4.T1) against the 200-target reconstruction. The [paper](https://arxiv.org/html/2402.12071v3#S3.SS1) describes 121 scenarios. The released questions contain 140 distinct English stories after folding case and whitespace. Three pairs share a Chinese translation despite slight differences in English. `groups.json` repeats the uncertainty calculation with those translations as group identifiers. The model still sees English only. Neither grouping recovers the authors' original scenario IDs.

The `response_audit` in that file separates attempts with a missing first answer, a missing follow-up and two valid answers. It compares the original answers with a restricted choice of letters. We added this check after seeing the scores. Neither method gets the correct feeling as an input to the second question.

## Change the opening and keep the ending

The [new stories](../data/affect/stakes.tsv) come in pairs. Each half of the test contains one version of every story. In the second question, each reader gets back **the feeling they chose** in the first question. The [writing assignments](stakes_writers.md) and answers stay out of both questions.

To replay the saved answers, use the [CPU environment](#check-the-external-comparisons-on-a-cpu). The first command needs neither a model download nor an API key. It reconstructs the local decisions from scores and the outside readers' decisions from their numbered replies.

```sh
python -m training.stakes compare
cmp .cache/affect/stakes/comparison.json benchmarks/affect/stakes/comparison.json
```

To inspect the questions for one reader, set `reader` to an answer directory and run the commands below. Use `--packet 2` and `emotion-2.txt` together for the second half.

```sh
reader=$(find benchmarks/affect/stakes/answers -mindepth 1 -type d | sort | head -1)
python -m training.stakes questions --packet 1
python -m training.stakes questions --packet 1 --emotion-file "$reader/emotion-1.txt"
```

To rerun the local 9B model, use the [MLX environment](../requirements-mlx.txt) with `socialite.context prepare` complete. `check` tests all 6,912 tokenized questions, including the controls without an opening. `read` saves one record per opening and one per shared ending. It verifies any existing records before it resumes. Compare the new answers with the stored ones before you replay the comparison. Hardware or library changes can affect the scores.

```sh
python -m training.stakes check
python -m training.stakes read
cmp .cache/affect/stakes/local.jsonl benchmarks/affect/stakes/answers/local.jsonl
```

### Describe what each feeling means

The [reaction comparison](reactions.md) keeps the original event choice, even when it was wrong. It tests six ways of ordering the feelings. Replay the published answers on CPU:

```sh
python -m training.reactions compare
cmp .cache/affect/stakes/reactions/comparison.json benchmarks/affect/stakes/reactions/comparison.json
```

To repeat the model run in the MLX environment, run `python -m training.reactions check`, then `python -m training.reactions read`. Supply `--answers .cache/affect/stakes/reactions/answers.json` to `compare`. Check the six scores for each question against the [original answers](../benchmarks/affect/stakes/reactions/answers.json). `no_hint` hides the chosen event when asking about the feeling. `ending` also removes the opening from the story.

### Learn to compare six explanations

The [ranker](reaction_rank.md) learns from [96 separate stories](../data/affect/reaction_train.tsv). The original 48 pairs remain evaluation only. On CPU, replay the scores, all ten outside readers and the uncertainty intervals from the published answers:

```sh
python -m training.reaction_rank compare
cmp .cache/affect/stakes/rank/comparison.json benchmarks/affect/stakes/rank/comparison.json
```

To train it, first run `training.reactions read` as above. Keep those cached readings for the evaluation. Use the [MLX and PyTorch environment](emotions.md#repeat-the-comparison-on-apple-silicon) and fix the training result before gathering the remaining evaluation inputs:

```sh
python -m training.reaction_rank train-inputs
python -m training.reaction_rank fit
folder=.cache/affect/stakes/rank
fit=$(shasum -a 256 "$folder/fit.json" | cut -d' ' -f1)
python -m training.reaction_rank test-inputs --fit "$fit"
python -m training.reaction_rank predict --fit "$fit"
python -m training.reaction_rank compare --answers "$folder"
```

Compare the decisions in `comparison.json` with the [saved results](../benchmarks/affect/stakes/rank/comparison.json). Only the inputs to `fit` affect training. The same event choice feeds every new method, so `ceiling` counts the pairs a perfect emotion reader could still solve. Keep the fitted weights on your machine.

### Allow more time before the same decision

The [preference pilot](consider.md) asks about eight situations, each with three versions. Each question allows up to 2,048 extra tokens. A reading that reaches the limit without finishing counts as a miss. The files contain the final choice scores, completion status, counts and checksums only.

Replay the pilot on CPU:

```sh
python -m training.consider compare pilot
cmp .cache/goemotions/focus/conditions/preferences/consider/pilot-results.json benchmarks/affect/preferences/consider/pilot-results.json
```

To run the decoder, replace `compare pilot` with `read pilot`. Then use `compare pilot --answers` followed by the directory containing your `pilot.json`. The model never sees the answer key, a second version in the same context or another reader's choice. Only seven answers finished, so the [stopping rule](consider.md) ruled out a full run.

### Change the ending as well as the opening

The [six versions of each situation](fortunes.md) use new fiction. They don't use any reader's answers to the earlier pairs. Use the [MLX and PyTorch environment](emotions.md#repeat-the-comparison-on-apple-silicon) with the local 9B decoder. Keep all fitted weights on your machine.

```sh
M=.cache/mlx/bin/python
"$M" -m training.fortunes check
"$M" -m training.fortunes extract
"$M" -m training.fortunes compare
```

The first command checks 1,584 questions, including the controls with one part of the story missing. In `.cache/goemotions/focus/fortunes/comparison.json`, `reversals` counts situations where the reader recognizes all four changes of fortune. `complete` also requires saying the story doesn't settle the question in the remaining two versions. Check `false_feelings` for guesses about those versions. These are development results across eight writing sessions.

## Check the emotion comparisons

The [CPU environment below](#check-the-external-comparisons-on-a-cpu) can replay the passage scores, training decisions and eight-choice results on new writing. No model download or account is needed. The eight-choice check reads the original labels, anonymous question order, outside replies and saved local decisions. It recomputes the confusion matrices and paired intervals.

```sh
.venv/bin/python -m unittest discover -s tests -k test_signal_scores_replay -k test_signal_adapter_selection \
    -k test_projected_quotes -k test_passage_comparison -k test_eight_choices_replay -v
.venv/bin/python -m training.joint replay
cmp .cache/affect/passages/comparison.json benchmarks/affect/passages/comparison.json
```

The [exchange replay](exam.md) scores the saved answers against the eight writers’ labels for 160 exchanges. It keeps the two versions of each reply together for uncertainty estimates and checks the [blind reviews](interpretations.md). It repeats the arithmetic, not the reviewers’ judgments. To [regenerate both local readers’ answers](../benchmarks/affect/passages/README.md#reproduce-the-decisions), use the pinned decoder on Apple silicon.

To rerun the models, first follow the [28-label comparison](emotions.md#repeat-the-comparison-on-apple-silicon) through the prediction steps. Keep that MLX environment. Prepare the earlier CPU readers separately because the two environments need different tokenizer versions. Run from the repository root:

```sh
.venv/bin/python -m socialite prepare
.venv/bin/python - <<'PY'
from pathlib import Path
from socialite.assets import CACHE, assemble
assemble(CACHE, Path('benchmarks/mean.onnx'), CACHE / 'mean.onnx')
PY
```

Before scoring either eight-choice test, [fit the two readings together](choice_fusion.md) using only the validation comments. This also fits each reader separately so we can distinguish the benefit of combining readings from the effect of giving rare feelings more weight.

```sh
.cache/mlx/bin/python -m training.choice_fusion extract
.cache/mlx/bin/python -m training.choice_fusion fit
```

The `criteria` in `.cache/goemotions/choice-fusion/selection.json` record whether the combination qualifies for another test. Keep that file unchanged. Run the original, unadjusted comparison whatever the decision:

```sh
.cache/mlx/bin/python -m training.eight test
.cache/mlx/bin/python -m training.eight eight
```

Compare `.cache/goemotions/eight-test.json` (single-label comments) and `eight-eight.json` (fiction) with the [published reports](../benchmarks/affect). Only the fictional messages have public per-message decisions. Neither command contacts outside readers. To see what they received, run `.venv/bin/python -m training.eight questions`.

The combined reading passed the validation checks. These commands use the digest we recorded before either eight-choice test. They verify the validation fit again and reuse the original test scores without fitting on them.

```sh
selection=114ce15b6634761c9fb8002ddf249452a2473781437a228af017d83e70bcca3f
.cache/mlx/bin/python -m training.choice_replay test --selection-sha256 "$selection"
.cache/mlx/bin/python -m training.choice_replay eight --selection-sha256 "$selection"
```

Compare the reports under `.cache/goemotions/choice-fusion/` with the [combined results](../benchmarks/affect/choice-fusion/). If your fit gives a different digest, check the validation inputs, coefficients and decisions before proceeding. A new fit should have its own recorded digest and be reported as a separate run.

### Check whether the same words help a second time

The [word comparison](lexical.md) tests whether parts of a comment help correct the decoder's 28 scores. First [retrain the original readouts](emotions.md#retrain-the-readout) through the repeat fits for seeds 43 and 44. Keep the validation states. Then [reproduce the held-out training predictions](continuation.md#thirty-more-epochs-did-not-close-the-gap). Those predictions keep each comment out of the fit that supplied its starting scores.

```sh
M=.cache/mlx/bin/python
"$M" -m training.lexical fit
"$M" -m training.lexical compare
```

`fit` uses one CPU thread. It fits the text-only control once, then fits three corrections for each seed. To repeat one fit, pass both `--seeds 42` and `--arms joint`, replacing the seed and method as needed. The comparison checks the base weights and repeats their validation scores before applying a correction. In `.cache/goemotions/lexical/comparison.json`, `changes` subtracts each control from `joint` before averaging over seeds. `mixed_exact` counts whole comments with several labels, not individual feelings.

Keep the feature identifiers and coefficients local. Matching an identifier against a dictionary can reveal a word. Publish only the [aggregate results](../benchmarks/affect/lexical/). We stopped at validation because the correction lowered average precision in all three runs.

### Can other ratings help with a difficult label?

We chose [four related scores](related.md) for each of the 28 labels. For example, if people often marked two feelings together, one score could help predict the other. The choice came from training comments only. We kept every comment out of the fit that supplied its own scores.

First [recreate the held-out training predictions](continuation.md#thirty-more-epochs-did-not-close-the-gap) and the [original vote counts](emotions.md#what-the-reader-learns-from-disagreement). With those files in place, run:

```sh
python -m training.related fit
python -m training.related compare
for file in 42 43 44 comparison; do
    cmp ".cache/goemotions/related/$file.json" "benchmarks/affect/related/$file.json"
done
```

The [three runs](../benchmarks/affect/related/) got 3 fewer, 10 more and 36 fewer complete sets right on the 7,086 comments with several labels. Mean average precision fell in every run. The adjustment stopped here. The public files contain aggregate results and checksums only.

### Check several feelings in one message

The [writer comparison](voices.md) checks five groups independently. To replay all seven local rules and eleven completed outside readers on CPU, run:

```sh
python -m training.voices compare
for file in comparison readings; do
    cmp ".cache/affect/voices/$file.json" "benchmarks/affect/voices/$file.json"
done
python -m unittest discover -s tests -k test_writer_multiple -v
```

`readings.json` puts each reader’s answers back in [file order](../data/affect/voices.tsv), with `without` first. The five bits mean anger, fear, joy, sadness and surprise. `null` marks an invalid answer. Check `source.packets` in [comparison.json](../benchmarks/affect/voices/comparison.json) against the two hashes below. The packets contain no answer key.

```sh
for n in 1 2; do
    python -m training.voices questions --packet "$n" | shasum -a 256
done
```

To repeat the local readings after [setup](../README.md#read-an-exchange-locally), run the following commands in the MLX environment. The checks include the answer token boundaries. `read` uses the same decoder for the 28 label scores and ten yes-or-no readings per message. It reads one message at a time. It never calls an outside service.

```sh
python -m training.voices check
python -m training.voices read
cmp .cache/affect/voices/local.json benchmarks/affect/voices/answers/local.json
```

The [answer files](../benchmarks/affect/voices/answers/) preserve the outside sessions. To score another run, put your `local.json` and the reader folders together in a separate directory and pass it to `compare --answers`. Missing packets don't earn a score. Use the same complete roster for a direct comparison of adjusted intervals. `qualified.question` checks the optional command against the original maximum, combined scores and single orders. `orders_helped` checks a different claim: whether both orders beat each order alone.

#### Change who feels it

The [second set of pairs](../data/affect/sharing.tsv) tests whether the writer shares a reaction, takes someone else's place, or feels something that neither person felt before. The [60 calibration messages](../data/affect/sharing_calibration.tsv) come from four different writing sessions. Replay the comparison on a CPU:

```sh
python -m training.sharing compare
for file in comparison readings; do
    cmp ".cache/affect/sharing/$file.json" "benchmarks/affect/sharing/$file.json"
done
python -m unittest discover -s tests -k test_shared_feelings -v
```

`schedule` lists the changes in file order: `S` for shared, `M` for moved and `T` for a change of time or scope. `readings.json` uses the same five bits as the first test. `people` counts the strongest of the four answers for the feeling that changes. Columns mean writer alone, both, someone else alone, neither and tie. The [scoring rule](sharing.md) uses both answers that include the writer.

To check the [outside packets](../benchmarks/affect/sharing/answers/), run `python -m training.sharing questions --packet 1 | shasum -a 256` and repeat with `2`. Compare the digests with `source.packets`. To repeat the 4,400 questions and 160 original readings locally, run these commands in the MLX environment:

```sh
python -m training.sharing check
python -m training.sharing read
cmp .cache/affect/sharing/local.json benchmarks/affect/sharing/answers/local.json
```

`read` writes the cutoffs before it reads the test pairs. To score different answers, use `compare --answers` with a directory containing `local.json` and one folder per outside reader. The comparison refits both sets of cutoffs from the calibration scores. It stops if they differ from the saved values.

#### Vary the two reactions independently

The [four-version test](holder.md) asks about one specified feeling. Replay it on CPU using the [saved answers](../benchmarks/affect/holder/answers/). The comparison fits the three logistic rules again using only the earlier [60 calibration messages](../data/affect/sharing_calibration.tsv) and their local readings.

```sh
python -m training.holder compare
for file in comparison readings; do
    cmp ".cache/affect/holder/$file.json" "benchmarks/affect/holder/$file.json"
done
python -m unittest discover -s tests -k test_holder_replay -v
```

`readings.json` lists 160 decisions per reader, four per [situation](../data/affect/holder.tsv). The order is neither, other person alone, writer alone, both. The intended answers are `0 0 1 1`. A `-1` counts as an error. `unstable` counts pairs where only the other person’s reaction changes and the reader switches answers or gives an invalid one.

To check the four packets, compare `python -m training.holder questions --packet 1 | shasum -a 256` through packet 4 with `source.packets`. To repeat the 640 questions and 160 original readings in the MLX environment:

```sh
python -m training.holder check
python -m training.holder read
cmp .cache/affect/holder/local.json benchmarks/affect/holder/answers/local.json
```

Use `compare --answers` to score a different directory containing `local.json` and the outside reader folders. The [report](../benchmarks/affect/holder/) distinguishes a gain from changing the question from a gain due to fitting two weights together.

#### Keep the quotation fixed

The [quotation test](quoted.md) uses the same nine local rules, with four choices and the earlier cutoffs as the proposed rule. It keeps each quote intact in all four versions. Replay the [first answers](../benchmarks/affect/quoted/answers/) on CPU:

```sh
python -m training.holder compare --study quoted
for file in comparison readings; do
    cmp ".cache/affect/quoted/$file.json" "benchmarks/affect/quoted/$file.json"
done
```

For either study, `compare` refits the three logistic rules from the earlier calibration readings and checks the SHA-256 of the fitted values in `answers/local.json`. We keep those coefficients local. To repeat question generation, the token check or inference, use the same `training.holder` commands above with `--study quoted`. The new packets and file paths use `quoted` instead of `holder`.

In [the report](../benchmarks/affect/quoted/), `changed` counts correct switches when the meaning of the quotation changes. `unstable` counts switches when only the companion changes. `exchange` enumerates all ways to swap two readers’ results by writing session. The story order follows the [writing schedule](quoted_writers.md).

#### Train on ordinary and quoted stories

The [written statements test](stance.md) uses the previous two studies for training. On CPU, replay the [five new sets of decisions](../benchmarks/affect/stance/decisions.json), refit the earlier logistic controls and score them alongside the outside readers:

```sh
python -m training.holder compare --study stance
for file in comparison readings; do
    cmp ".cache/affect/stance/$file.json" "benchmarks/affect/stance/$file.json"
done
python -m unittest discover -s tests -k test_holder_replay -v
```

To retrain, use the MLX environment and keep the cached states for all three studies. The following commands check each set of local answers before fitting. The five fits use the first 320 messages for training or a subset of them. They predict the final 160 separately, without consulting the other versions of each story.

```sh
for study in holder quoted stance; do
    python -m training.holder check --study "$study"
    python -m training.holder read --study "$study"
    cmp ".cache/affect/$study/local.json" "benchmarks/affect/$study/answers/local.json"
done
python -m training.stance
cmp .cache/affect/stance/decisions.json benchmarks/affect/stance/decisions.json
```

The [comparison](../benchmarks/affect/stance/) uses the same four message positions and four kinds of quotation as before. `candidate` is the paired fit using both internal states and both answer margins. `unpaired` drops the training pairs. `ordinary` drops quoted training examples. `states` and `margins` each omit one source of information. The coefficients and continuous scores in `verify.npz` stay local.

#### Interpret one marked line

The [quoted line test](meaning.md) supplies one span in curly quotes. Each reader has to decide if it expresses the writer’s current position and, if so, whether it conveys a feeling, wish or need. On CPU, replay the [saved readings](../benchmarks/affect/meaning/answers/) and the comparisons across writing sessions:

```sh
python -m training.meaning compare
for file in comparison readings; do
    cmp ".cache/affect/meaning/$file.json" "benchmarks/affect/meaning/$file.json"
done
python -m unittest discover -s tests -k test_meaning -v
```

`readings.json` follows the [note pairs](../data/affect/meaning.tsv) in file order, first then second. Codes 0 through 3 mean no current view, feeling, wish and need. A missing or invalid answer is −1. Run `python -m training.meaning questions --packet 1 | shasum -a 256` and repeat with `2` to check `source.packets`. No outside answers enter training.

To recreate the 592 readings and the transfer fit, use the [MLX setup](../README.md#read-an-exchange-locally). The fit uses 80 earlier clauses. The CPU replay checks its decisions but cannot recover the hidden states from them.

```sh
python -m training.meaning read
cmp .cache/affect/meaning/local.json benchmarks/affect/meaning/answers/local.json
```

To compare the direct and split questions on your own note, pipe it to `python -m training.meaning try`. Mark one nonempty line with “curly quotes”. The command uses six readings, saves nothing and returns the marked words with two forced choices. It doesn't run the trained comparison. `none` means the reader didn't attribute this line to the writer now. It says nothing about the rest of the note.

#### Read one phrase in four contexts

The [four-context test](frames.md) holds the marked phrase fixed across four notes. Replay all readers on CPU and compare the output with the [published results](../benchmarks/affect/frames/):

```sh
python -m training.frames compare
for file in comparison readings; do
    cmp ".cache/affect/frames/$file.json" "benchmarks/affect/frames/$file.json"
done
```

Read each row left to right after the ID. The codes are the same as above. `python -m training.frames questions --packet 1` prints the first outside packet. Each of the four packets contains just one version of each phrase. The replay verifies the inputs and scores the recorded decisions. To regenerate the states and the fits on MLX, first run `python -m training.meaning read`, then:

```sh
python -m training.frames fit
python -m training.frames read
cmp .cache/affect/frames/local.json benchmarks/affect/frames/answers/local.json
```

The digest from `fit` should match `fit` in the comparison. Pipe a single note with one marked phrase to `python -m training.frames try` to compare the direct question, split question and both trained filters. This reads the note six times without saving it.

#### Train the four answers together

The [joint reader](reprise.md) uses the first 96 notes as training data and tests on [96 different notes](../data/affect/reprise.tsv). To use it locally after [MLX setup](../README.md#read-an-exchange-locally), run `prepare` once. This generates 384 readings of the public training notes. It saves those features locally and prints a digest of the fits. `try` uses four passes per note. It neither stores the note nor compares it with other test cases.

```sh
python -m training.reprise prepare
printf '%s\n' 'I said we ought to save “the old date stamp” when the library moves. Scratch that. I’d keep the lending records instead.' | python -m training.reprise try
```

To replay the [recorded comparison](../benchmarks/affect/reprise/) on CPU, skip `prepare` and run:

```sh
python -m training.reprise compare
for file in comparison readings; do
    cmp ".cache/affect/reprise/$file.json" "benchmarks/affect/reprise/$file.json"
done
python -m unittest discover -s tests -k test_four_context -v
```

For all 17 local rules, run `python -m training.meaning read` and `python -m training.reprise prepare` first. Then run `python -m training.reprise read` and compare `.cache/affect/reprise/local.json` with the [first local readings](../benchmarks/affect/reprise/answers/local.json). This full test uses 576 prompts, including the question that only the earlier rules use. The fitted weights stay local. `questions --packet 1` through `4` reproduce the shuffled outside inputs just as in the first test.

#### Keep the requirement fixed

The [practical notes](roles.md) test all five feelings. On CPU, refit the five rules on earlier writing, check the digest of the coefficients and replay all readers. The [second study](direction.md) checks the decisions of four more fits on the same messages. Replaying its measurements does not refit those four models.

```sh
python -m training.roles compare
for file in comparison readings; do
    cmp ".cache/affect/roles/$file.json" "benchmarks/affect/roles/$file.json"
done
python -m training.direction compare
cmp .cache/affect/direction/comparison.json benchmarks/affect/roles/direction/comparison.json
python -m unittest discover -s tests -k test_practical_notes -v
```

For each packet, compare `python -m training.roles questions --packet 1 | shasum -a 256` and its counterpart for `2` with `source.packets`. The [first answers](../benchmarks/affect/roles/answers/) are in shuffled order. In [readings.json](../benchmarks/affect/roles/readings.json), answers follow the [notes](../data/affect/roles.tsv) and the five bits follow the earlier order. `first_extra` counts first messages with any unsupported group. The schedule follows the [writing assignments](roles_writers.md).

To recreate the four state fits, first run `training.sharing read` as above and keep its local blocks. Use the MLX environment:

```sh
python -m training.roles check
python -m training.roles read
cmp .cache/affect/roles/local.json benchmarks/affect/roles/answers/local.json
python -m training.direction train
cmp .cache/affect/direction/decisions.json benchmarks/affect/roles/direction/decisions.json
python -m training.direction compare --decisions .cache/affect/direction/decisions.json
```

Training checks the original scores against all 7,600 cached questions. The fitted coefficients and individual state vectors stay local. `candidate` names the rule being tested in each report. The first candidate appears as `logistic` in the second comparison.

#### Compare with human ratings on the same comments

The [transfer check](comments.md) draws 256 comments from the earlier English BRIGHTER test without using their labels. Reproduce the [eight sets of BRIGHTER scores](emotions.md#repeat-the-comparison-on-apple-silicon) and keep them in `.cache/`. Check the [source terms](../references.MD#what-emotions-do-readers-hear-in-a-comment) first. Run the following locally in the MLX environment:

```sh
python -m training.comments check
python -m training.comments read
python -m training.comments compare
cmp .cache/goemotions/focus/voice-comments/comparison.json benchmarks/affect/voices/comments.json
```

The first step verifies the revision, score files, comment order and all 2,560 question lengths. The second saves blocks of 64 readings and can resume. The last step scores the same five groups on the same comments for all 19 settings. `gaps` subtracts each row from `question`. `simultaneous` adjusts across all 18 differences. We publish [aggregate counts and intervals](../benchmarks/affect/voices/comments.json) only. Keep the comments, ratings and per-message files local.

#### Ask what the speaker might have felt

Keep the earlier score files and question blocks. The [perceived emotion test](perceived.md) first uses 384 different comments, then returns to the original 256. Neither sample sets a cutoff. Run locally:

```sh
python -m training.perceived check
python -m training.perceived read
python -m training.perceived compare
cmp .cache/goemotions/focus/perceived/comparison.json benchmarks/affect/voices/perceived.json
```

`check` verifies all 6,400 questions and the eight classifiers. `read` saves blocks of 64 readings. `compare` checks the earlier decisions before scoring the replay. The [report](../benchmarks/affect/voices/perceived.json) gives the new sample under `main` and the original sample under `replay`. The intervals adjust for 34 and 35 comparisons respectively. `ahead` requires a lead over all four ways of combining a classifier’s scores. Keep these research inputs and individual predictions on your machine.

#### Replay the disagreements

Keep the local scores from the previous two steps. The [third vote](settle.md) uses the same 9B model’s classifier only where the two answer orders disagree. No new inference or fitting is necessary.

```sh
python -m training.settle
cmp .cache/goemotions/focus/perceived/settle.json benchmarks/affect/voices/settle.json
```

The [counts](../benchmarks/affect/voices/settle.json) use anger, fear, joy, sadness and surprise in that order. `changes.right` counts correct answers among disagreements only. `corrected` and `spoiled` compare the vote with adding both margins. Both samples are replays.

### Check the writer's own reaction

To replay [the scores](../benchmarks/affect/focus/) without a decoder, use the CPU environment below. The test reads both answer batches and the local readers’ saved choices, then checks every pair and the paired intervals.

```sh
.venv/bin/python -m unittest discover -s tests -k test_writer -v
```

To verify the actual `writer` command's two answers for each message, you need only the [local reader setup](../README.md#read-an-exchange-locally). This reads each message independently. It doesn't use the saved features or contact another model.

```sh
M=.cache/mlx/bin/python
"$M" -m training.focus_exam verify
```

To refit the [writer classifier](focus.md), use the [training environment and data](emotions.md#repeat-the-comparison-on-apple-silicon) and the earlier eight-choice results above. The export folds the correction and the starting scores into one matrix and bias. It checks all 3,336 training and validation decisions before writing the file. The command leaves the packaged weights alone.

```sh
"$M" -m training.focus extract
"$M" -m training.focus fit
"$M" -m training.focus compare
"$M" -m training.focus export
cmp .cache/goemotions/focus/writer.npz socialite/writer.npz
```

To test whether a [second question about the event](appraisal.md) helps, keep the original `focus` files. Run these commands on the GoEmotions comments before evaluating any further personal stories:

```sh
"$M" -m training.appraisal extract
"$M" -m training.appraisal fit
"$M" -m training.appraisal compare
cmp .cache/goemotions/focus/appraisal/comparison.json benchmarks/affect/appraisal/comparison.json
```

In `.cache/goemotions/focus/appraisal/comparison.json`, `both` uses both readings of each comment. `double` repeats the first reading. `shuffled` mixes up the second readings during training. At evaluation every reader sees only the message under test. `false_feelings` counts how often the reader named an emotion on a comment that raters marked neutral.

The [second question failed the development check](../benchmarks/affect/appraisal/). We didn't use this classifier on the remaining accounts.

Run each specialist locally with the pinned files from `training.specialists`. You only need one checkpoint on disk at a time. We used CPU inference for these 256 messages. To inspect the anonymous questions, use `training.focus_exam questions --batch 1` and `--batch 2`. The comparison reads the [first replies](../benchmarks/affect/focus/answers/) from disk.

```sh
"$M" -m training.focus_exam local
for model in vvg modern-large modern-english ultra modern-base roberta emoaxis; do
    "$M" -m training.specialists "$model" prepare || break
    "$M" -m training.focus_exam specialist --include "$model" || break
done
"$M" -m training.focus_exam compare
cmp .cache/goemotions/focus/comparison.json benchmarks/affect/focus/comparison.json
```

### Check what happens on human comments

Keep the development states and [earlier eight-choice reports](../benchmarks/affect/choice-fusion/). The [transfer check](writer_transfer.md) freezes the development fit before scoring the same 2,346 human comments as the earlier test. Our proposed combination failed the development checks. The test still evaluates the two answers the packaged command returns. `replay` uses cached scores and never loads the decoder.

```sh
"$M" -m training.writer_transfer fit
cmp .cache/goemotions/focus/transfer.json benchmarks/affect/focus/transfer.json
selection=50b5c8f417f5b446e4927c8cfa1d4947ff1bf2ae7c8fb9733ad91f26a5879bdf
"$M" -m training.writer_transfer test --selection "$selection"
"$M" -m training.writer_transfer replay --selection "$selection"
cmp .cache/goemotions/focus/test.json benchmarks/affect/focus/test.json
```

The [withholding check](caution.md) uses the saved scores from both comparisons. It learns cutoffs on development comments only. Compare readers at the same answer count, and keep a withheld answer separate from a neutral reading.

```sh
"$M" -m training.caution
cmp .cache/goemotions/focus/caution.json benchmarks/affect/focus/caution.json
```

To [average the two readings](averaging.md), keep those same scores and the original eight-choice results. Only the first command needs the decoder. It asks the writer question on the earlier 256 messages. Both runs check every earlier decision, including outside replies, and report neutral errors separately on all three sets.

```sh
"$M" -m training.averaging
"$M" -m training.averaging --replay
cmp .cache/goemotions/focus/averaging.json benchmarks/affect/focus/averaging.json
```

Keep the cached training and development states for the [distance comparison](nearness.md). It uses no new model calls. The script compares a switch based on the fifth closest training comment with a switch based on word count.

```sh
"$M" -m training.nearness
cmp .cache/goemotions/focus/nearness.json benchmarks/affect/focus/nearness.json
```

The [disagreement study](assignment.md) asks when to choose the original classifier over the writer question. Keep the same cached predictions and question states. The script verifies the digests and reads 64 messages at a time. It needs no decoder or network access. It prints aggregate counts, confusion matrices and the coefficients for every fold. No comment text or individual answer appears in the report.

```sh
"$M" -m training.assignment > .cache/goemotions/focus/assignment.json
shasum -a 256 .cache/goemotions/focus/assignment.json
```

### Check accounts with the emotion words hidden

The [crowd-enVENT test](accounts.md) needs the MLX environment, the 9B decoder, the two CPU controls assembled above, and the GoEmotions and BRIGHTER files. Prepare the CaSiNo and CHIARO sources to check for repeated texts. No training on these accounts is necessary. `read` saves batches of 24 locally. `compare` checks the batches, runs the CPU readers and repeats the paired draws.

```sh
M=.cache/mlx/bin/python
"$M" -m training.beneficiaries prepare
"$M" -m training.scene prepare
"$M" -m training.accounts prepare
"$M" -m training.accounts read
"$M" -m training.accounts compare
cmp .cache/affect/crowd/comparison.json benchmarks/affect/focus/accounts.json
```

Only the [aggregate report](../benchmarks/affect/focus/accounts.json) is for publication. In each matrix rows give the writer’s label and columns give the prediction. The last column counts rejections. Amusement has no reference examples, so its recall is undefined.

### Compare twelve feelings on masked accounts

Use the same sources, controls and [MLX and PyTorch environment](emotions.md#repeat-the-comparison-on-apple-silicon) as above. Follow [BamNLP’s research guidance](https://www.emotionanalysis.de/ethics/). Keep the accounts, predictions, features and weights local. Only `fetch` downloads the two [pinned specialist checkpoints](masked_models.json). It doesn't load the accounts.

```sh
M=.cache/mlx/bin/python
P=.cache/goemotions/focus/masked
"$M" -m training.masked fetch --model deberta
"$M" -m training.masked fetch --model xlmr
"$M" -m training.masked check
"$M" -m training.masked extract
"$M" -m training.masked train
```

`check` verifies input lengths, answer tokens and the earlier sample. `extract` reads only the training and validation descriptions into the decoder. It can resume from complete batches of 64. Inspect `selection.json` before evaluating on the remaining accounts. `selected` names the reader that won on validation under the [fixed selection rule](masked.md). Keep the printed digest with the run.

`train` also fits [two classifiers that can return several answers](cutoffs.md). Both use the selected reader's inputs. Only `weighted` gives rare positive examples more weight. Check the twelve validation cutoffs for each classifier under `thresholds`. Neither classifier takes part in the original selection.

```sh
fit=$(shasum -a 256 "$P/selection.json" | cut -d' ' -f1)
"$M" -m training.masked local --fit "$fit"
"$M" -m training.masked specialist --model deberta --fit "$fit"
"$M" -m training.masked specialist --model xlmr --fit "$fit"
"$M" -m training.masked compare --fit "$fit"
```

In `comparison.json`, `twelve` requires one answer. `sets` uses the specialists' own thresholds. `seven` restricts the answers to categories the original readers share. A `_common` table omits inputs that any reader in that comparison couldn't read in full. A positive `delta` in these tables favors the selected local fit.

In `binary_first` and `binary_sets`, a positive `delta` favors `weighted`. The first table takes the highest score. The second lets each classifier return all answers that pass its cutoffs. Compare readers within a table only.

### Check the speaker's emotion in context

Use the [MLX environment and 9B decoder](emotions.md#repeat-the-comparison-on-apple-silicon). You don't need the specialist checkpoints. `fetch` downloads the [CEI files](../references.MD#what-does-a-speaker-feel-behind-an-indirect-remark), checks all 2,100 archived questions against the original text and compares both releases' votes. The remaining steps run offline. `extract` saves batches of 16. You can resume it after an interruption.

```sh
M=.cache/mlx/bin/python
"$M" -m training.cei fetch
"$M" -m training.cei extract
"$M" -m training.cei fit
cmp .cache/affect/cei/fit.json benchmarks/affect/cei/fit.json
```

Review the [validation results](../benchmarks/affect/cei/fit.json) before reading the test results. If your record differs, compare input digests and fit residuals. Freeze your own run and label it separately. `test` loads all splits to check the source data. It verifies the fit, weights and earlier input digests before extracting features for the last 41 cases.

```sh
fit=$(shasum -a 256 .cache/affect/cei/fit.json | cut -d ' ' -f 1)
"$M" -m training.cei test --fit "$fit"
"$M" -m training.cei compare --fit "$fit"
cmp .cache/affect/cei/comparison.json benchmarks/affect/cei/comparison.json
```

Keep the texts, individual votes and model answers local. The [comparison](../benchmarks/affect/cei/) separates 300 questions without training from 41 held-out questions after training. The matrices put the reference label on the rows and predictions on the columns. The final column counts missing answers. `split_label_correct` scores the same predictions against the alternate answer key.

### Does removing a common answer bias help?

First prepare the [writer](#check-the-writers-own-reaction), [speaker](#check-the-speakers-emotion-in-context) and [two-person](#check-the-reactions-of-two-people) training and validation scores. The [correction](priors.md) subtracts each answer’s average training score. It needs no new decoder calls.

```sh
.cache/mlx/bin/python -m training.priors
cmp .cache/affect/priors.json benchmarks/affect/priors.json
```

On validation, the correction raised correct answers from 8 to 9 of 48 speakers and from 38 to 53 of 200 roles. Both adjusted intervals included zero. On 2,312 comments the count fell from 1,371 to 1,034. The reader assigned a feeling to **1,053 of 1,591 neutral comments**, up from 680. We [rejected the correction](../benchmarks/affect/priors.json) before testing it on any further examples.

### Check whom a request is for

The [CaSiNo comparison](beneficiaries.md) uses the published `signals` reader. It needs the MLX environment, decoder, GoEmotions and BRIGHTER files from the [setup above](emotions.md#repeat-the-comparison-on-apple-silicon). It doesn't need the seven specialist checkpoints. `prepare` downloads the pinned source and selects the sample. The next two commands run offline. You can resume `read` after an interruption.

```sh
.cache/mlx/bin/python -m training.beneficiaries prepare
.cache/mlx/bin/python -m training.beneficiaries read
.cache/mlx/bin/python -m training.beneficiaries compare
cmp .cache/affect/beneficiaries/comparison.json benchmarks/affect/beneficiaries/comparison.json
```

Keep the turns and answers under `.cache/affect/beneficiaries/` on your machine. Only `comparison.json` contains aggregate results. The two reference groups describe negotiating strategies. They do not establish a person's actual needs.

### Separate a wish from a requirement

Use the [MLX and PyTorch environment](emotions.md#repeat-the-comparison-on-apple-silicon) and 9B decoder. The [fictional situations](../data/affect/conditions.tsv) ship with this repository. You don't need an external dataset. Check the 1,296 questions before extracting features. The decoder sees one passage and one question at a time.

```sh
M=.cache/mlx/bin/python
"$M" -m training.conditions check
"$M" -m training.conditions extract
"$M" -m training.conditions compare
```

Inspect `.cache/goemotions/focus/conditions/comparison.json`. In each pair of decisions, the preference comes first. The labels run from zero to two in the column order of the [writing instructions](condition_writers.md). `complete` counts passages with both answers right. `constraint_triples` requires both answers right across all three changes in access. `situations` requires all nine combinations. Compare the 48 situations across the eight held-out sessions. See the [decision rules](conditions.md) before interpreting a difference.

The first fit made more unsupported claims of necessity than the original questions. The [second comparison](support.md) uses the same writing. It asks for evidence of each preference and each practical constraint separately. Keep the first fit and reading files in place. Run:

```sh
"$M" -m training.support check
"$M" -m training.support extract
"$M" -m training.support compare
```

In `.cache/goemotions/focus/conditions/support/comparison.json`, `support` gives the four yes or no answers grouped by field before training. A conflict counts as a miss even when the correct answer is unknown. `results` compares the six new fits and all eight original readings. The `matched` reader gets all four checks in addition to the original preference and necessity questions.

To [limit false requirements](necessity.md), keep both sets of readings and run the following command. It reuses the recorded states. It doesn't load the decoder or read new stories.

```sh
"$M" -m training.necessity
"$M" -m training.necessity_order
```

Check `.cache/goemotions/focus/conditions/necessity/comparison.json`. `boundaries` lists the cutoffs, each fitted without the named writing session. Compare `fixed` with `fixed_cut` to see the cost of withholding uncertain claims. A `triple` here checks only necessity. The [first two comparisons](../benchmarks/affect/conditions/) also required the preference to be right.

The [cutoff diagnostic](necessity_order.md) checks the saved decisions before ranking the held-out scores. In the same folder, `order.json` shows how many true requirements a cutoff could recover **with access to the answers**. Index seven in `universal` allows seven false requirements. The same index in `by_session` splits that budget among eight separate cutoffs. Neither number measures a new reader.

#### Ask what would work without the option

After the cutoff diagnostic, ask [about the alternatives](routes.md). Each passage gets six orders of the same answers, first as definitions alone and then with names. The model sees only one question at a time.

```sh
"$M" -m training.routes check
"$M" -m training.routes extract
"$M" -m training.routes compare
```

In `.cache/goemotions/focus/conditions/routes/comparison.json`, compare `named_agree` with `named_mean`. The first leaves the answer open when any order disagrees. The second uses the highest average score after restoring the answers to their original order. `audit` shows where changing just the order changed the answer.

#### Train against the most convincing false requirements

If `qualified` is false in the substitute comparison, keep its cached scores and states. Run the [ranking experiment](priority.md) in the same environment:

```sh
"$M" -m training.priority
```

In `.cache/goemotions/focus/conditions/priority/comparison.json`, compare `extra_hard` with `extra_all` to isolate the effect of giving difficult cases more weight. Compare it with `base_hard` to check whether asking about substitutes helps. Each score in `results` uses a cutoff fitted without that writing session. `order` shows what a cutoff could do with the answers visible. Keep those numbers separate.

#### Check the evidence for both conclusions

The [missing-premise experiment](bridge.md) revisits only the 103 actions the earlier vote called essential. To repeat the comparison on CPU, use the saved [letter scores](../benchmarks/affect/conditions/bridge/answers.json):

```sh
python -m training.bridge compare
cmp .cache/goemotions/focus/conditions/bridge/comparison.json benchmarks/affect/conditions/bridge/comparison.json
```

For fresh readings run `python -m training.bridge check`, then `python -m training.bridge read` in the MLX environment. Pass `--answers .cache/goemotions/focus/conditions/bridge/answers.json` to `compare`. Each row of `audit.by_truth` counts support for neither conclusion, only a requirement, only an alternative or both, in that order. [See how many real requirements each check discarded](../benchmarks/affect/conditions/#a-stricter-question-discarded-every-real-requirement).

### Check which preference still holds

To rescore the [saved answers](../benchmarks/affect/preferences/answers/) on CPU, run the following commands. The first prints one packet of 48 questions. No packet includes two versions of a situation.

```sh
M=.cache/mlx/bin/python
P=.cache/goemotions/focus/conditions/preferences
"$M" -m training.preferences questions --packet 1
"$M" -m training.preferences compare
cmp "$P/comparison.json" benchmarks/affect/preferences/comparison.json
```

To train the four local classifiers, first [extract the original passages](#separate-a-wish-from-a-requirement). Save the digest that `fit` prints before you check the [new stories](../data/affect/preferences.tsv). Keep these weights local. Read each test passage with the frozen decoder and all four classifiers. To compare your readings with the same outside answers, use a separate directory:

```sh
FIT=$("$M" -m training.preferences fit)
"$M" -m training.preferences check
"$M" -m training.preferences read --fit "$FIT"
mkdir -p "$P/replay"
cp -R benchmarks/affect/preferences/answers/. "$P/replay/"
cp "$P/fit.json" "$P/local.json" "$P/replay/"
"$M" -m training.preferences compare --answers "$P/replay"
```

In `comparison.json`, `correct` counts individual answers. `complete` requires all three answers for a situation. `invented` counts positive or negative preferences attributed to people whose wishes the text leaves open. The [decision rules](preferences.md) use whole writing sessions for uncertainty. This test doesn't ask whether the person has another workable option.

#### Try an example without saving the passage

After [setting up the 9B reader](../README.md#read-an-exchange-locally), run [Mina's example](../README.md#who-chose-the-handwritten-price-tags). You don't need a local fit for the [evidence check](../benchmarks/affect/current/). Pass one JSON object on standard input. Keep the person, goal and option on one line each. Each complete question must fit in 512 tokens.

The command prints one `preference`: `prefer`, `avoid` or `unclear`. It checks four possible sources of evidence in four orders, then the direction of the preference in both orders. A tie on either question gives `unclear`.

To run the earlier readers instead, replace `socialite.context preference` with `training.try_preference --fit "$FIT"`. Use the digest from the fit above. `question` is the decoder's first choice. `scores` uses the three answer scores. `combined` adds the hidden state from the same pass. Change only `passage` and compare your output with these local runs:

| Passage | `preference` | `question` | `scores` | `combined` |
| --- | --- | --- | --- | --- |
| They put Mina on the morning crew without asking. | `unclear` | `unclear` | `unclear` | `unclear` |
| Mina asked for the morning shift because afternoons are for fencing practice. | `prefer` | `prefer` | `prefer` | `prefer` |
| Mina says she would rather work any shift except mornings. | `avoid` | `avoid` | `avoid` | `avoid` |

The first passage describes an assignment. It leaves Mina's preference open. These examples illustrate the answer format. For a case where the earlier readers disagree, see [Cora's workshop](../benchmarks/affect/preferences/).

The command makes no network request and writes no passage, feature or result to disk. Your shell can keep command history, so pipe private input from a trusted source instead of pasting it into a command. These are experimental readings. Neither agreement nor a confident answer implies permission to keep or act on a preference.

#### Ask the question both ways

To check [reversed questions](opinion.md) on the same passages, use the first readings above. The comparison replays the published [token scores](../benchmarks/affect/preferences/opinion/answers.json) on CPU:

```sh
"$M" -m training.opinion compare
cmp "$P/opinion/comparison.json" benchmarks/affect/preferences/opinion/comparison.json
```

To generate those scores locally, run `training.opinion check`, then `training.opinion read` with the same interpreter and decoder. Pass `--answers "$P/opinion/answers.json"` to `training.opinion compare`. `counts` gives the number of disagreements and ties. `results` counts missing preferences separately from preferences read backwards. This second use of the passages is a development comparison.

#### Check for evidence before choosing a direction

One [question](basis.md) asks what evidence there is for a preference. Another asks which way the person leans. A [separate fit](evidence_fit.md) learns when to leave that second question unanswered. Replay both comparisons on CPU:

```sh
"$M" -m training.basis compare
cmp "$P/basis/comparison.json" benchmarks/affect/preferences/basis/comparison.json
"$M" -m training.evidence_fit compare
cmp "$P/evidence_fit/comparison.json" benchmarks/affect/preferences/evidence_fit/comparison.json
```

In `basis/comparison.json`, `diagnosis` uses the answer key to correct one decision at a time. Only `results` contains predictions. In `evidence_fit/comparison.json`, `gate` learns to recognize evidence. `fixed_direction` uses the same direction scores without training that second classifier. All seven new fits hold out one writing session at a time. Their scores describe development on the old test, not performance on another test.

To refit, keep the features from `training.preferences read`. Run `training.basis check` and `training.basis read`, then compare `"$P/basis/answers.json"` with the [published scores](../benchmarks/affect/preferences/basis/answers.json). The fit checks those scores against the local features. Run `"$M" -m training.evidence_fit train`, then pass `--training "$P/evidence_fit/training.json"` to `training.evidence_fit compare`.

#### Test the evidence questions on new situations

The [second test](current.md) uses [144 different passages](../data/affect/current.tsv). Run the scoring on CPU without weights or a network connection. Print one of three packets to see what each outside reader received.

```sh
M=.cache/mlx/bin/python
P=.cache/goemotions/focus/conditions/preferences
"$M" -m training.current questions --packet 1
"$M" -m training.current compare
cmp "$P/current/comparison.json" benchmarks/affect/current/comparison.json
```

To repeat inference, keep the original classifier files from `training.preferences fit`. `read` verifies both against the recorded digests. A different fit can't reproduce this exact comparison. Run `check` to verify the token limit and answer boundaries. The decoder scores 144 direct questions, 288 reminder questions and 1,152 questions about evidence and direction, including controls.

```sh
"$M" -m training.current check
"$M" -m training.current read
cmp "$P/current/local.json" benchmarks/affect/current/answers/local.json
```

`source` uses four orders of the evidence question and two orders of the direction question. `old_presence` keeps the direct question's decision about whether to answer. `old_direction` keeps its choice between a wish and an aversion. `binary` reduces the evidence question to two options. `first` uses one evidence order. The [scoring rules](current.md#what-would-count-as-a-gain) keep these controls separate from the earlier readers and the outside models.

#### Train on one set of situations and predict the other

The [transfer test](strength.md) uses both sets as development data. It keeps the choice between a wish and an aversion fixed and learns when to withhold that choice. To fit the fourteen classifiers on CPU, use the Python environment with PyTorch. The inputs are the published scores, so you don't need the decoder.

```sh
python -m training.strength
```

Compare `totals` and `checks` in `.cache/goemotions/focus/conditions/preferences/strength/comparison.json` with the [recorded results](../benchmarks/affect/current/strength/comparison.json). Each `panels` entry names the set it trained on. Check both directions separately before using the total. Keep the fitted weights local.

### Check six questions about the speaker and other people

Use the [MLX and PyTorch environment](emotions.md#repeat-the-comparison-on-apple-silicon) and the 9B decoder. The six questions use the two fictional training files and two development files in this repository. Copy the saved original readings into a fresh cache, or [regenerate them](attribution.md). Run the studies in order. They reuse the same 4,620 questions.

```sh
M=.cache/mlx/bin/python
mkdir -p .cache/affect/dev
cp -n benchmarks/affect/attribution/dev/original.json .cache/affect/dev/original.json
"$M" -m training.presence extract
"$M" -m training.presence fit
"$M" -m training.presence compare
"$M" -m training.presence_joint
"$M" -m training.presence_pooling
"$M" -m training.presence_contrasts
for name in fit selection interactions pooling contrasts; do
    cmp ".cache/affect/presence/$name.json" "benchmarks/affect/presence/$name.json"
done
```

Each row below counts exact sets across 96 development passages and 34 earlier controls. A swap gives a signal to the wrong person. An extra is a claim unsupported by the reference. The counts can overlap. A correct set says nothing about whether the reader could quote supporting words.

| Reader | Exact sets | Extra claims | Swaps | Wishes found | Requirements found |
| --- | ---: | ---: | ---: | ---: | ---: |
| `signals` | 103 | 13 | 1 | 50 | 33 |
| [Six independent questions](presence.md) | 94 | 23 | 4 | 47 | 32 |
| [Learn which answers occur together](presence_joint.md) | 105 | 19 | 8 | 48 | 32 |
| [Share part of each question's weights](presence_pooling.md) | 98 | 19 | 3 | 48 | 30 |
| [Compare evidence by owner and kind](presence_contrasts.md) | 99 | 22 | 4 | 48 | 31 |

The last method got 435 of 640 training passages right when each writer's work was held out in turn. The independent reader got 403. The gain did not carry over to a win against `signals` on the two development panels. [None qualified](../benchmarks/affect/presence/) for a fresh test.

We also [compared competing readings of the same quote](alternatives.md). This time the question was whether to change a claim from implied to stated. The new check accepted both the right person and the right kind of claim in 120 of 222 supported cases. It also accepted 11 unsupported alternatives. On the 96 development passages it upgraded six claims using context. **One of those six was unsupported.** We kept the existing reader.

We tried [matching curly and straight quotes](recover.md) before discarding an entire reading. This recovered eight responses, all from the same writing session. Even with the earlier whole-passage check, it got 65 of 96 passages and 11 of 20 pairs right. The minimums were 66 and 12.

### Interpret a short answer in context

“The early ferry.” Which boat do you want, or which boat do you need to catch? We asked about the speaker’s current feeling, wish or requirement on [39 short replies](replies.md) from the two development sets. Each reader had to get all the speaker’s kinds right. We didn't grade the quote or the interpretation. Each of 15 repeated replies required a different answer after the question changed.

| Reading | Later /34 | Earlier /5 | Both right on switches /15 | Extra claims | Missed claims | False needs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `signals` | 25 | 5 | 9 | 4 | 2 | 0 |
| Six questions, raw | 22 | 3 | 9 | 11 | 3 | 1 |
| Six questions, trained | 29 | 5 | 11 | 4 | 1 | 2 |
| Complete the reply | 26 | 4 | 8 | 9 | 0 | 0 |
| Read the exchange directly | 25 | 4 | 8 | 10 | 0 | 0 |
| Reply alone | 13 | 2 | 0 | 10 | 14 | 0 |
| Previous turn alone | 15 | 2 | 0 | 0 | 22 | 0 |

Filling in the missing words found all 22 intended claims. It also invented nine, including two feelings that belonged to someone else. It tied `signals` at 30 of 39, below the minimum of 33. The trained comparison got 34 right but invented two needs. We kept the original reader. An abstention counts as a wrong reply even if the speaker made no claim. `signals` abstained four times.

To replay the [saved scores](../benchmarks/affect/replies/answers.json) and all four answer orders on CPU:

```sh
python -m training.replies compare
cmp .cache/affect/replies/comparison.json benchmarks/affect/replies/comparison.json
```

For a new run, first reproduce the [six questions](#check-six-questions-about-the-speaker-and-other-people) and keep their local training and development files. Run `python -m training.replies check` and `python -m training.replies read` on the same decoder. Then pass `--answers .cache/affect/replies/answers.json` to `compare`. The [results](../benchmarks/affect/replies/comparison.json) put each reader’s three decisions in feeling, wish and requirement order. A `null` means the reader abstained.

### Ask who would benefit

The [recipient question](recipient.md) combines wishes and requirements. It asks whether they belong to the speaker, someone else, both or neither. It cannot name the person or give a supporting quote. After the six-question experiment, reuse the 640 training passages, two development panels and the same decoder.

```sh
"$M" -m training.recipient extract
"$M" -m training.recipient fit
cmp .cache/affect/presence/recipient/development.json benchmarks/affect/presence/recipient.json
```

| Reader | Correct / 130 | Complete pairs / 23 | Correct where `signals` answered / 117 | Extra roles | Swaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| `signals` | 111 | 19 | 111 | 3 | 1 |
| Six questions | 107 | 20 | 97 | 12 | 3 |
| Recipient question alone | 76 | 9 | 68 | 51 | 12 |
| Answer scores only | 104 | 16 | 92 | 18 | 11 |
| Internal state only | 121 | 22 | 108 | 2 | 0 |
| Internal state and answer scores | 117 | 20 | 104 | 4 | 1 |

The [proposed joint fit](../benchmarks/affect/presence/recipient.json) recovered all 13 cases where `signals` withheld an answer, but lost seven net matches on the other 117. On the 34 earlier controls it fell from 31 to 26. The internal state alone scored higher overall but was a comparison, not our chosen reader. Neither result justifies changing `signals`.

The [second look](second_look.md) asks only about parser abstentions. Keep the CaSiNo files local. Both commands check the original fictional and human comparisons first. This diagnostic cannot supply quotes or authorize a new claim.

```sh
"$M" -m training.second_look
"$M" -m training.second_look --replay
cmp .cache/affect/presence/recipient/second-look.json benchmarks/affect/presence/second-look.json
```

### Check the reactions of two people

Use the same environment and decoder. Review the [CHIARO terms](../references.MD#how-do-two-people-react-to-the-same-event) first. `prepare` retrieves the pinned scenes. `extract` and `fit` use the 800 training and 100 validation scenes. Check the selection against the published file before advancing. The digest below identifies our run. A different fit needs its own record and digest.

```sh
M=.cache/mlx/bin/python
"$M" -m training.scene prepare
"$M" -m training.scene extract
"$M" -m training.scene fit
cmp .cache/affect/chiaro/selection.json benchmarks/affect/chiaro/selection.json
selection=764f3089988d40ae82f5f130d4ec93bab5fbdfaf3cfbb77b58ff96939aa8425b
"$M" -m training.scene test --selection "$selection"
"$M" -m training.scene archive --selection "$selection"
"$M" -m training.scene compare --selection "$selection"
cmp .cache/affect/chiaro/comparison.json benchmarks/affect/chiaro/comparison.json
"$M" -m training.together extract --selection "$selection"
"$M" -m training.together compare --selection "$selection"
cmp .cache/affect/chiaro/together/comparison.json benchmarks/affect/together/comparison.json
```

`archive` downloads eleven existing sets of answers. Keep them and the CHIARO inputs local. The [fictional pairs](../benchmarks/affect/together/) use a separate set of new answers. To recover the questions, run `python -m training.together questions --batch 1` and repeat with `--batch 2`. The answers in each batch refer to those numbers, not to the order of rows in the data file.

### Name the person before answering

Keep the original `selection`, the CHIARO inputs and the writer training comments. Start with the [answer format controls](voice.md). The [person-first comparison](role_field.md) tests two JSON prefixes before training. We chose a single fit on validation scenes. It uses the same 100 test scenes again, so the second test is exploratory. The [report](../benchmarks/affect/chiaro/#naming-the-person-first-helped-on-validation-only) compares it with the earlier fit in both conditions.

```sh
"$M" -m training.answer_formats --selection "$selection"
"$M" -m training.role_field pilot --selection "$selection"
"$M" -m training.role_field train --selection "$selection"
"$M" -m training.role_field fit --selection "$selection"
cmp .cache/affect/chiaro/field/selection.json benchmarks/affect/chiaro/field/selection.json
fit=06874fa6d03262e23a6da4f77ecde06cf30883c45c04c526471c562ec547e78a
"$M" -m training.role_field test --selection "$selection" --fit "$fit"
"$M" -m training.role_field compare --selection "$selection" --fit "$fit"
cmp .cache/affect/chiaro/field/comparison.json benchmarks/affect/chiaro/field/comparison.json
```

We also [changed the point of view](perspective.md) and scored the full names of the emotions. The [combined reading](../benchmarks/affect/chiaro/perspective/validation.json) failed to beat both questions separately on the validation scenes. To repeat the comparison, use `"$M" -m training.perspective --selection "$selection"`. Add `--replay` to use saved scores.

The [outcome experiment](outcomes.md) reuses the same person-first questions and validation scenes. It generates a description for each person, then compares the right description, the other person's description and no description. The [result](../benchmarks/affect/chiaro/#a-description-helped-the-question-but-fell-short-of-the-trained-reader) did not qualify for a test. The replay uses the saved scores and lengths. It cannot recover the descriptions.

```sh
"$M" -m training.outcomes --selection "$selection"
"$M" -m training.outcomes --selection "$selection" --replay
cmp .cache/affect/chiaro/outcomes/validation.json benchmarks/affect/chiaro/outcomes/validation.json
```

### Change the training partners, then test on new stories

Keep the environment, `selection` and cached states from the previous commands. This experiment needs the [GoEmotions files](emotions.md#repeat-the-comparison-on-apple-silicon), but no specialist checkpoints. Both fits use exactly the same 240 comments. Only the pairing changes. Freeze both fits before scoring the 160 reserved comments. The published digest identifies our two fits together.

```sh
"$M" -m training.mixed_roles extract --selection "$selection"
"$M" -m training.mixed_roles fit --selection "$selection"
cmp .cache/affect/chiaro/writers/fit.json benchmarks/affect/writers/fit.json
fit=b39740db635cb6d5cf0bed60cc0e7a24574bdf45998b21b9ba19d9efc2417840
"$M" -m training.mixed_roles compare --selection "$selection" --fit "$fit"
"$M" -m training.mixed_roles replay --selection "$selection" --fit "$fit"
cmp .cache/affect/chiaro/writers/comparison.json benchmarks/affect/writers/comparison.json
"$M" -m training.events extract --fit "$fit"
"$M" -m training.events compare --fit "$fit"
cmp .cache/affect/chiaro/events/comparison.json benchmarks/affect/events/comparison.json
```

The [paired comments](../benchmarks/affect/writers/) come from different conversations. The first 40 fictional pairs motivated the experiment, so those scores only check for regressions. The [second 40 pairs](events.md) test the frozen fits on new shared events. Use `python -m training.events questions --batch 1` and `--batch 2` to inspect the anonymous packets. The scoring command reads the first answers saved in this repository. It calls no hosted model.

## Check the external comparisons on a CPU

You can verify both tables without downloading the decoder or calling a model provider. The test checks the frozen inputs and weights, orders the scripts, and scores the anonymous responses from [round one](../benchmarks/contrast/answers) and [round two](../benchmarks/replication/answers). It recovers Socialite's choices from the saved probabilities. This checks the arithmetic and the pairing of calls with answers. To regenerate those probabilities, run the full replay below.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -k test_call_scores_replay -v
```

### Check later answers to the same calls

The original rankings keep the responses available at the time. The [later comparison](../benchmarks/later/) reuses the two published sets of 274 single calls. Only readers missing from each round took that round again. No new answers enter training, the CSV, or the original rankings.

```sh
.venv/bin/python -m unittest discover -s tests -k test_later_answers -v
```

This check rebuilds both question packets, verifies the published hashes, and pairs each response with the saved Socialite decision. In [the results](../benchmarks/later/scores.json), `gained` counts calls only Socialite got right. `lost` counts those only the other reader got right. `missing` lists readers without a complete run. These scripts and answers were already public, so this comparison can't measure generalization to unseen calls.

For each round, `simultaneous_95_pp` compares Socialite with every outside reader who finished that round. All readers share the same 10,000 samples of 141 playful and 133 serious calls, drawn with replacement. For each sample we measure how far each gap moved from its original value. We take the largest absolute movement across readers. The 95th percentile of those maxima gives the margin on either side of each gap. The check also reproduces the original unadjusted intervals.

Each round came from six writing sessions. In `without_writer_pp`, each key identifies the session we left out. Each value gives Socialite's lead or deficit in percentage points after recalculating both rates on the other five sessions. These six omissions show whether a comparison depends on one writer. They aren't confidence intervals.

### Check whether a different cutoff could close the gap

The first 9B reader scored 84.43% on the [first 274 calls](../benchmarks/contrast/calls.json). Could it catch more jokes by requiring less evidence of play? To find the best possible score from a single cutoff, try every distinct probability, plus a cutoff below them all:

```python
import json
from pathlib import Path

first = json.loads(Path("benchmarks/contrast/calls.json").read_text())
scores = first["models"]["socialite/full"]["playful_probability"]
calls = list(zip(scores, first["cases"], strict=True))
playful = [p for p, row in calls if row["intent"] != "literal"]
serious = [p for p, row in calls if row["intent"] == "literal"]

def average(cutoff):
    caught = sum(p > cutoff for p in playful) / len(playful)
    direct = sum(p <= cutoff for p in serious) / len(serious)
    return (caught + direct) / 2

cutoffs = [-1, *scores]
print(f"{average(0.5):.2%}", f"{max(map(average, cutoffs)):.2%}")
for name, run in first["models"].items():
    if "/" in name:
        continue  # Skip local readers and controls.
    best = max(sum(p > t for p in playful) for t in cutoffs
               if sum(p <= t for p in serious) >= run["serious_correct"])
    print(name, run["serious_correct"], run["jokes_caught"], best)
```

The highest score was 87.10%: 129 of 141 playful remarks and 110 of 133 serious ones. Even that falls short of the lowest outside score, 94.09%. This upper bound uses the answers. We kept the 0.5 cutoff for every reported comparison.

The last three columns give the outside reader’s serious and playful counts, then the most playful remarks the first 9B reader could catch while matching or beating that serious count. [GPT-6 Luna and Claude Haiku 5.5](https://socialite.tsc.hk/?test=first-calls&sort=caught#results) each got 122 serious and 136 playful remarks right. With at least 122 serious remarks correct, the first 9B reader could catch at most 109 playful ones. A different cutoff cannot fix the order in which the model scored those calls.

Repeat with `benchmarks/replication/calls.json` to check the new classifier on the new calls. At 0.5 it scored 82.33%. With hindsight it could reach 85.10% (117 playful, 116 serious). Claude Haiku 5.5, the lowest-scoring outside reader on this set, recognized 123 serious remarks and caught 133 playful ones. Holding at least 123 serious answers correct, Socialite could catch at most 98 playful remarks.

The [new results](../benchmarks/replication/calls.json) also let you check what the two prompts changed. Compare `socialite/full` and `first-9b/full` by `cases[i].intent`. “Corrected” and “introduced” count errors, not score points.

| Writer’s label | Both right | Corrected | Introduced | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| Serious | 112 | 7 | 7 | 7 |
| Joke | 49 | 9 | 7 | 6 |
| Sarcasm | 41 | 7 | 8 | 14 |

The first and second 9B classifiers got 119 serious remarks right each, but they disagreed on 14 of them. The change caught two more jokes and one fewer sarcastic remark. Across all calls the paired gain was 0.35 percentage points (95% interval: −4.38 to +5.21). Removing one writing session at a time gave differences from −0.83 to +2.15 points. Neither comparison shows a consistent lead.

### Measure the gap by type of remark

On the [274 new calls](../benchmarks/replication/calls.json), Socialite got 119 serious remarks, 58 jokes and 48 sarcastic remarks right. The next table shows how many **more** each outside model got right in each category. These are net differences. For example, Claude Haiku 5.5 got 41 answers right that Socialite missed, but missed ten that Socialite got right.

| Reader | Serious | Jokes | Sarcasm | Lead in points after omitting one writer |
| --- | ---: | ---: | ---: | ---: |
| GPT-6.2 Astra | 14 | 12 | 22 | 15.10 to 19.48 |
| Kimi K3.1 Pro | 14 | 11 | 22 | 15.10 to 19.06 |
| GLM 5.3 | 13 | 12 | 21 | 14.22 to 19.06 |
| Claude Opus 5.5 | 14 | 9 | 22 | 14.25 to 18.20 |
| MiMo V2.6 Pro | 13 | 6 | 21 | 12.10 to 16.92 |
| GPT-6 Luna | 4 | 13 | 22 | 11.92 to 16.31 |
| Claude Haiku 5.5 | 4 | 9 | 18 | 9.40 to 13.32 |

No one writing session explains the gap. Remove each of the six sessions in turn, then recalculate both class rates on the remaining calls. The last column gives the smallest and largest differences in balanced accuracy. These ranges are not confidence intervals. All six writers used the same model family.

```python
import json
from pathlib import Path
from statistics import mean

data = json.loads(Path("benchmarks/replication/calls.json").read_text())
writers = [r["group"].split("-")[0] for r in data["cases"]]
labels = [r["intent"] for r in data["cases"]]
gold = ["S" if label == "literal" else "J" for label in labels]
ours = data["models"]["socialite/full"]["decisions"]
for name, model in data["models"].items():
    if "/" in name:
        continue
    delta = [(a == g) - (b == g) for a, b, g in zip(model["decisions"], ours, gold, strict=True)]
    net = [sum(d for d, label in zip(delta, labels) if label == kind)
           for kind in ("literal", "joke", "sarcasm")]
    gaps = []
    for writer in set(writers):
        kept = [(d, g) for d, g, w in zip(delta, gold, writers) if w != writer]
        gaps.append(50 * sum(mean(d for d, g in kept if g == k) for k in "SJ"))
    print(name, net, f"{min(gaps):.2f} to {max(gaps):.2f}")
```

Fixing only the 22 missed sarcastic remarks would give 128/141 playful and 119/133 serious, or 90.13%. Each serious correction is worth slightly more because there are fewer serious calls. Even the best 30 corrections, all 14 serious and 16 playful, would score 93.26%. Matching Haiku’s 93.40% takes at least 31 corrections. Four serious and 27 playful corrections would match its counts exactly. These are calculations with the answers in hand, not model runs.

### Could picking a different classifier for each call close the gap?

The default, first 9B, note-only and combined classifiers all missed the same **19 calls in round two**: six serious remarks, five jokes and eight sarcastic lines. All seven outside models got 14 of those 19 right. Even if we knew which classifier to trust on every disagreement, we could recover only 30 of the default’s 49 misses. That would give 128/141 playful and 127/133 serious, or **93.13%**, below Claude Haiku 5.5 at 93.40%.

In round one, the four classifiers shared 14 misses. The same calculation gives 94.95% (131/141 playful and 129/133 serious). In neither round did the combined classifier get a call right that all three others missed. These limits apply only to choosing among those four saved answers at seed 42. A new classifier can disagree with all four.

```python
import json
from collections import Counter
from pathlib import Path

for label, folder in [("contrast", "replication/regression"), ("replication", "replication")]:
    original = json.loads(Path(f"benchmarks/{folder}/calls.json").read_text())
    combined = json.loads(Path(f"benchmarks/fusion/regression/{label}.json").read_text())
    assert original["cases"] == combined["cases"]
    models = original["models"]
    choices = [models[k]["decisions"] for k in ("socialite/full", "first-9b/full", "grounded/full")]
    choices.append(combined["models"]["combined/full"]["decisions"])
    outside = [run["decisions"] for name, run in models.items() if "/" not in name]
    misses = Counter()
    unanimous = 0
    for i, (row, *answers) in enumerate(zip(original["cases"], *choices, strict=True)):
        expected = "S" if row["intent"] == "literal" else "J"
        if expected not in answers[:3]:
            assert answers[3] != expected
            misses[row["intent"]] += 1
            unanimous += all(run[i] == expected for run in outside)
    limit = 1 - (misses["literal"] / 133 + (misses["joke"] + misses["sarcasm"]) / 141) / 2
    print(label, misses, unanimous, f"{limit:.2%}")
```

### Check whether the probability moved in the right direction

In the [first 80 pairs](../benchmarks/contrast/history.json), the first 9B reader always assigned a higher probability of play to the playful version. It still gave the same answer to both versions 18 times. Comparing the two probabilities after the fact gives the reader information it never has in a single conversation.

```python
from collections import defaultdict
import json
from pathlib import Path

for folder in ("contrast", "replication"):
    history = json.loads(Path(f"benchmarks/{folder}/history.json").read_text())
    for name, run in history["models"].items():
        if name not in {"socialite/full", "first-9b/full", "grounded/full"}:
            continue
        pairs = defaultdict(dict)
        for row, p in zip(history["cases"], run["playful_probability"], strict=True):
            pairs[row["group"]][row["intent"] != "literal"] = p
        intervals = [(pair[False], pair[True]) for pair in pairs.values()]
        higher = sum(s < j for s, j in intervals)
        solved = sum(s <= 0.5 < j for s, j in intervals)
        best = max(sum(s <= t < j for s, j in intervals) for t in run["playful_probability"])
        print(folder, name, higher, solved, best)
```

The three counts are correct order, both answers right, and the most pairs any one cutoff could solve with hindsight. For the first 9B reader on the original pairs, they are 80, 62 and 64. A joke about [binoculars](https://socialite.tsc.hk/?test=first-history&call=93&against=first-9b%2Ffull#call-controls) scored 12.3% playful. A sincere comment about a [fragile package](https://socialite.tsc.hk/?test=first-history&call=132&against=first-9b%2Ffull#call-controls) scored 93.0% playful. No shared cutoff can classify both correctly. Neither the ordering nor the hindsight cutoff determines the published ranking.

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
"$M" -m training.replay --replication
```

The first run downloads the pinned model files and research materials. The replay checks the data, weights, and recorded answers before inference. It scores each distinct input alone and reuses its decoder state across the five fits. The repeat fits measure sensitivity to training noise. The reader never averages their predictions.

Compare `.cache/replay` with [the first results](../benchmarks/contrast) and `.cache/replication` with [the follow-up](../benchmarks/replication). The `regression` subdirectory holds the new classifier's answers to the old scripts. Those calls were no longer blind. To replay only the new calls, pairs and reply swaps, run:

```sh
"$M" -m training.replay --replication --only replication/calls replication/history replication/crossed
```

Each letter in `models.<name>.decisions` corresponds to one entry in `cases`. `J` means playful. `S` means serious. The second replay compares `socialite/full`, the earlier `first-9b/full` and the experimental `grounded/full` on the same inputs. Only the local models took the second history test and the reply swaps. Replay scores the saved external responses locally without contacting a provider.

For each competitor, `reader_minus_model` gives the primary reader’s advantage in percentage points. `grounded_minus_model` gives the same comparison for the experiment with a note. Positive numbers favor the local reader. `gained` counts calls only that reader got right. `lost` counts calls only the competitor got right. These counts do not weight the two classes equally, so their difference alone does not reproduce the score.

In `crossed.json` each scenario has four calls. `both_correct` counts replies the model read correctly in both conversations. `crossed_all_four` counts scenarios where it succeeded on both replies. `constant_grids` counts scenarios where it gave the same answer four times. The paired intervals resample whole scenarios.

Socialite answered 132 of 192 [reply swaps](../benchmarks/replication/crossed.json) correctly. It solved all four calls in 10 scenarios and three in 16. In 17 scenarios it gave the same answer four times. In the other five it changed its answer with the reply but never with the situation. The first 9B reader solved seven whole scenarios. The version with a note solved 14.

To check the effect of the cutoff, group the probabilities by `cases[i].group`. Compare the lowest playful probability on the two playful lines with the highest on the two serious lines. Socialite put both playful lines above both serious ones in 29 scenarios, as did the version with a note. That comparison needs all four calls and the writer’s labels. The reader sees one call and uses the same cutoff every time.

The dedicated binary classifier also reports `playful_probability` in case order. `brier` is the mean squared difference from the answer, with playful coded as 1 and serious as 0. Lower is better. Always giving a 50% probability scores 0.25. `correct_at_least_90` counts correct choices among the `at_least_90` calls where either answer had probability 0.90 or higher. The other systems supplied choices, not comparable probabilities.

`judge/native` and `judge/fitted` isolate the decision rule. They use a single forward pass with the same [J/S prompt](../socialite/context.py) and final block. The first takes Qwen’s next-token logit for `J` minus its logit for `S` before any feature normalization. A positive difference means playful. The second normalizes that same state and applies a classifier trained on all 1,425 calls. Both choose serious on ties. The report includes every difference (`j_minus_s`) and the paired score comparison (`fitted_minus_native`). This tests immediate, constrained next-letter prediction, not other prompting or reasoning strategies.

On the new calls the trained classifier scored 77.69%, compared with 55.96% for the next letter. It corrected 76 answers and introduced 14 errors. The paired difference was 21.73 points (95% interval: 16.62 to 26.72). Neither reader in this control uses the two prompts that produced the primary score of 82.33%.

`panel.json` reports the eleven-way test. `comparison` measures the difference against the simpler reader. `vs_original` measures it against Socialite v1. `context_effect` removes the previous line from Socialite itself. Each interval resamples complete scenarios. `readings.json` contains the individual choices. The [call protocol](contrast.md) explains why forcing the same classifier to choose between two alternatives is a different test.

`head_ece_10` groups the highest probability into ten equal-width bins. It averages the absolute difference between accuracy and confidence in each bin, weighted by the number of examples. It includes the choices the reader withheld. `confirmation_dev.json` repeats this check on examples from three other writers who did not supply the calibration data.

### Check the model size

After `socialite.context prepare`, count only the four files that the [loader](../socialite/context.py) downloads. Read each weight file’s header without loading the tensors. The 4-bit conversion packs eight weights into each unsigned 32-bit word. Its scales and offsets describe those weights, so we exclude them from the parameter count and include them in the byte count.

```sh
"$M" - <<'PY'
import json, math
import numpy as np
from socialite import affect
from socialite.context import CACHE, FILES, WEIGHTS

with np.load(WEIGHTS) as head:
    files = [CACHE / 'context' / name for name in FILES[str(head['size'])]]
    fitted = sum(head[k].size for k in head.files if k.endswith(('_weight', '_bias')))
print('Download bytes:', sum(p.stat().st_size for p in files))
print('Intent and playfulness bytes:', WEIGHTS.stat().st_size, 'parameters:', fitted)
with np.load(affect.WEIGHTS) as head:
    fitted = sum(head[k].size for k in ('weight', 'bias', 'hidden', 'offset') if k in head)
    print('Emotion bytes:', affect.WEIGHTS.stat().st_size, 'parameters:', fitted, 'cutoffs:', head['thresholds'].size)
bits = json.loads((CACHE / 'context' / 'config.json').read_text())['quantization']['bits']
text = vision = 0
for path in files:
    if path.suffix != '.safetensors':
        continue
    with path.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    for name, tensor in header.items():
        if name == '__metadata__' or name.endswith(('.scales', '.biases')):
            continue
        count = math.prod(tensor['shape']) * (32 // bits if tensor['dtype'] == 'U32' else 1)
        if name.startswith('language_model.'):
            text += count
        else:
            assert name.startswith('vision_tower.')
            vision += count
print('Bits:', bits, 'text parameters:', text, 'vision parameters:', vision)
PY
```

The download totals 5,970,213,746 bytes. Qwen’s text model has 8,953,803,264 parameters including the output projection. The same files contain 456,010,480 vision parameters that Socialite never uses. Counting the text model once describes the shared checkpoint, not the work or peak memory of one inference.

The default call classifier stops at text block 27 and the intent classifier at block 30. Together they have 106,509 coefficients and biases in a 428,458-byte file. The emotion classifier stops at block 31. Its 344,092 coefficients and biases, 28 cutoffs and metadata occupy 1,379,950 bytes. None of these classifiers uses the output projection. The reader that quotes the speaker generates text and does use that projection.

### How often did a confident reading go wrong?

These are the eleven-way classifier’s results, before any abstention. A confident reading means the model gave one intent at least 90% probability. The last column counts mistakes within that group where it chose `literal`.

| Examples | Calibration gap | Confident | Confident and right | Confident false literals |
| --- | ---: | ---: | ---: | ---: |
| [New replies and notes](../benchmarks/contrast/panel.json) | 4.0 points | 661/992 | 635/661 | 5 |
| [Three other writers](../benchmarks/contrast/confirmation_dev.json) | 3.4 points | 169/240 | 163/169 | 1 |
| [Casual exchanges](../benchmarks/contrast/casual.json) | 10.5 points | 157/238 | 141/157 | 12 |
| [Earlier stress test](../benchmarks/contrast/stress.json) | 12.1 points | 222/384 | 194/222 | 9 |

The confidence threshold stayed the same. In the casual exchanges, 12 of 16 confident mistakes were literal readings. In the new replies and notes, 5 of 26 were. Neither share estimates the risk on someone’s own conversations.

## What helped on development examples?

In the [initial screen](../benchmarks/contrast/screen.json), the best 4B fit got 117 of 128 calls right, one more than the best 9B fit. The difference went the other way when an earlier detail changed the meaning of an identical reply. The 9B fit solved 29 of 40 pairs, versus 21 for 4B. The [selection rule](contrast.md) weighs both tasks and their context checks. It gave 9B a score of 0.6942 and 4B a score of 0.6332. These scores are not accuracy percentages. We did not run 4B on the final tests.

We also [repeated the first 9B fits](../benchmarks/contrast/tune.json) with fewer training examples, keeping each classifier’s settings fixed. The table gives the range across the same three seeds on each side. Each row requires every reading in a pair or four-way scenario to be right, except the single calls.

| Development check | Fewer examples | Full training set |
| --- | ---: | ---: |
| Intent: same reply, different meaning (60 pairs) | 28–30 | 42–44 |
| Intent: two setups and two replies (40 scenarios) | 14 | 10–12 |
| Call: single remark (128 calls) | 115–116 | 120–122 |
| Call: identical ending (40 pairs) | 31–33 | 29–32 |
| Call: two situations and two replies (40 scenarios) | 9–10 | 8–10 |

The extra intent examples (13,938 instead of 8,225) helped on simple switches but hurt on the four-way test. Adding 358 calls to the original 1,067 helped on single remarks without improving complete pairs. These examples helped us choose the model. Only a separate test can tell us whether the gains carried over.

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

To **refit only the first 9B recipe**, use the two prepared environments and install `training/requirements.txt` in the CPU environment. Run this block instead of the two loops, screening and tuning. It uses the decoder from `socialite.context prepare`.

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

Compare `.cache/fitted/fit.json` with [the first selection record](../benchmarks/contrast/selection.json). Check the decoder revision, input digests, feature digests, development counts and weight digests, in that order. `context-42.npz` is the primary fit. Changing hardware, kernels, precision or batch shape can change floating-point results. `training.replay` uses the frozen weights in the checkout, never a newer fit from `.cache`.

## Refit the call classifier

Start with the two environments above, `training/requirements.txt` in the CPU environment and the prepared 9B decoder. This step reads the five [original intent fits](../benchmarks/contrast/seeds) from the checkout. You can skip the original training run.

```sh
for form in match judge literal listener examples evidence caption; do
  "$M" -m training.represent --size 9B --form "$form" --layers 16 20 24 27 30 32
done
for stage in screen tune fit; do
  "$P" -m training.refine "$stage"
done
```

The first loop reuses matching states in `.cache/states`. The `caption` experiment generates up to 48 tokens locally for each training and development input. It keeps the decoder states and discards the text. For each candidate, the second loop trains on all 1,425 calls and repeats the fit without the 358 calls from six writers. See the [selection rules](replication.md) for how the omitted calls and the three development sets affect the choice.

Compare `.cache/refined/screen.json` and `tune.json` with [the screening and tuning records](../benchmarks/replication). Compare `.cache/refined/fit.json` with the [second selection](../benchmarks/replication/selection.json). The five intent weights must match the corresponding first-round weights exactly. The primary fit is `socialite/context.npz`. The other four fits are in [the second seed directory](../benchmarks/replication/seeds).

The fit also repeats one fixed screening condition: `judge`, block 32, seed 42, with the first 9B classifier’s loss. Check that `judge.development` matches that screen entry and `judge.sha256` matches `judge-42.npz`. We fixed this diagnostic before scoring the new calls. Neither its predictions nor Qwen’s next letters influence the model choice.

### Can the reader tell which reply fits?

The [matched-call experiments](matched.md) change either the history or the final remark while holding the other fixed. They include 575 pairs from Tone, 1,103 short exchanges, 192 conversations with two endings and 198 new settings for existing replies. We compare each change with the same two-view classifier on development data. These scores do not enter either call leaderboard.

### Does it help to ask about each reading separately?

We [changed one word](readings.md) in the proposed interpretation of each call: “A is being serious” or “A is being playful.” All 1,953 exchanges produced different states for the two words. Subtracting those states gave the lowest selection score. The best alternative, asking only about the serious reading, solved ten fewer pairs and two fewer swaps than the default.

| [Input to the classifier](../benchmarks/matched/readings.json) | Selection score | Complete pairs / 120 | Complete swaps / 120 | Separate calls / 480 | Sarcasm / 120 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original examples and fact check | 0.86338 | 91 | 30 | 446 | 114 |
| Serious | 0.84238 | 81 | 28 | 437 | 106 |
| Playful | 0.83305 | 82 | 22 | 438 | 109 |
| Average | 0.83161 | 85 | 22 | 430 | 107 |
| Playful minus serious | 0.81565 | 81 | 28 | 428 | 113 |
| Both, side by side | 0.82730 | 83 | 27 | 430 | 107 |

The scores average three seeds. Counts add the three predictions on each development example. The last column counts the sarcastic subset of the separate calls. Each seed also has a second fit that omits six writing sessions, for 36 fits in total. The original six fits reproduced the [published control](../benchmarks/matched/fusion.json) exactly. No alternative qualified for an independent test.

### Did the writer shift the decision?

All three [writing-session classifiers](sessions.md) gave the playful version a higher probability in the same 384 pairs. The original still called both versions serious or both playful in 147 of those pairs. Penalizing features that differed between writing sessions left **149** such errors. The shuffled control left 147. The penalty did not solve this problem. These results cannot rule out other effects of writing style.

| [Training penalty](../benchmarks/matched/sessions.json) | Singles / 453 | Complete pairs / 412 | Complete swaps / 95 | Matched score |
| --- | ---: | ---: | ---: | ---: |
| Original | 426 | 237 | 23 | 0.86338 |
| Shuffled sessions | 429 | 237 | 26 | 0.86157 |
| Actual sessions | 424 | 235 | 23 | 0.85835 |

Counts come from nine fits, each of which omitted five writing sessions. A swap contributes two pairs. The last column comes from 18 separate fits on the [matched development screen](matched.md#score-each-change-against-the-same-control). We kept the original classifier. To repeat the comparison with the original states and the separate screen already extracted, run `"$P" -m training.matched compare sessions`.

### Did the reply point to the right earlier turn?

We [used attention at block 24](routing.md) to give more weight to earlier turns that the final remark picked out. The classifier did worse than the original. It also scored below a control that kept the transcript fixed but moved each turn’s values to a different turn by the same speaker, wherever possible.

| [Inputs](../benchmarks/matched/routing.json) | Selection score | Complete pairs / 120 | Complete swaps / 120 | Separate calls / 480 |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.86338 | 91 | 30 | 446 |
| Add rotated turn values | 0.86033 | 90 | 23 | 448 |
| Add matched turn values | 0.84939 | 89 | 27 | 437 |

Counts add three runs of the same development examples. In a separate check, disturbing turns where the histories differed hurt the classifier more than disturbing unchanged turns in only **19 of 40** scenarios. Only one of the three seeds showed the expected effect on average. This test measures the extra features, not everything the decoder knows about earlier turns.

To repeat all 18 fits, first extract the [original two prompt states](matched.md#repeat-the-experiments). Run `"$M" -m training.matched extract routing`, then `"$P" -m training.matched compare routing`. The extraction saves batches of 64 individual calls. It checks each saved batch against the prompt digest before reusing it.

### Did separating changes in the reply and the history help?

We used [95 training scenarios](axes.md) to measure how the decoder reacts to changing the final remark or changing the preceding conversation. We gave the classifier products of those two measurements. The classifier solved three more swaps across three runs, but a control that randomly exchanged the roles of the two measurements solved five more. The original reader got eight more serious calls right on the separate screen than the new classifier did.

| [Features](../benchmarks/matched/axes.json) | Selection score | Complete swaps / 120 | Swaps with six writers omitted / 120 | Serious calls / 240 |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.86338 | 30 | 27 | 219 |
| Products with shuffled roles | 0.85884 | 35 | 31 | 213 |
| Products with separate roles | 0.85694 | 33 | 33 | 211 |

Only the middle count column uses reduced training data. With fewer writers the separate roles helped on swaps, but log loss increased on both development sets at both training sizes. We kept the original classifier and left the new test calls unscored. To repeat all 18 fits with the [original states and separate screen](matched.md#repeat-the-experiments), run `"$P" -m training.matched compare axes`.

### Does the fact check help more when the other prompt disagrees?

We let [one prompt change how much the classifier trusts the other](interactions.md). We trained on ten writing sessions at a time and scored the other five. Each of the 1,425 training calls received one prediction per setting from a classifier that had never seen that writer. We disabled dropout for all 21 fits, including the linear control. These are development results, not scores on the 274-call tests.

| [Best setting per family](../benchmarks/matched/interactions.json) | Calls right / 1,425 | Complete pairs / 412 | Complete swaps / 95 | Selection score |
| --- | ---: | ---: | ---: | ---: |
| Add the two readings | 1,207 | 238 | 25 | 1.03537 |
| Mix the readings, 1/8 | 1,202 | 231 | 22 | 1.02447 |
| Allow interactions only within each reading, 1/8 | 1,213 | 241 | 26 | 1.04338 |

Mixing the readings lost to the linear control on all three groups of writers. The last row did best, recognizing nine more serious remarks but four fewer sarcastic ones than the linear control. We specified that mixing had to beat both controls. It failed, so we skipped compression and testing on new calls.

### Did separate labels help with sarcasm?

After scoring round two, we tried training the call classifier to distinguish serious remarks, jokes and sarcasm. We rejected the change. It raised the development score, but **every three-label fit at the winning setting caught fewer sarcastic lines** than the corresponding binary fit. We did not run it on either test set.

To repeat this development check, keep the two selected prompts, block 27 and the training procedure in [fit](readout.py). Compare the binary target with three logits in the order `literal`, `sarcasm`, `joke`. Keep the example weights based on the two original classes. Use the three labels for both cross-entropy terms. For each calibration temperature, divide the logits by that temperature before combining the two playful logits with `logsumexp`. Choose the temperature with the lowest binary log loss on the same 368 development calls.

Repeat the [full fit and omitted-writer check](refine.py) on seeds 42, 43 and 44. The scores below are means over the seeds. Counts add the three predictions per omitted call, so the denominators are three times 82 sarcastic lines, 96 jokes and 180 serious lines. Each cell lists the binary fit first, then the three-label fit.

| Regularization | Development score | Sarcasm caught, of 246 | Jokes caught, of 288 | Serious correct, of 540 |
| ---: | ---: | ---: | ---: | ---: |
| 0.02 | 0.81370 / 0.82929 | 234 / 235 | 268 / 273 | 452 / 454 |
| 0.06 | 0.82181 / 0.82897 | 235 / 231 | 270 / 271 | 450 / 463 |
| 0.20 | 0.82582 / 0.83758 | 237 / 231 | 267 / 267 | 452 / 466 |
| 0.60 | 0.83313 / 0.84262 | 238 / 234 | 267 / 267 | 457 / 472 |
| 1.80 | 0.82860 / 0.83975 | 233 / 234 | 264 / 264 | 465 / 473 |

Both fits ranked highest at 0.60. We required a gain of at least 0.005 in the development score, higher sarcasm recall and at most a one-point drop in serious recall. The three-label fit caught 78 of 82 sarcastic lines on each seed, compared with 80, 79 and 79. The six writers supplied training data for the full fit. These counts come from the separate fits that left those writers out.

### Did extra time before the answer help?

We gave the same 9B decoder up to 256 tokens before it had to choose J or S. All 108 calls reached the cap. It got four more single calls right but still solved none of the ten reply swaps.

| Pilot, separate from both test rounds | Immediate choice | After 256 tokens |
| --- | ---: | ---: |
| Training calls, correct out of 48 | 32 | 36 |
| Development pairs, both right out of 10 | 3 | 4 |
| Development swaps, all four right out of 10 | 0 | 0 |

To repeat the pilot, sort groups in each split by the SHA-256 digest of `budget:` followed by the group ID, encoded as UTF-8. Take the first 48 groups in `contrast/conversations` and the first ten each in `contrast/history_dev` and `contrast/call_grid_dev`. Keep each group intact.

For each call, compare the [immediate J/S choice](replay.py) with the same `judge` prompt ending just after the opening `<think>` and one newline. Start with an empty cache. Choose the highest-scoring token at each step. Stop at a chat boundary, the closing tag or 256 tokens. At the cap, append one newline. Finish with `</think>` and two newlines. Choose J only if its next-token score exceeds S's. Keep the difference and token count, and discard the generated text.

We required the two playful replies to outrank both serious ones in at least three swaps. The immediate choice did that twice. The longer run never did, so we stopped before calibration or test scoring. This rules out this particular cap and prompt, not longer inference in general.

## Reproduce the separate experiment with a note

Keep the `caption`, `examples` and `evidence` states from the preceding loop. The [second selection rule](grounding.md) compares the strongest caption with nine other recipes. The longer `consequence` input generates up to 96 tokens before the classifier reads the result. It runs one conversation at a time because a batch can break a tie between next tokens differently.

```sh
"$M" -m training.represent --size 9B --form consequence --layers 16 20 24 27 30 32
"$P" -m training.refine ground
```

Compare `.cache/grounded/ground.json` with [the full selection record](../benchmarks/replication/grounded/selection.json). Check each `context-<seed>.npz` file against the corresponding [frozen weights](../benchmarks/replication/grounded/seeds). The primary reader stays the same regardless of the result.

The shorter caption won this separate comparison. Its development score was 0.85144. The best alternative combined the longer note with a factual check and scored 0.83577. That alternative got 124 of 128 single calls right on seed 42, two more than the caption. It solved only 10 of 40 four-way scenarios, versus 15 for the caption. We kept the full selection rule and used blocks 20 and 24 of the caption for all five fits. These are development results.

To time both versions on your machine, run `"$M" -m training.timing`. It loads the decoder once, warms up both classifiers and alternates which reader goes first. Each of five timed passes runs `ContextReader.call` on the same twelve calls in file order, starting at number 1 and taking every 23rd call. The timer includes prompt construction, tokenization, local generation when needed, and scoring. The script checks every decision and probability against the replay outside the timed section. Compare `.cache/replication/timing.json` with the [published timings](../benchmarks/replication/timing.json). Times vary with the machine and other work running on it.

On one Apple M5 Pro, the median of the five per-call averages was 727 ms for Socialite (range 695–810 ms) and 1,524 ms with a note (1,485–1,546 ms). Every answer and probability matched the replay within the script’s tolerance. In a separate profile on the same twelve calls, the primary reader made 24 forward passes. The other reader wrote 306 tokens across twelve notes. Generating those notes took 14.3 of 18.6 seconds, including the initial prompt. We excluded that profiling run from the timings.

## Combine the conversation and the note

The [combined reader](fusion.md) gives one classifier both direct readings and two blocks from the same generated note. It uses the same 4-bit 9B model and 1,425 training calls. It does extra work on every call, including up to 48 generated tokens. The timings above do not cover this version. Its 494,074-byte file contains 122,893 fitted parameters, including the unchanged eleven-way classifier.

After [setting up both environments](#replay-the-call-and-intent-comparisons), install `training/requirements.txt` in the CPU environment. If you already ran the [second selection](#refit-the-call-classifier), its three sets of states are reusable. Otherwise, extract them as follows:

```sh
for form in examples evidence; do
  "$M" -m training.represent --size 9B --form "$form" --layers 27
done
"$M" -m training.represent --size 9B --form caption --layers 20 24
"$M" -m training.matched extract fusion
"$P" -m training.matched compare fusion
"$P" -m training.fusion fit
cmp .cache/matched/fusion.json benchmarks/matched/fusion.json
cmp .cache/fusion/selection.json benchmarks/fusion/selection.json
for seed in 42 43 44 45 46; do
  cmp ".cache/fusion/context-$seed.npz" "benchmarks/fusion/seeds/$seed.npz"
done
```

We repeated all [eight settings](../benchmarks/matched/fusion.json) with three seeds, each with and without six writers. The combined reader with a 7/8 caption share had the highest mean selection score, 0.89653 against 0.86338 for direct readings. The share sets a training penalty, not a voting weight. The five packaged fits reproduced byte for byte on the same machine. Other hardware or batch shapes can change the generated tokens. Compare the training and development state hashes before interpreting a difference.

| Development counts across three fits | Individual calls, of 384 | Pairs, of 120 | Swaps, of 120 | Separate calls, of 480 |
| --- | ---: | ---: | ---: | ---: |
| Direct readings | 371 | 91 | 30 | 446 |
| Note alone | 368 | 99 | 44 | 441 |
| Combined | 376 | 101 | 50 | 453 |

These counts repeat the same scripts three times. We [froze the procedure, data and five fits](https://github.com/softwarecorporation/socialite/commit/206e362ad835d3e7399e408608f3b6c86f5ab043) before scoring the ten new writing sessions. To skip training and run just the tests, use the packaged weights after setup. Each example runs alone. Both controls reuse their exact slices of the decoder output, never the combined prediction.

```sh
for test in fusion/calls fusion/history fusion/crossed; do
  "$M" -m training.fusion "$test"
done
```

Compare the three files in `.cache/fusion` with [the test reports](../benchmarks/fusion). `combined/full` is seed 42. `reader_minus_model` compares that reader with each alternative on individual calls. `complete_reader_minus_model` compares complete pairs or swaps. `writers` lists each session’s successes, the number of independent items and the success fraction without that session. The paired intervals describe these examples. They do not account for shared authorship or for trying several development approaches.

### What changed on the 528 reserved calls?

On [single calls](../benchmarks/fusion/calls.json), the combined reader caught 60 of 60 jokes and 58 of 60 sarcastic lines. Socialite caught 59 and 57. Each correctly recognized 115 of 120 serious remarks. The combined reader did not meet the [replacement rule](fusion.md): all three intervals include zero. The second and third rows count whole scenarios, even when just one answer differs.

| Combined vs. Socialite | Corrected | Spoiled | Change in points | Paired 95% interval | Combined across five fits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single calls | 4 | 2 | +0.83 | −1.25 to +2.92 | 233/240 every time |
| [Both readings](../benchmarks/fusion/history.json) | 4 | 4 | 0.00 | −9.38 to +7.81 | 42/64 every time |
| [All four readings](../benchmarks/fusion/crossed.json) | 5 | 4 | +2.50 | −12.50 to +17.50 | 13 to 14/40 |

Counting individual decisions, the combined reader got 106 of 128 calls right on changed histories and 127 of 160 on swaps. Socialite got 105 and 129. On swaps, the combined reader caught six more playful remarks but lost eight serious ones. The note alone got 103 and 123 individual calls right and tied the combined reader on complete swaps (13 each). On that measure, adding the two direct readings gained one scenario and lost one.

For single calls, the combined reader got 40, 39, 39, 40, 38 and 37 right out of 40 for `cedar`, `citrus`, `echo`, `gasket`, `quill` and `velvet` respectively. Leaving one writer out at a time gave 96.5% to 98.0%. It solved 22 of `clay`’s 32 pairs and 20 of `straw`’s 32. It solved five of `clasp`’s 20 swaps and eight of `sprig`’s 20. With two writers, omitting one leaves the other’s score.

### Replay the outside comparisons

The combined reader did worse than the default on both sets of 274 calls. On the [first scripts](../benchmarks/fusion/regression/contrast.json) it corrected 15 answers and spoiled 16, a change of −0.44 percentage points (paired 95% interval: −4.40 to +3.50). On the [second scripts](../benchmarks/fusion/regression/replication.json) it corrected 15 and spoiled 19, a change of −1.46 points (−5.74 to +2.59). Neither interval rules out a gain. Across five fits, balanced accuracy ranged from 86.62% to 87.00% and from 80.16% to 80.89%, respectively.

The table shows how many percentage points each outside model led the combined reader by. We subtract the seed 42 score before rounding. The first column compares with 86.62% and the second with 80.86%. Neither uses the 528 new calls.

| Outside model | First round lead | Second round lead |
| --- | ---: | ---: |
| GPT-6.2 Astra | 13.38 | 18.78 |
| Kimi K3.1 Pro | 12.65 | 18.43 |
| GLM 5.3 | 12.27 | 18.05 |
| Claude Opus 5.5 | 12.62 | 17.72 |
| MiMo V2.6 Pro | 12.29 | 15.92 |
| GPT-6 Luna | 7.47 | 15.38 |
| Claude Haiku 5.5 | 7.47 | 12.54 |
| Gemini 4 Hydrogen | 13.38 | Not run |
| Gemini 4 Neon | 13.38 | Not run |

```sh
for test in replication/calls contrast/calls; do
  "$M" -m training.fusion "$test"
done
```

Compare `.cache/fusion/regression` with the [saved replays](../benchmarks/fusion/regression). These rerun only the local reader, reuse the original anonymous answers and require the default and note-only probabilities to match the earlier reports exactly. Neither round tests a new hypothesis on unseen examples. The [CPU check](#check-the-external-comparisons-on-a-cpu) reconstructs all five reports from the frozen answers and probabilities.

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

Each row compares two ONNX fits with the same seed on the same 1,104 examples. The last column counts pairs where the model got both meanings of an identical reply right, out of 192. Seed 42 supplies the published models. The other runs check how much the results vary.

| Seed | Socialite v1 | Reply alone | Simpler model | Pairs right, v1 vs. simpler |
| --- | ---: | ---: | ---: | ---: |
| [42](../benchmarks/test.json) | 733 | 541 | 763 | 65 vs. 80 |
| [43](../benchmarks/seeds/43.json) | 753 | 539 | 758 | 78 vs. 82 |
| [44](../benchmarks/seeds/44.json) | 767 | 540 | 748 | 87 vs. 77 |
| [45](../benchmarks/seeds/45.json) | 754 | 517 | 767 | 80 vs. 84 |
| [46](../benchmarks/seeds/46.json) | 773 | 526 | 762 | 87 vs. 79 |

Context helped on every run. Socialite v1 beat the simpler model on two runs and trailed it on three. The median difference was five fewer correct answers, four fewer complete pairs and two more false literal readings. Repeating training does not give us five independent test sets.

## Check the external materials

Assemble the simpler reader as shown above. These commands download public research materials into `.cache`, verify their SHA-256 digests and use only the specified conditions. They do not send model inputs to a service.

```sh
python -m training.data --references
python -m training.transfer > .cache/transfer.json
python -m training.transfer --reader .cache/mean.onnx > .cache/transfer-mean.json
python -m training.source_checks > .cache/sources.json
cmp .cache/sources.json benchmarks/sources.json
```

Compare [Socialite v1](../benchmarks/transfer.json) and the [simpler reader](../benchmarks/transfer-mean.json) with [the 9B reader](../benchmarks/contrast/transfer.json) on the same pairs. The website adds the six irony conditions across four studies. It uses `caption_description` for jokes and picture descriptions. Don't pool the two caption comparisons or add any restricted subset back into its parent set.

For the two-way comparison, sum `jokes_caught`, `serious_correct` and `both_correct` across `turcan_A`, `turcan_E`, `ironic_criticism`, `ironic_praise`, `many` and `rated_irony`. Compare `forced_call` in the first 9B run with `forced_call` in the [second run](../benchmarks/replication/transfer.json). The first caught 61 ironic remarks, recognized 25 sincere ones and solved 23 pairs. The second counts were 60, 44 and 41. The `forced_intent` rule, which compares the sum of joke and sarcasm probabilities with the literal probability, got 61, 54 and 52 in both runs. These short study items are separate from the twelve-turn calls.

`ranked` counts pairs where the relevant intent score rose. `both` requires an exact label on each side under the actual decision rule. An increase from 0.01 to 0.02 can earn the first point without earning the second. For irony, `only_ironic_side_flagged` counts a positive sarcasm call and no such call on the control. The latter could still be an abstention.

The source checks compare the five original outputs with the unmodified encoder on the source test batches. The v1 check excludes setups and replies found in any of the original ONNX candidates’ training materials. This leaves 862 `flips` examples. The later 9B training files overlap 12 more examples, so comparisons that include the 9B reader must exclude those too. We cannot rule out overlap with upstream pretraining. The metaphor check uses the source development set because its test labels are hidden. It measures the figurative score, not multiple-choice accuracy.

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
