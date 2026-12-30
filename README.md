# Socialite

**“I have an early train.”** Is that travel information or a polite way to turn down another drink?

| What came before the reply | Socialite’s reading |
| --- | --- |
| What time are you travelling tomorrow? | `literal` |
| Are you staying for another round? | `indirect` |

Socialite reads English conversations and notes on your machine. It runs on one Qwen3.5 model with **9B parameters** and **4-bit weights**. After a **[5.97 GB download](#read-an-exchange-locally)**, all three tasks work offline. `read` picks one of eleven meanings or abstains. `call` chooses between playful and serious. `signals` finds several feelings, wants and needs in the same passage.

[Compare the models](https://socialite.tsc.hk/) · [Read the calls](https://socialite.tsc.hk/#calls) · [Reproduce the experiments](training/README.md) · [References and licenses](references.MD)

## What does the teacher want?

[![Socialite reads “An English teacher hates his job and wants to play the saxophone” as one emotion and one wish](benchmarks/signals/teacher.png)](https://socialite.tsc.hk/#signals)

The teacher can dislike his job and want to play music without needing to quit. `signals` returns separate readings for each person. A requirement needs evidence of its own, such as “I need a quiet place to practise.”

After [setup](#read-an-exchange-locally), try the example locally:

```sh
python -m socialite.context signals 'An English teacher hates his job and wants to play the saxophone.'
```

The reader quotes each signal in the original text. `stated` means the words express it directly. `implied` means Socialite inferred it from the situation. For example, it read “a knot in my stomach” before Monday’s class as anxiety and daydreaming about a sax solo as a wish to perform.

On [80 new fictional passages](data/signals/test.tsv), Socialite matched every label and cue on **49**, including **19 of 25** with several signals. It solved both versions of just **1 of 12** context pairs. It mistook all four acted lines for the speakers’ own feelings. Check the quotes before trusting an interpretation. [Browse the mistakes](https://socialite.tsc.hk/#signals) or [repeat the test](training/signals.md).

We kept the single reading. On 34 separate development passages, it got 27 right. [Requiring agreement](training/signal_followup.md) got at most 20. [Checking each quote again](training/quotes.md) got 18: it kept the teacher’s wish but dropped his feeling about work.

## Was the last remark playful or serious?

On [274 new calls](benchmarks/replication/calls.json), Socialite caught **106 of 141 playful remarks** and recognized **119 of 133 serious ones**. Its balanced accuracy was **82.33%**, above both older CPU readers. It trailed the seven outside models by **11.08 to 17.32 percentage points**, from Claude Haiku 5.5 to GPT-6.2 Astra. We calculate gaps before rounding the scores.

We gave each reader twelve lines of dialogue and one final remark. They saw no later reactions. The score averages the two success rates, giving them equal weight. A reader that always guesses “serious” scores 50%. We test indirect replies like the one about the train separately.

Rank the models by [playful remarks caught](https://socialite.tsc.hk/?test=calls&sort=caught#results) or [serious remarks recognized](https://socialite.tsc.hk/?test=calls&sort=direct#results). Select a model’s name to inspect every disagreement with Socialite.

The two rightmost columns count disagreements on the new calls. Select a score to read those disagreements. The two rounds use different scripts. Compare readers **down a column**, not across rounds. The [score download](https://socialite.tsc.hk/scores.csv) includes the counts and confidence intervals for each kind of remark.

| Reader | First calls, replay | New calls | Only Socialite right | Only other reader right |
| --- | ---: | ---: | ---: | ---: |
| GPT-6.2 Astra | [100.00%](https://socialite.tsc.hk/?test=first-calls&against=gpt-6.2-astra&show=different#call-controls) | [99.65%](https://socialite.tsc.hk/?test=calls&against=gpt-6.2-astra&show=different#call-controls) | 1 | 49 |
| Kimi K3.1 Pro | [99.27%](https://socialite.tsc.hk/?test=first-calls&against=kimi-k3.1-pro&show=different#call-controls) | [99.29%](https://socialite.tsc.hk/?test=calls&against=kimi-k3.1-pro&show=different#call-controls) | 2 | 49 |
| GLM 5.3 | [98.89%](https://socialite.tsc.hk/?test=first-calls&against=glm-5.3&show=different#call-controls) | [98.91%](https://socialite.tsc.hk/?test=calls&against=glm-5.3&show=different#call-controls) | 2 | 48 |
| Claude Opus 5.5 | [99.25%](https://socialite.tsc.hk/?test=first-calls&against=opus-5.5&show=different#call-controls) | [98.58%](https://socialite.tsc.hk/?test=calls&against=opus-5.5&show=different#call-controls) | 4 | 49 |
| MiMo V2.6 Pro | [98.91%](https://socialite.tsc.hk/?test=first-calls&against=mimo-v2.6-pro&show=different#call-controls) | [96.79%](https://socialite.tsc.hk/?test=calls&against=mimo-v2.6-pro&show=different#call-controls) | 8 | 48 |
| GPT-6 Luna | [94.09%](https://socialite.tsc.hk/?test=first-calls&against=gpt-6-luna&show=different#call-controls) | [96.24%](https://socialite.tsc.hk/?test=calls&against=gpt-6-luna&show=different#call-controls) | 6 | 45 |
| Claude Haiku 5.5 | [94.09%](https://socialite.tsc.hk/?test=first-calls&against=haiku-5.5&show=different#call-controls) | [93.40%](https://socialite.tsc.hk/?test=calls&against=haiku-5.5&show=different#call-controls) | 10 | 41 |
| Socialite | **87.06%** | **82.33%** | – | – |
| First 9B reader | [84.43%](https://socialite.tsc.hk/?test=first-calls&against=first-9b%2Ffull&show=different#call-controls) | [81.97%](https://socialite.tsc.hk/?test=calls&against=first-9b%2Ffull&show=different#call-controls) | 23 | 22 |
| Socialite + note | [80.45%](https://socialite.tsc.hk/?test=first-calls&against=grounded%2Ffull&show=different#call-controls) | [77.96%](https://socialite.tsc.hk/?test=calls&against=grounded%2Ffull&show=different#call-controls) | 32 | 20 |
| Socialite v1 | [63.24%](https://socialite.tsc.hk/?test=first-calls&against=reader%2Ffull&show=different#call-controls) | [65.75%](https://socialite.tsc.hk/?test=calls&against=reader%2Ffull&show=different#call-controls) | 75 | 30 |
| Simpler model | [64.47%](https://socialite.tsc.hk/?test=first-calls&against=mean%2Ffull&show=different#call-controls) | [63.27%](https://socialite.tsc.hk/?test=calls&against=mean%2Ffull&show=different#call-controls) | 78 | 26 |
| Gemini 4 Hydrogen | [100.00%](https://socialite.tsc.hk/?test=first-calls&against=gemini-4-hydrogen&show=different#call-controls) | Not run | – | – |
| Gemini 4 Neon | [100.00%](https://socialite.tsc.hk/?test=first-calls&against=gemini-4-neon&show=different#call-controls) | Not run | – | – |

We knew the [first 274 calls](benchmarks/contrast/answers) when we changed the classifier. We set aside [274 different calls](benchmarks/replication/answers) first, and kept the language model and eleven-way classifier fixed. The change corrected 23 answers and spoiled 22 on the new calls. Its advantage over the first 9B reader was 0.35 percentage points (paired 95% interval: −4.38 to +5.21). That’s inconclusive.

The biggest gap was sarcasm. Socialite took 22 of 70 sarcastic lines and 13 of 71 jokes seriously. It also mistook 14 serious remarks for play. All seven outside readers got 39 of these 49 calls right, including the [security light that noticed a branch but missed a person](https://socialite.tsc.hk/?test=calls&call=37&against=gpt-6.2-astra#call-controls). In the other direction, Socialite caught [a joke about good socks](https://socialite.tsc.hk/?test=calls&call=18&against=haiku-5.5#call-controls) that five outside readers missed.

Fixing [all 22 missed sarcastic remarks](training/README.md#measure-the-gap-by-type-of-remark) would bring Socialite to **90.13%**. Matching Claude Haiku 5.5 takes at least 31 corrections with no new mistakes. The [four 9B classifiers](training/README.md#could-picking-a-different-classifier-for-each-call-close-the-gap) missed 19 of the same calls. Even with the answer key, picking the right classifier on every disagreement could fix only 30 mistakes.

Writing a short note about the scene before deciding lowered the score to 77.96%. It also [took longer](benchmarks/replication/timing.json): 1,524 ms per call versus 727 ms on an Apple M5 Pro, comparing the median of five runs with the model loaded. But on a [separate test of 80 pairs](benchmarks/replication/history.json) with identical endings, the model with a note got both answers right in 54 pairs, compared with 44 for Socialite. A reader seeing just the ending can’t solve any pair.

<details>
<summary>See how all 14 readers answered “Pass me the binoculars.”</summary>

In the first round, every reader took the request seriously when the speaker wanted to spot an eagle across a lake. When the speaker wanted to see a moth on their own nose, 11 of 14 caught the joke. Socialite missed it.

[![Two calls with the same request, the turns that changed and each reader’s answer](benchmarks/pair.png)](https://socialite.tsc.hk/?test=first-history&call=93&against=first-9b%2Ffull#call-controls)

</details>

Separate [GPT-6.3 Astra sessions](data/README.md#a-second-set-of-calls-tests-changes-to-the-binary-reader) wrote and labeled the fictional calls. Other GPT models may recognize that writing style. The outside readers saw anonymous batches. Socialite processed one conversation at a time. The readers shared the same words and task, but their [instructions, file access and computing budgets differed](references.MD#which-models-read-the-same-calls). Nobody ran this comparison on private calls.

## Did combining the conversation and the note help?

We [froze one classifier](training/fusion.md) that uses both, then tested it on 528 different calls. **The gain was inconclusive.** No outside model took these tests, so the results below cannot measure the gap to those models. Each column uses different scripts. A pair requires both answers, and a swap requires all four.

| Local reader | [Single calls](benchmarks/fusion/calls.json) | [Same reply, different facts](benchmarks/fusion/history.json) | [Reply swaps](benchmarks/fusion/crossed.json) |
| --- | ---: | ---: | ---: |
| Socialite (default) | 231/240 | 42/64 | 12/40 |
| Note alone | 229/240 | 39/64 | 13/40 |
| Combined | 233/240 | 42/64 | 13/40 |
| First 9B reader | 231/240 | 38/64 | 9/40 |
| Socialite v1 | 158/240 | 17/64 | 0/40 |
| Simpler model | 167/240 | 13/64 | 0/40 |

Combining the readings corrected four single calls and spoiled two (change: +0.83 percentage points, paired 95% interval: −1.25 to +2.92). It solved one more complete swap but missed eight more serious remarks within the swaps. [Inspect the tradeoffs by writer and training run](training/README.md#combine-the-conversation-and-the-note).

When we [replayed both rankings](training/README.md#replay-the-outside-comparisons), the combined reader scored 86.62% and 80.86%, below the default’s 87.06% and 82.33%. We kept the default, which skips note generation.

## How much did context help?

On a separate test of 882 replies and 110 standalone notes, Socialite got **833 of 992** meanings right. Removing the preceding line cost it 267 correct answers. The notes had no previous line in either run.

[![Correct readings for each of eleven meanings, with and without context](benchmarks/benchmark.png)](https://socialite.tsc.hk/#intent)

| Reader | Correct | Both readings right | Undecided | Mistaken for literal |
| --- | ---: | ---: | ---: | ---: |
| Socialite | 833/992 | 153/256 | 46 | 35 |
| Socialite without context | 566/992 | 0/256 | 88 | 212 |
| Socialite v1 | 632/992 | 65/256 | 91 | 76 |
| Simpler model | 633/992 | 71/256 | 113 | 79 |

In 256 pairs the exact same reply meant two different things. A reader earns the pair only if it gets both meanings right. An undecided answer counts as a miss. [Inspect each prediction](benchmarks/contrast/readings.json) or [browse the pairs](https://socialite.tsc.hk/#examples).

The [paired comparison](benchmarks/contrast/panel.json) puts the gain over the simpler reader at 20.16 percentage points (95% interval: 16.83 to 23.49). Across [five fits](benchmarks/contrast/seeds) Socialite got 829 to 836 answers right. Each fit used the same test. We chose the published seed before scoring it.

The new reader is much larger and trained on more examples. This comparison measures the whole change. It cannot tell us which change caused the gain. On the [original test](benchmarks/contrast/test.json), Socialite got 974 of 1,104 right, the simpler reader 763 and v1 733. We knew the old scores before training, so this is a regression check.

## Where does it go wrong?

“The parcel is in the stockroom.” A worker who just put it there is stating a fact. Someone guessing where it is might use exactly the same words. Socialite got the first one right but read the guess as a hypothetical.

[![An identical reply in two situations, with the writer’s intent and all three readers’ predictions](benchmarks/examples.png)](https://socialite.tsc.hk/?pair=2#explorer)

The setup alone can give away the answer. With the reply hidden, Socialite still got both labels right in 53 pairs. When we crossed two replies with two situations, it got all four readings right in only 10 of 48 new scenarios.

On [human-written study materials](benchmarks/contrast/transfer.json), Socialite got both sides right in 44 of 63 irony pairs, 23 of 33 indirect-answer pairs and **only 1 of 20 idiom pairs**. These studies do not measure accuracy on spontaneous speech, audio or a particular speaker.

On those same 63 irony pairs, [asking only whether the remark was playful or serious](benchmarks/replication/transfer.json) gave a different result. The new call classifier solved 41 pairs, up from 23 for the first 9B classifier. It recognized 19 more sincere remarks and missed one more ironic remark. Combining the eleven intent scores for that two-way choice did better still, solving 52 pairs. The call classifier was trained on longer conversations.

## Read an exchange locally

On Apple silicon, run these commands from the repository root with Python 3.12. The first setup verifies **5,970,213,746 bytes** (5.97 GB or 5.56 GiB) across two weight files, the tokenizer and the configuration. The files include vision weights, although Socialite reads only text. The two classifiers share the same 8.95-billion-parameter text model. Their 428 KB of weights and settings come with this checkout. [Check the sizes yourself](training/README.md#check-the-model-size). Download size excludes Python dependencies and does not measure memory use.

```sh
python3.12 -m venv .cache/mlx
. .cache/mlx/bin/activate
python -m pip install -r requirements-mlx.txt
python -m socialite.context prepare
python -m socialite.context read 'I have an early train.' --previous 'Are you staying for another round?'
```

To read several exchanges, load the decoder once:

```python
from socialite.context import ContextReader

reader = ContextReader()
reply = "I have an early train."
print(reader.read(reply, "What time are you travelling tomorrow?")["intent"])  # literal
print(reader.read(reply, "Are you staying for another round?")["intent"])  # indirect
print(reader.call("Perfect timing.", "The bus left just as we ran up to the stop."))

text = "I teach English. I hate my job, I want to play the saxophone, and I need a quiet place to practise."
result = reader.signals(text)
for item in result["signals"]:
    print(item["person"], item["kind"], item["basis"], item["reading"])
    assert text[item["start"]:item["end"]] == item["evidence"]
```

`signals(text, previous="")` uses the previous turn only to interpret the current text. It calls the writer `speaker` and quotes other people’s names or descriptions. A valid empty result has `status: ok`. If the model stops mid-answer or a quote is missing or ambiguous, the reader returns `status: abstained` and no partial claims. A quote proves the words appeared, not that the interpretation is true. The reader saves nothing.

`call` returns `choice` and `playful_probability`. Use it only when those two alternatives fit. For a longer conversation, separate turns with ` | ` and label the speakers `A: ` and `B: `. The target belongs to A. The reader keeps no conversation history and rejects prompts longer than 512 tokens, including the instructions.

<details>
<summary>Try the note alone or combined with the conversation</summary>

This experiment uses the same decoder and a different call classifier. The decoder writes a short description of the situation before answering. The reader discards the description and returns the same two fields. Run this in a fresh Python process after setup:

```python
from pathlib import Path
from socialite.context import ContextReader

reader = ContextReader(weights=Path("benchmarks/replication/grounded/seeds/42.npz"))
print(reader.call("Perfect timing.", "The bus left just as we ran up to the stop."))
```

To try the [combined classifier](training/fusion.md) instead, change the path to `benchmarks/fusion/seeds/42.npz`. The eleven-way `read` classifier is identical in all three versions. The [timing comparison](training/README.md#reproduce-the-separate-experiment-with-a-note) covers only the default and the note alone.

</details>

<details>
<summary>Use the smaller CPU reader instead</summary>

Socialite v1 runs on the CPU. It also estimates emotion, intensity, conversational move and whether the speaker is signaling that they’re listening. Use a separate environment because the two runtimes need different tokenizer versions.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m socialite prepare
```

`prepare` downloads and verifies the tokenizer and base weights. It combines the base with this repository’s intent branch to build one 120.5 MiB model in `.cache/reader.onnx`. Compare the SHA-256 digest it prints with `reader_sha256` for seed 42 in the [selection record](benchmarks/selection.json).

```python
from socialite import Reader

reader = Reader()
reply = "The spare key is under the blue pot."
print(reader.read(reply, "Where did you put the spare key?")["intent"])
print(reader.read(reply, "What did the caretaker say in the voicemail? Repeat it word for word.")["intent"])
print(reader.read(reply)["intent"])
```

The example prints `literal`, `reported` and `unknown`. To read a standalone note from the command line:

```sh
python -m socialite read 'Actually, scratch that. I changed my mind.'
```

This note returns `retraction`. `Reader` keeps no conversation history. Pass the preceding turn explicitly each time. The model accepts up to 160 tokens including separators. The reader rejects longer exchanges instead of silently dropping part of the context.

</details>

## Interpret the result

The [eleven labels](data/README.md#the-labels-describe-a-reading-not-an-action) describe different uses of language. `uncertain` means the speaker seems unsure. `unknown` means no label reached 0.50 probability. Only the older CPU reader overrides that decision when a separate sarcasm score reaches 0.59.

Socialite called 227 of the 992 examples literal. The writer intended a different meaning in 35 of those cases. In [“I can collect it tomorrow”](https://socialite.tsc.hk/?pair=41#explorer), the speaker repeated a customer’s message. Both older readers caught the quote. Socialite missed it. A memory system that saved a pickup reminder for the speaker would assign the plan to the wrong person.

Keep the source text and the speaker’s identity separate from the prediction. A `reported` remark can be true. A `retraction` label cannot tell you which statement to withdraw. Never treat a reading as consent, approval, or evidence that somebody made a commitment.

## Run the benchmark site

The site displays saved predictions. It does not collect text or run an inference service.

Install Bun and [Crepuscularity 0.16.5](references.MD#what-runs-on-the-benchmark-page). The Linux x86-64 release needs glibc 2.39 or later and the XKB runtime, even for a static build. On Ubuntu 24.04, install `libxkbcommon-x11-0`. Put `crepus` on your path or set `CREPUS` to its absolute path, then run:

```sh
bun install --frozen-lockfile
bun run check
bun run dev
```

Crepuscularity compiles the transcripts, chart and example browsers for Moonshine. Both scoreboards render at build time. Select a model to see where it disagreed with Socialite. Choose **Show every reader’s answer** to compare the whole field on that call. Under **Feelings**, choose **Misses only** to compare Socialite’s quotes with the writer’s clues. The arrow keys move between bars, pairs and passages when those controls have focus.
