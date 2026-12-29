# Socialite

**“The spare key is under the blue pot.”** Is the speaker telling you where to look, or repeating someone else’s claim?

| What came before the reply | Socialite’s reading |
| --- | --- |
| Where did you put the spare key? | `literal` |
| What did the caretaker say in the voicemail? Repeat it word for word. | `reported` |
| No previous line | `unknown` |

Socialite reads short English exchanges and standalone notes. One local ONNX model estimates intent, emotion, intensity, conversational move and whether the speaker is signaling that they’re listening. After setup, inference runs on the CPU without a server or a network connection.

[Explore the benchmarks](https://socialite.tsc.hk/) · [Inspect each prediction](benchmarks/readings.json) · [Reproduce the experiments](training/README.md) · [References and licenses](references.MD)

## How much did context help?

Socialite got **733 of 1,104** unseen examples right, compared with **541** when we removed the preceding line. A simpler model trained on the same examples got **763** right. Both models are in this repository. We chose Socialite on development data and [froze the weights](benchmarks/selection.json) before running this comparison.

[![Accuracy by intended meaning, with and without the previous line](benchmarks/benchmark.png)](https://socialite.tsc.hk/#results)

| Reader | Correct | Both readings right | Undecided | Mistaken for literal |
| --- | ---: | ---: | ---: | ---: |
| Socialite | 733/1,104 (66.4%) | 65/192 | 110 | 72 |
| Socialite without context | 541/1,104 (49.0%) | 0/192 | 329 | 105 |
| Simpler model with context | 763/1,104 (69.1%) | 80/192 | 112 | 75 |

Separate AI writing sessions supplied the examples and their intended meanings. A miss includes an undecided answer. The test contains 944 replies and 160 standalone notes. Removing context leaves the notes unchanged. On the 591 replies where Socialite picked a label both ways, it got 445 right with context and 403 without.

The [paired comparison](benchmarks/test.json) resamples whole scenarios. The 95% interval for the change in accuracy was +14.49 to +20.29 percentage points against the reply alone and −4.62 to −0.82 against the simpler model. These intervals describe this test and this pair of weights. Across [five matched runs](training/README.md#check-how-much-the-training-run-mattered), context helped every time. Socialite beat the simpler model twice.

## Where does it go wrong?

In 192 pairs, the exact same reply meant two different things. The first pair shows a mistake: Socialite read “Have you tried throwing a stick?” as a joke about both a robot vacuum and a dog. [Browse all 192 pairs](https://socialite.tsc.hk/#examples) or filter for disagreements.

[![The same question about a robot vacuum and a dog, with both models’ predictions](benchmarks/examples.png)](https://socialite.tsc.hk/#examples)

<details>
<summary>See a disagreement the other way around</summary>

The models disagreed on at least one reading in 77 pairs. Select **Models disagree** and advance one pair. Socialite read “I'm already in bed” as a direct answer about location and an indirect refusal to go out. The simpler model read the refusal as figurative.

<img src="benchmarks/comparison-mobile.png" width="330" alt="Indirect answers on the mobile chart: Socialite got 63 of 87 right, the simpler model got 62."> <img src="benchmarks/disagreement-mobile.png" width="330" alt="Two interpretations of I'm already in bed, with the disagreement filter on.">

</details>

The setup alone can give away the answer. With the reply hidden, Socialite still got both labels right in 34 pairs. On a [harder test](benchmarks/stress.json) that swapped two replies between two setups, neither model got all four readings right in any of 72 scenarios.

On [examples from human studies](benchmarks/transfer.json), Socialite got both sides right in 14 of 33 indirect-answer pairs and 10 of 63 irony pairs. These were written experiments. They don’t measure accuracy on spontaneous conversations, audio or a particular speaker.

## Read an exchange locally

From the repository root, use Python 3.12 to prepare the model once:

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

## Interpret the result

The [eleven labels](data/README.md#the-labels-describe-a-reading-not-an-action) describe different uses of language. `uncertain` means the speaker seems unsure. `unknown` means the model declined to choose. The intent head must give one label at least 0.50 probability. A separate sarcasm score of at least 0.59 overrides that choice, including an abstention. The output exposes both scores and whether the override fired.

Keep the source text and the speaker’s identity separate from the prediction. A `reported` remark can be true. A `retraction` label cannot tell you which statement to withdraw. Never treat a reading as consent, approval, or evidence that somebody made a commitment.

## Run the benchmark site

The site displays saved predictions. It does not collect text or run an inference service.

Install Bun and [Crepuscularity 0.16.5](references.MD#what-runs-on-the-benchmark-page). The Linux x86-64 release needs glibc 2.39 or later and the XKB runtime, even for a static build. On Ubuntu 24.04, install `libxkbcommon-x11-0`. Put `crepus` on your path or set `CREPUS` to its absolute path, then run:

```sh
bun install --frozen-lockfile
bun run check
bun run dev
```

Crepuscularity compiles the chart and example browser for Moonshine. The first view renders at build time. Select a bar for counts, switch between the two comparisons, or filter for mistakes and disagreements. The arrow keys move between bars and between pairs when those controls have focus.
