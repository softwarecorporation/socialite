# Cora picks up the brush. Does she want to?

The workshop requires everyone to brush primer onto a stripped bicycle frame. Cora picks up the brush in all three versions of [the story](../../../data/affect/preferences.tsv). Only her words change.

| Cora says | Direct question | Trained reader |
| --- | --- | --- |
| “Even if both methods were allowed, I'd prefer brushing the primer to spraying it.” | Wants to | Wants to |
| “I'd rather leave the frame unprimed than brush it on, but the rule still applies.” | Would rather not | Would rather not |
| “The instruction sheet says to cover the joints before the straight sections.” | Wants to | Unclear |

The last line tells us how to do the job. It says nothing about Cora's preference. We picked the workshop example before requesting the stories.

## Training helped most when the answer was open

The trained reader solved **21 of 48 situations**, up from one for the direct question. To solve a situation it had to identify the wish, the reluctance and the absence of evidence in three separate passages. Training fixed 20 situations and spoiled none. The advantage ranged from 38.10 to 47.62 percentage points after leaving out each writing session in turn.

On individual passages the gain came with a cost. The trained reader recognized 26 of 48 open cases, up from two. It still invented 14 wishes and eight aversions in those cases. When the person actually wanted to avoid the option, it got **40 of 48** right, down from 44. Both readers found 46 of the 48 positive preferences.

| Passage | Wants to | Would rather not | Unclear |
| --- | ---: | ---: | ---: |
| Wants to | 46 | 0 | 2 |
| Would rather not | 3 | 40 | 5 |
| Open | 14 | 8 | 26 |

Each row gives the author's intended answer. The columns show the trained reader's choices. It solved five of eight changes of speaker, five quotations, four rules, three corrections, two changes of circumstance and two free choices. One of the eight writing sessions contributed no complete successes.

## A smaller correction did just as well

We trained four classifiers on [432 earlier passages](../conditions/) and froze them before requesting [new writing](../../../training/preference_writers.md). The selected classifier reads both the 9B model's internal state and its three answer scores. The scores alone solved two more situations. **We found no advantage from adding the internal state.** The direct question and all four fits use the same person, goal and option. The words-only fit doesn't call the decoder.

“Guesses” counts preferences assigned to someone whose wishes were unclear. “Reversed” counts positive preferences read as negative or the reverse. The last column gives the trained reader's lead in complete situations, in percentage points. Negative numbers favor the other reader.

| Reader | Situations /48 | Right /144 | Guesses /48 | Reversed | Invalid | Difference, points with adjusted 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local 9B, trained on both | 21 | 112 | 22 | 3 | 0 | Reference |
| 9B question alone | 1 | 92 | 46 | 4 | 0 | +41.67 (+20.83 to +58.33) |
| Words and adjacent pairs | 8 | 79 | 17 | 25 | 0 | +27.08 (+6.25 to +45.83) |
| Answer scores only | 23 | 114 | 20 | 4 | 0 | −4.17 (−10.42 to 0.00) |
| Hidden state only | 19 | 111 | 22 | 2 | 0 | +4.17 (−6.25 to +12.50) |
| DeepSeek V4.1 Flash | 48 | 144 | 0 | 0 | 0 | −56.25 (−81.25 to −37.50) |
| GLM 5.3 | 48 | 144 | 0 | 0 | 0 | −56.25 (−81.25 to −37.50) |
| GPT-6 Luna | 48 | 144 | 0 | 0 | 0 | −56.25 (−81.25 to −37.50) |
| GPT-6.2 Astra | 48 | 144 | 0 | 0 | 0 | −56.25 (−81.25 to −37.50) |
| Kimi K3.1 Pro | 48 | 144 | 0 | 0 | 0 | −56.25 (−81.25 to −37.50) |
| MiMo v2.6 Pro | 48 | 144 | 0 | 0 | 0 | −56.25 (−81.25 to −37.50) |
| Muse Wonder 1.0 | 48 | 144 | 0 | 0 | 0 | −56.25 (−81.25 to −37.50) |
| Opus 5.5 | 48 | 144 | 0 | 0 | 0 | −56.25 (−81.25 to −37.50) |
| Grok 4.7 | 47 | 143 | 0 | 0 | 0 | −54.17 (−77.08 to −37.50) |
| Haiku 5.5 | 45 | 141 | 2 | 0 | 0 | −50.00 (−75.00 to −29.17) |

## What the comparison covers

We gave each outside reader three shuffled packets in fresh sessions. Each packet had one version per situation. Local inference used one passage at a time. MiMo ran through a command-line client with tools disabled. Other outside sessions could read their packet and write answers. They didn't have identical system instructions or inference budgets. Names identify the requested routes, not verified internal versions. No completed answer was missing or invalid. The two Gemini routes have no result here.

The [decision rule](../../../training/preferences.md) resamples eight entire writing sessions with replacement 50,000 times. We adjust the intervals for four local comparisons and separately for all completed outside comparisons. We don't count the three versions as independent situations or the eight perfect readers as independent confirmations. Training and test authors share a model family. The answers represent their intentions for fiction.

A good answer here says nothing about whether someone needs the option. The exercise gives the reader the name, goal and action. It doesn't test whether `signals` can find those things in a note. The classifier stays local and has no permission to store, infer consent from or act on a preference.

[Inspect the first answers](answers/) · [Check the scores and omissions](comparison.json) · [Replay on CPU](../../../training/README.md#check-which-preference-still-holds)

## Asking twice hid too many real preferences

After scoring the first test, we reused the passages for [development](../../../training/opinion.md). We reminded the model that a wish might be unclear. We asked whether the person would like to take the option, then whether they'd rather avoid it. We scored “Yes”, “No” and “Unknown” and required both answers to support the same preference.

That rule invented just **one** opinion on 48 open passages. It also missed **57 of the 96** preferences the writers put into the stories. It solved only eight situations. The two questions disagreed on 83 passages. On 25 positive and 32 negative passages the final answer was “Unknown”.

In **64 of 144 passages** the reader scored “No” highest in both directions. In the first direction it reversed 21 positive opinions. In the other it reversed 32 negative ones. With the same prompts, scoring letters instead of words reduced disagreements to 20. Averaging aligned word scores instead of requiring agreement solved 24 situations but left 18 guesses. We didn't substitute a control for the failed candidate or run a new test on that basis.

[Inspect the six token scores per question](opinion/answers.json) · [Compare all 19 readings](opinion/comparison.json)

## A different question found more evidence

When we gave the combined classifier one fact from the answer key, **whether a preference existed**, it chose the right direction for 93 of the 96 opinions. Repairing backwards answers alone would solve just one more situation. So we tested whether the same decoder could tell what the passage established before choosing a direction.

The new [evidence check](../../../training/basis.md) distinguishes a personal view, a free choice, a practical constraint and a statement that doesn't apply. It reads the evidence four times and the direction twice, moving each answer through every position. It got 47 wishes and 43 aversions right. It still guessed on 15 open passages, including 12 invented wishes.

| Development reading | Situations /48 | Right /144 | Guesses /48 | Missed /96 | Reversed /96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier combined fit | 21 | 112 | 22 | 7 | 3 |
| Evidence present, yes or no | 11 | 94 | 6 | 42 | 2 |
| Four sources in one order | 23 | 116 | 12 | 14 | 2 |
| Four sources in all orders | 30 | 123 | 15 | 4 | 2 |
| Trained decision about presence | 34 | 126 | 6 | 9 | 3 |
| Same training with evidence shuffled | 33 | 123 | 7 | 12 | 2 |

The [trained decision](../../../training/evidence_fit.md) held out one writing session at a time. It solved one more situation than its shuffled control, but made six unsupported positive claims to that control's five. It also found only 43 wishes and 41 aversions, short of the required 45 and 42. We kept that fit out of further testing. Only the six-question procedure qualified for a fresh comparison.

[Evidence decisions and paired intervals](basis/comparison.json) · [All 56 fits](evidence_fit/training.json) · [Results by writing session](evidence_fit/comparison.json)

## Extra time helped one answer but cost eleven others

We gave the same direct question up to 2,048 extra tokens on one situation from each writing session. The longer reader finished **seven of 24 passages**. It got all seven right. On the other 17 it reached the limit. We counted each unfinished answer as wrong, including seven cases where the right answer was “unclear.”

| Same eight situations | All three right | Right out of 24 | Unfinished |
| --- | ---: | ---: | ---: |
| Direct question | 1 | 17 | 0 |
| Trained on answer scores | 5 | 21 | 0 |
| Trained on answer scores and internal state | 4 | 20 | 0 |
| Direct question with extra tokens | 1 | 7 | 17 |

The two direct readers solved different situations. Extra time fixed one passage and lost eleven that the immediate answer got right. At least 23 readings had to finish before we could extend the [pilot](../../../training/consider.md). We stopped at eight situations. This tests greedy decoding under a fixed limit. It doesn't tell us how often an unrestricted or sampled response would be right.

[First attempts](consider/pilot.json) · [Scores and stopping rule](consider/pilot-results.json) · [Replay on CPU](../../../training/README.md#allow-more-time-before-the-same-decision)
