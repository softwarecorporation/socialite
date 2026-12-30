# Can training teach the reader to use the previous line?

“A windscreen for the mic” can answer two questions. What’s on your wish list? What can’t you work without? We test whether training helps Socialite distinguish a preference from a requirement without assigning feelings to people who never expressed them.

## What changes

Keep the original [signal instructions and evidence parser](../socialite/signals.py), greedy decoding, 512-token prompt limit, 192-token generation limit, and [scoring rules](signals.md). The original 80 test passages are no longer blind. Neither they nor the original 34 development examples supply training targets. Use the [320 new training passages](../data/affect/train.tsv), including 64 pairs with the same final words, to update the signal path of the same 4-bit Qwen3.5-9B decoder. No private conversation, profile, other reader’s test answers or runtime feedback enters training.

The [trainer](tune_signals.py) computes the hidden states of the first 31 blocks once. For each passage, predict the assistant’s answer including its stop token, using only preceding tokens at each prediction. Average cross-entropy over answer positions, then over eight passages. The prompt contributes context but no loss. Include empty answers. Leave the original weights frozen and fit rank-eight updates with scale eight on the last block. The separate [view of that block](../socialite/signal_adapter.py) shares the decoder, without changing the projections used by the other tasks.

| Recipe | Trainable projections | Extra loss | Learning rate |
| --- | --- | --- | ---: |
| `attention` | Query and value | None | 0.0008 |
| `paired` | Query and value | First disagreement | 0.0008 |
| `wide` | Query, value, attention output and feed-forward output | First disagreement | 0.0004 |

For paired training, find the first token where the two intended answers differ. Up to that point, both readers have the same answer prefix. For each side, subtract the other answer token’s logit from the correct token’s logit. Add 0.08 times softplus of one minus this difference. A preference should win in one context and a requirement in the other. The weight is zero for unpaired passages. The wide trial changes both capacity and step size, so a difference there cannot be attributed to either change alone.

Use seed 42, AdamW with weight decay 0.01, and clip the gradient norm to one per update. Save each epoch. Compare only epochs two and four for each recipe. The original reader is the control. Check that zero updates reproduce its outputs, that gradients reach only adapter matrices, and that loading a saved adapter reproduces its behavior.

## How a candidate qualifies

Score [96 separate development passages](../data/affect/dev.tsv) using the current line and any previous line. Whole-passage success requires exactly the intended signals, their owners, the stated/implied distinction and quotes covering the designated cues. An abstention fails. Count a pair only when both answers pass. Review the paraphrases separately: the structure alone can miss a wrong interpretation.

The [selection rule](attribution.py) requires at least eight more complete passages and three more complete pairs than the original, with at least eight of twenty pairs solved. No loss is allowed on empty passages or the count of correctly inferred implicit items. Allow at most one fewer correct multi-signal passage, one fewer match in each kind, two more abstentions and no more unmatched predictions. These are practical screening rules, not significance tests.

For each survivor, check the original 34 development passages. Require at least 24 complete, seven empty, eight multi-signal, two complete pairs, four implied items and six items of each kind. The four original controls `note01` through `note04` must still pass. Rank eligible readers by complete new passages, complete new pairs, fewest unmatched items, then complete original passages. Break a tie by recipe order in the table, then earlier epoch. Repeat the selected recipe with seeds 43 and 44 as stability checks. Never substitute a more favorable seed for 42.

If nothing qualifies, do not open a new test. Record the failures before designing a different development experiment. If a candidate qualifies, freeze it before collecting independent test writing. Compare full-context readings and a repeat with the preceding line removed. Keep each pair intact when resampling within each writer. Inspect misses and report empty cases, abstentions, attribution, and interpretation errors even when the total improves. Do not promote an adapter on the development result alone.

## All six updates missed indirect signals

The best total came from the paired update after four epochs. It read ten more passages correctly and solved three more pairs. But it lost four of the original reader’s correct implied items and picked up just one new one. **None qualified.** The original reader stayed in place. We did not request a new test for these updates.

| Update, epoch | Complete /96 | Pairs /20 | Several signals /24 | No claims /16 | Implied items /16 | Unmatched items | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 58 | 9 | 17 | 8 | 14 | 26 | 12 |
| Attention, 2 | 62 | 9 | 19 | 13 | 4 | 15 | 7 |
| Attention, 4 | 64 | 11 | 17 | 15 | 9 | 7 | 4 |
| Paired, 2 | 65 | 12 | 17 | 14 | 9 | 10 | 5 |
| Paired, 4 | 68 | 12 | 19 | 13 | 11 | 18 | 5 |
| Wide, 2 | 63 | 8 | 21 | 13 | 2 | 9 | 11 |
| Wide, 4 | 65 | 8 | 21 | 13 | 6 | 14 | 7 |

An empty list and an abstention mean different things. After four epochs the attention update returned an empty list on **21 passages that contained a signal**, compared with two for the original. Those omissions explain part of the apparent drop in unmatched predictions. See the [individual readings](../benchmarks/affect/attribution/dev) and [selection record](../benchmarks/affect/attribution/selection.json). These counts test the kind, person, basis and quote. They don’t grade the free-text paraphrase.

## Reproduce the development runs

Use the [pinned MLX environment](../requirements-mlx.txt) on Apple silicon. Prepare the decoder once. The commands below use the default cache and do not require an API or a network connection after preparation.

```sh
python -m socialite.context prepare
python -m training.attribution original
python -m training.tune_signals attention paired wide
for recipe in attention paired wide; do python -m training.attribution "$recipe"; done
python -m training.attribution select
```
