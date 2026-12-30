# Does the quote support the reading?

**We kept the original reader.** Checking each quote a second time fixed three development passages and spoiled twelve. The check kept the teacher’s wish to play the saxophone but rejected “hates his job.” When the speaker explicitly needed a quiet place to practise, it dropped that need too.

| [Development results](../benchmarks/signals/quotes.json) | Complete passages / 34 | Multiple signals / 12 | Empty controls / 9 | Both sides / 3 | Matched signals / 42 | Unmatched predictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original](../benchmarks/signals/dev.json) | 27 | 10 | 8 | 2 | 35 | 8 |
| Check each quote | 18 | 2 | 9 | 2 | 21 | 1 |

“She wants a parcel shelf” states a wish. Finding out who “she” is may take another sentence. The check corrected the stated or implied label for both versions of that exchange and removed yesterday’s disappointment. But it rejected both readings of “A bigger table.” The context made that a preference in one case and a requirement in the other. Without context the original matched 24 passages and the second pass matched 15. Neither solved a pair.

We designed this exploratory comparison after seeing mistakes on the [34 development passages](../data/signals/dev.tsv). The original already returned no signals for the one line performed as fiction, so the check had no quote to judge there. We cannot tell whether it would fix that mistake on new material. We did not run it on the original 80 test passages or request a new test.

We inspected the retained readings separately. A quote can support a paraphrase while the stated or implied label is still wrong. For example, the check kept “anxiety about boarding” for “I’m anxious about boarding” but still treated the feeling as implied. The 141 additional passes used 38,280 input tokens. They exclude the original extraction.

## Check one quote at a time

Reuse the original reader’s 43 signals and the four signals it reported when we repeated replies without the preceding line. Give the same local 4-bit Qwen3.5-9B decoder the preceding line, the current text, the proposed person, the kind of signal and the quote. Leave out the original stated or implied label, the paraphrase, all other predictions and the writer’s labels.

The [second pass](quotes.py) can mark a signal stated or implied, or reject it. It cannot find a missing signal, change its owner or fix a paraphrase. Keep the original abstentions. If the second pass rejects every signal in an otherwise valid answer, return an empty list.

Ask the question three times, once for each order below. Only the choices move.

| Order | A | B | C |
| --- | --- | --- | --- |
| 1 | Stated | Implied | Reject |
| 2 | Implied | Reject | Stated |
| 3 | Reject | Stated | Implied |

Count the best of the three next-letter scores as one vote. A tie for first casts no vote. Change the reading only if at least two votes select the same meaning. Keep the original label if no meaning wins. Never pick a single order by its score. Three readings by the same model do not provide three independent sources of evidence.

## Decide whether to test on fresh passages

Use the [original whole-passage score](signals.md#score-the-complete-reading) and repeat the reply-only check. Count the passages the second pass fixes and the ones it spoils. Inspect paraphrases separately. Do not tune the prompt or retry a failure.

To qualify, the second pass must keep all four teacher controls, improve from 27 to at least 29 complete passages and solve all three pairs. It must preserve at least eight empty controls and ten complete multi-signal passages. It must match at least 10 emotions, 14 wants, 11 needs, 28 stated signals and seven implied signals, with at most eight unmatched predictions. Stop if any check fails. A pass still requires a separate frozen test on new passages before changing the reader.

## Repeat the comparison

To replay the saved scores, decisions and passage counts without loading the decoder, run `python -m unittest discover -s tests -k test_quote_review -v` in the [CPU environment](README.md).

After [preparing the decoder](../README.md#read-an-exchange-locally), run `python -m training.quotes` from the repository root. The command reads the saved first pass and writes `.cache/signals/quotes.json`. The record lists input lengths and the three letter scores for every pass, first with context and then for replies alone. It excludes the cost of the original extraction.
