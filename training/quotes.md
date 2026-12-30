# Does the quote support the reading?

“She wants a parcel shelf” states a wish. Finding out who “she” is may take another sentence. The [original reader](../benchmarks/signals/dev.json) found the right person in both versions of that exchange but called the wish implied. It also reported a past disappointment as current and turned a denial into a wish.

This exploratory comparison uses only the [34 development passages](../data/signals/dev.tsv). We designed it after seeing examples of those mistakes. We keep the original 80 test passages out of the experiment. No result here can revise their score.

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

After [preparing the decoder](../README.md#read-an-exchange-locally), run `python -m training.quotes` from the repository root. The command reads the saved first pass and writes `.cache/signals/quotes.json`. The record lists input lengths and the three letter scores for every pass, first with context and then for replies alone. It excludes the cost of the original extraction.
