# A need in one note and a wish in another

The ferry crew can't boil water on a broken stove. What will get tea service going again? **“The kettle.”** On another sailing the stove works and the writer likes carrying the kettle over to the table. Same answer, different meaning.

Asked directly, the local model correctly read a need and then a wish. Covering the words to check whether they belonged to the writer made it reject the first answer. Training that check on 80 earlier statements about feelings recovered both. [See the two notes and switch readers](https://socialite.tsc.hk/#quotation).

## The trained check solved 26 of 36 pairs

Each note marked one line. In 24 pairs only one writer stood behind it in the present. In the other 12, both writers did but the meaning changed. A pair counts only if both answers match the [writing assignment](../../../training/meaning_writers.md). “Extra” counts false attributions on 24 negatives. “Missed” counts rejected current views out of 48. All readers gave valid answers. No reader chose a wrong kind on a current view it accepted.

| Reader | Both /36 | Ownership /24 | Meaning /12 | Notes /72 | Extra | Missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | 36 | 24 | 12 | 72 | 0 | 0 |
| Claude Opus 5.5 | 36 | 24 | 12 | 72 | 0 | 0 |
| DeepSeek V4.1 Flash | 36 | 24 | 12 | 72 | 0 | 0 |
| GLM 5.3 | 36 | 24 | 12 | 72 | 0 | 0 |
| GPT-6 Luna | 36 | 24 | 12 | 72 | 0 | 0 |
| GPT-6.2 Astra | 36 | 24 | 12 | 72 | 0 | 0 |
| Grok 4.7 | 36 | 24 | 12 | 72 | 0 | 0 |
| Kimi K3.1 Pro | 36 | 24 | 12 | 72 | 0 | 0 |
| MiMo V2.6 Pro | 36 | 24 | 12 | 72 | 0 | 0 |
| Muse Wonder | 36 | 24 | 12 | 72 | 0 | 0 |
| Local 9B, trained on feelings (`transfer`) | 26 | 16 | 10 | 62 | 6 | 4 |
| Local 9B, reverse order | 18 | 12 | 6 | 51 | 8 | 13 |
| Local 9B, direct question | 14 | 2 | 12 | 50 | 22 | 0 |
| Local 9B, visible line | 14 | 2 | 12 | 50 | 22 | 0 |
| Local 9B, no ownership check | 12 | 0 | 12 | 48 | 24 | 0 |
| Local 9B, split question | 10 | 8 | 2 | 41 | 1 | 30 |
| Local 9B, first order | 0 | 0 | 0 | 28 | 0 | 44 |

The direct question accepted 22 of the 24 lines that didn't express the writer's current view. The planned primary rule, `split`, went too far the other way. It rejected **30 of 48 current views**. In the same four readings per note, `transfer` used a learned decision from the decoder's internal state and its answer scores. It cut the misses to four but introduced five more false attributions than `split`.

One mistake: Mara tries two microphones and says “The desk mic gets my vote.” The writer doesn't mind which one they use. The trained rule assigned Mara's preference to the writer. It also missed a real need for a replacement fuse at the same radio station. [Inspect E1 and E2](../../../data/affect/meaning.tsv).

## Which differences held up across writing sessions?

The [plan](../../../training/meaning.md) specified the trained comparison alongside the primary test. The table reports the first reader's lead in complete pairs, with separate adjustments for the two trained contrasts, six local primary contrasts and three outside primary contrasts. “Exchange” counts ties and more extreme differences under all 4,096 ways of swapping the two readers within entire writing sessions.

| Comparison | Pairs ahead | Adjusted 95% interval | Exchange |
| --- | ---: | ---: | ---: |
| Trained minus direct | +12 | +5 to +18 | 36/4,096 |
| Trained minus visible line | +12 | +5 to +18 | 36/4,096 |
| Trained minus split | +16 | +7 to +25 | 16/4,096 |
| Split minus direct | −4 | −13 to +4 | 1,664/4,096 |
| Split minus any of the three planned outside readers | −26 | −31 to −20 | 2/4,096 |

The trained rule cleared all three planned local checks. The primary rule didn't. Direct and visible line gave identical decisions, so the two comparisons with them are not independent replications. The ten outside readers each solved all 36 pairs. We didn't plan a test of the trained rule against them. The [complete results](comparison.json) include the omitted-session differences and every planned comparison.

## What this measures

Twelve GPT-6.1 Sol writing sessions supplied three pairs each. We edited them before prediction. The sessions may share writing habits. The intervals hold training fixed and don't account for previous experiments. Every short fragment in these pairs expressed the writer's own view. The test doesn't establish that the rule works for fragments quoted from someone else, for unmarked text or for real messages.

The same local Qwen3.5-9B read each note alone. Direct, no check and the single orders used two passes each. The others used four. Outside readers saw two separate packets of 36 notes with one version per pair. The [first answers](answers/) came from separate sessions. We requested GPT-6.2 Astra, Claude Opus 5.5 and GLM 5.3 for the planned comparisons. We added seven complete readers for description. Gemini 4 Hydrogen and Neon were unavailable. Only the new fictional notes went to outside readers. No outside answer trained the model.

[Replay the answers or try your own line](../../../training/README.md#interpret-one-marked-line) · [Every decision](readings.json) · [Sources](../../../references.MD)
