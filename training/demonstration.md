# Does showing the same answer twice teach the reader what the question changes?

**No improvement on complete passages.** The repeated replies averaged 35.5 of 96, compared with 36 for different replies. Both averaged seven complete pairs. Repetition helped with implied claims, but neither set of examples came close to the earlier reader. The parser rejected 40 to 45 answers per run, up from four. We counted those as misses, even on passages with no claims.

| Demonstrations | Complete /96 | Pairs /20 | Several signals /24 | Empty /16 | Implied /16 | Stated needs | Unmatched | Abstentions | Controls /34 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Earlier examples](../benchmarks/affect/directness/selection.json) | 76 | 13 | 22 | 11 | 14 | 19 | 15 | 4 | 29 |
| [Lamp twice (AA)](../benchmarks/affect/demonstration/AA/) | 34 | 7 | 4 | 10 | 12 | 6 | 18 | 43 | 20 |
| [Bell twice (BB)](../benchmarks/affect/demonstration/BB/) | 37 | 7 | 7 | 9 | 12 | 9 | 17 | 40 | 18 |
| [Lamp, then bell (AB)](../benchmarks/affect/demonstration/AB/) | 35 | 6 | 7 | 10 | 10 | 9 | 10 | 45 | 16 |
| [Bell, then lamp (BA)](../benchmarks/affect/demonstration/BA/) | 37 | 8 | 7 | 9 | 10 | 9 | 11 | 45 | 16 |

All four variants replaced examples that showed more than one claim and a full clause as evidence. The comparison can't tell us which change explains the large drop against the earlier prompt. We rejected the candidate on development and collected no new test passages.

## When to run this comparison

Only run this comparison if both [averaging](mean_update.md) and [additional training](additional.md) fail development, and there is room for every control. Don't run it after a successful development screen followed by a failed independent test. The earlier 160 exchanges, the outside judgments and the human comments remain out of training and selection. No changes to published readers, tests or evidence checks.

## Change one thing in the examples

The original prompt shows two independent statements. Neither requires context to interpret. In development the generator sometimes lost implied meanings before any later check could see them. A few short answers meant a wish in one context and a requirement in another. We want to know whether showing such a contrast affects a *different* reply with no shared facts. [Orsini and Brunato, Table 2](https://aclanthology.org/2026.nonliteral-1.2/) found no strict improvement from their same-utterance demonstrations. [Elazar et al., Table 7](https://aclanthology.org/2024.findings-emnlp.205/) observed different effects on ordinary and counterfactual questions when adding examples. Neither establishes a benefit here.

Keep the original Qwen3.5-9B decoder without adapters, the same quote projection and the same trained passage and reply-only checks. Replace only the two examples at the end of the original instructions. Give the first person the same role in each example. The first question always asks about a wish. The second asks about a prerequisite. In both, a short noun phrase answers the question without explicitly naming the kind of claim.

Use two new, concrete nouns A and B. Test AA and BB, where the words of the reply stay the same despite the change of question, and AB and BA, where they don't. Across the two runs on each side, the words, answer labels, order and number of demonstrations match. Verify equal token counts before inference, and reject a match between a demonstration turn and any target in earlier writing or the new training material. Keep the same two objects, questions and permutations for every input, no retrieval or routing. The original demonstrations are a reference for existing accuracy, not an equal-content control.

Do not change the instructions, field order, greedy completion, stop conditions, input and output limits, basis check or interpretation rubric across the four prompts. Reject rather than truncate an overlong prompt. We excluded a simultaneous change of field order: reported effects on structured extraction differ by model and corpus ([Hellwig et al., Table 16](https://arxiv.org/html/2605.28058v2), [Yang et al., Table 26](https://aclanthology.org/2025.naacl-long.603/)). An effect here could reflect lexical repetition, not an abstract ability to reason.

## One candidate, three checks

Prespecify AA as the only candidate and BB as a replication. Never pick the better prompt, combine readings or look for a better pair after scoring. Use all 96 development passages and 34 controls. Compare the mean number of complete passages, pairs and implied signals across AA and BB against AB and BA. Require more complete passages and pairs in total and no loss of implied items. Each of AA and BB must pass the original development and control rules, match at least 14 of 16 implied claims and at least as many explicitly stated needs as the original unadapted reader with reply-only directness. Require no more unmatched claims than that reader. AA must beat that same reader on complete passages and pairs. Report full scores, including abstentions and multiple signals, for all four.

Passing development does not establish a benefit on new writing. Freeze the AA reader, then follow the full [exchange](exam.md) and [blind interpretation](interpretations.md) protocols on different writing, with the public `signals` reader as baseline. As before, a single new or stronger unsupported claim can rule out replacement.

## Repeat the four prompts

Use the fitted evidence checks from the [directness study](directness.md#reproduce-the-comparison) in the same environment. Every prompt passed the length check. The 130 input lengths ranged from 395 to 421 tokens.

```sh
set -e
for pattern in AA AB BB BA; do python -m training.demonstration "$pattern"; done
python -m training.demonstration compare
cmp .cache/affect/demonstration/selection.json benchmarks/affect/demonstration/selection.json
```
