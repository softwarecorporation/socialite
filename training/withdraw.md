# Can a second reading safely withdraw a claim?

“Luis says Jo needs a permit. I’ll ask at the desk.” The plan to ask doesn't mean the writer also needs a permit. A check that deletes every claim when it spots a mistake would lose Jo’s requirement too.

## Measure the limit before interpreting a gain

Use [96 development exchanges](../data/affect/dev.tsv) and [34 earlier controls](../data/signals/dev.tsv) only. No test writing, blind review decisions, personal data or outside reader answers. We know the earlier results. These are development comparisons.

For each reading, count the best result achievable with the answers visible, permitting only deletion. A passage is solvable if the response is valid and each reference has a matching kind, person, basis and quote somewhere in it. The references never repeat a person and kind in the same message. Those matches therefore use distinct claims. Keep all matches together and omit everything else. An abstention always fails, even on an empty passage. A pair needs two solvable passages. Verify the bound separately by enumerating all subsets.

On the original reader that limit is 67 out of 96, up from 58. Only nine mistakes are fixable this way. Test the same premise on the [eight-pass readers](fields.md). If they have too few extra claims to improve on their own reading, don't spend another training run on a stronger filter.

## Apply one rule to the existing readings

Use the same local 9B decoder for three questions. Start with the eight-pass retention adapter and the [reply-only directness check](directness.md). Get a separate answer from `signals`, without the adapter. For each claim in the first answer, also check the matching [role and kind](presence.md) with the frozen `both` classifier. It uses one question per distinct combination of speaker or other person and feeling, wish or requirement. It can't distinguish two named people, and it never supplies a quote.

**Candidate:** withdraw a claim only when the original answer is valid, has no claim for that person and kind, and the role classifier doesn't find that kind for that role. Match names with the existing scoring rule. A missing or invalid answer isn't a negative. Don't change the remaining words, order, directness or offsets. Never convert an abstention to an empty answer. A negative here means we omit the claim. It doesn't establish that the opposite is true.

Compare each check used alone. Also reverse the two generators so only `signals` claims can survive. Keep the original, the unfiltered trained reader and both deletion limits in the report. Repeat with each of seeds 42, 43 and 44. Each seed is a separate reader. Don't combine their votes or pick one using these results. Don't use the weighted arm.

## Keep complete readings and supported claims

All three candidates must pass the [original selection and control checks](attribution.md#how-a-candidate-qualifies). For each seed on each panel, require no fewer complete passages, complete pairs or matched claims of any kind than before filtering the trained reader. Require strictly more complete development passages for seed 42 and in total, with fewer unmatched claims in total. Count removed items even when a passage still fails. Require the same complete-passage count or better after dropping any one development writer from the pooled comparison. Only this two-check direction may advance.

Even a perfect deletion rule can't recover a missing wish or prove that a paraphrase is supported. It can also make a selective quotation misleading. A pass requires reproducing all 130 decisions in single-message inference, then freezing seed 42 for a [new independent comparison](exam.md) and a [blind review of every interpretation](interpretations.md) against the installed reader. No decision here changes memory, consent or the default reader.
