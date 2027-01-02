# Can the reader tell when the passage doesn't say?

Someone signs up for a rota. Did they ask for the shift, take it reluctantly, or simply follow the schedule? The [previous classifier](preferences.md) supplied an opinion in 22 of the 48 passages that left it open. It also missed seven actual preferences. We need to count both mistakes. Saying “unknown” to everything would avoid the first and fail the second.

Use all 144 [previously tested passages](../data/affect/preferences.tsv) for development. Use none of the outside readers' answers. Keep the direct question, the classifier using just its scores, and the classifier using scores and state as controls. The new method changes how we ask the same frozen 4-bit Qwen3.5-9B. It fits no parameters and reads one passage at a time.

## Separate three changes

1. Ask whether the named person would like to take this option now. Also ask the opposite question, whether they'd rather avoid it. For both questions “no” means the opposite preference, never a lack of evidence. Put the passage, name, goal and option in the same order. Map both answers back to the same three meanings before comparing them.
2. Repeat with a reminder that the answer might be missing. A goal or an assignment doesn't establish a preference. An outdated preference or another person's view needn't apply. A free choice between viable alternatives can express it. Don't include any worked example.
3. At the same position in each prompt, read the three letters and the three words “Yes”, “No”, “Unknown”. Require six distinct single-token continuations that leave the prefix intact. Compare the three letters to one another and the three words to one another. Resolve ties in the listed order. Show the first reading, the reversed reading, the choice from the average of the two aligned score vectors and the choice requiring both readings to agree. When they disagree, withhold the preference. Count such a decision as correct only when the passage supplied neither preference. A missing score stops the experiment.

[Slobodkin et al.](https://aclanthology.org/2023.emnlp-main.220/) and [Gorodissky et al.](https://aclanthology.org/2025.starsem-1.8/) studied missing answers in question answering. [Alzahrani et al.](https://aclanthology.org/2024.acl-long.744/) compared scoring letters and answer content under the same prompt. None establishes whether those choices help here.

## Decide before reading any new stories

The only candidate uses the reminder, word scores and agreement. It needs more complete situations and more individual answers right than all three earlier controls. Against both trained controls require fewer guesses on open cases, no more reversed preferences, no more unsupported positive or negative readings, and at least as many correct positive and correct negative readings separately. It must keep the lead in complete situations over both fits after omitting any writing session. Show the paired intervals from the [earlier method](preferences.md), with a separate adjustment over all other new readings. Attribute a gain to one change only when the matching control lacks that change alone, the adjusted lower bound is positive and the candidate invents no more preferences.

These are development checks. Even a pass would require a frozen new test with independent writing before considering a user command. Don't promote a different candidate on these passages, change the old results, or use a preference to infer a requirement or permission.
