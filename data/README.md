# Fictional English exchanges

Each row asks what the speaker means by `text`, given at most one `previous` turn. An empty `previous` marks a standalone note. The writer supplied one `intent` even when several interpretations could fit. The reader never sees the label or the `group` identifier.

The examples are original model-generated writing. No calls, account histories, audio, or private notes went into these files. Separate sessions wrote training, development, and test scenarios without seeing other splits or predictions. The same model family wrote most of them, so style and subject matter can carry across splits. A second family (GLM-5.3-Flash) wrote `dictated` and `casual`. All three speech-like challenges use written text, without a speech recognizer or a recording.

## Splits and sampling units

Keep each `(file, group)` together. A switch is two different setups for exactly the same reply with different intended meanings. A scenario can contain two switches, so the number of switches can exceed the number of groups.

| File | Rows | Groups | Switches | Role |
| --- | ---: | ---: | ---: | --- |
| `train.tsv` | 3,991 | 2,565 | 888 | Dialogues, notes, and paired readings |
| `supplement.tsv` | 1,120 | 780 | 340 | Standalone notes, implied meanings, and changes of frame |
| `crossed.tsv` | 1,122 | 417 | 429 | Swapped replies, changes of word sense, and irrelevant context |
| `alternatives.tsv` | 1,104 | 276 | 276 | Both a literal and an alternative reply to each setup |
| `standalone.tsv` | 1,136 | 568 | 0 | Two notes on the same topic with different intents |
| `dry.tsv` | 1,196 | 598 | 238 | Understatement, playful promises, irony, and implied requests |
| `play.tsv` | 888 | 444 | 112 | Playful replies, wordplay, and deadpan jokes paired with sincere readings |
| `dev.tsv` | 480 | 360 | 60 | Model selection and temperature fitting |
| `test.tsv` | 1,104 | 712 | 192 | Primary comparison |
| `stress.tsv` | 384 | 120 | 192 | 72 crossed scenarios and 48 offers |
| `spoken.tsv` | 188 | 94 | 94 | Playful commitments and indirect deferrals |
| `dictated.tsv` | 160 | 80 | 0 | Standalone notes with sincere controls |
| `casual.tsv` | 238 | 119 | 59 | Unpunctuated dialogue, with 60 unchanged controls |

`python -m training.data --references` prints the counts and file digests. It checks the shapes of the groups and looks for repeated utterances, including matches between a question and a reply. It compares both normalized alphanumeric text and the reader's token IDs. Evaluation collisions went back to the writers before scoring. We dropped overlapping training groups in full. The check also covers the optional training comparisons and external evaluation materials. It cannot detect every paraphrase or rule out exposure during pretraining.

## The labels describe a reading, not an action

| Intent | Intended use |
| --- | --- |
| `literal` | A sincere direct answer, current statement, preference, or request |
| `sarcasm` | Verbal irony, including praise that communicates criticism or the reverse |
| `joke` | Play, teasing, or a pretend commitment |
| `figurative` | An idiom, metaphor, or exaggeration used to make a serious point |
| `indirect` | An implied request, suggestion, or refusal |
| `hypothetical` | An imagined condition or a role-play scenario |
| `reported` | Another person's words or position |
| `emotion` | An expression of feeling |
| `uncertain` | A guess or hedge by the speaker |
| `retraction` | A correction, cancellation, or withdrawal |
| `past` | A former preference, habit, or situation |

`uncertain` describes the speaker. `unknown` means the reader abstained. A fact about the past can be true, and a person can sincerely express an emotion. The distinction from `literal` concerns how to interpret the turn, not whether to believe the speaker.

## Two independent readings of 588 examples

Four additional model sessions each saw 175 shuffled examples without writer labels or group IDs. These covered `spoken`, the offers in `stress` and six single examples per intent from `test`. Four fresh sessions each labeled 119 examples from `casual`. Two sessions divided each round so that neither saw both sides of a pair. The two rounds produced the `first` and `second` columns of `annotations.tsv`. `member` starts at one within each group.

The consensus diagnostic keeps a group only if both readers agreed with the writer on every member. That leaves 88 of 94 spoken pairs, 38 of 48 offers, all 66 single examples and 85 of 119 casual pairs. For instance, the two readers both judged “im adopting every single one of them” to be a joke even when the speaker had just heard that the shelter needed homes for kittens. The writer intended a real commitment in that setting. The primary scores keep every example and the original labels. Agreement among models is no substitute for asking the speaker.
