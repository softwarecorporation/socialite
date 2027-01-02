# Fictional English exchanges

Each row asks how to read `text`, given the context in `previous`. An empty `previous` marks a standalone note. In the intent and call files the writer supplied one `intent` even when several interpretations could fit. The reader never sees the label or the `group` identifier.

The examples are original model-generated writing. No calls, account histories, audio, or private notes went into these files. Separate sessions wrote training, development, and test scenarios without seeing other splits or predictions. The same model family wrote most of them, so style and subject matter can carry across splits. A second family (GLM-5.3-Flash) wrote `dictated` and `casual`. All three speech-like challenges use written text, without a speech recognizer or a recording.

## Feelings, wants and needs

The [signal files](signals/) allow several answers or none. Each `expected` item gives a kind, a person, `stated` or `implied`, and a cue copied from the current text. A dash means the writer intended no current signal. The [protocol](../training/signals.md) explains what counts as a match and how the reader uses a previous line.

The [34 development passages](signals/dev.tsv) include ten author examples (`note`) and two sets of twelve from separate AI writing sessions (`lane` and `dock`). The English teacher is a fictional example. We used these passages to choose the instructions and kept them out of the test.

Four other sessions wrote [80 test passages](signals/test.tsv) after we froze the instructions and scoring rules. We requested GPT-6.3 Astra for `reed` and `tide`, and GPT-6.1 Sol for `vale` and `arch`. These sessions had previously written fictional calls for a different task. They received neither the signal prompts nor Socialite’s responses. Before running the reader, we asked the writers to clarify six past-tense scenes and replace one physical reaction that resembled a development example. We kept all 80 passages.

Each set of 20 contains six direct accounts with several signals, four situations with implied signals, four controls and three pairs. In each pair the same reply follows two different lines. The groups change who the reply describes, whether an item is wanted or required, and whether someone speaks for themselves or plays a part. These deliberately similar situations test specific distinctions. They do not represent how often people express them in conversation.

### Training the reader to use the setup

The first test is now a regression check. For the next reader, eight sessions wrote [320 training passages](affect/train.tsv) and complete answers, including 64 pairs with the same reply. Four more wrote [96 development passages](affect/dev.tsv) with 20 pairs and a shorter answer key. For example, “A lathe” can be essential to repair a clock spindle or something the repairer could do without. Only the earlier question tells us which.

| Split | Requested GPT-6.3 Astra sessions | Requested GPT-6.1 Sol sessions |
| --- | --- | --- |
| Training | `porch`, `ramp`, `switch` | `hearth`, `league`, `lobby`, `shift`, `wild` |
| Development | `rail`, `stage` | `fair`, `sky` |

Four separate reviews covered all 320 training rows. Before fitting we clarified 14, mostly to remove assumptions in paraphrases. For example, someone who wants to run a half marathon might already have entered it. The development references stayed unchanged. No turn appears in both splits, even after removing case, spaces and punctuation. The writing sessions shared a labeling guide and model families, so this separation does not remove stylistic similarities.

### New examples versus more passes through the same examples

“Could we move the puppy class to the garage, then?” If both rooms are approved, the speaker prefers the garage. If the lease permits puppies only in the garage, they need to move the class there. The [additional training set](affect/additional.tsv) includes 128 pairs and 64 single passages. We used it in a [matched training comparison](../training/additional.md), never to measure performance on new writing.

Eight new sessions each wrote 40 passages. We requested Grok 4.6 for `fruit` and `lift`, GLM 5.3 Flash for `ink` and `leash`, GPT-6.3 Astra for `lens` and `prism`, and GPT-6.1 Sol for `seam` and `trail`. These names describe the requests. We instructed each session to use only its brief and write a new file. The sessions shared a machine and a labeling guide.

Separate reviewers read all eight sets. We clarified the person, whether a condition blocked an activity, which claims still applied and which words supported each one. After review, all answers passed the real parser. No normalized turn matched an earlier input. These are 358 fictional claims: 133 feelings, 130 wishes and 95 requirements. No personal notes or outside readers’ test answers supplied a training label.

### The same words can belong to different people

“He's the worried one, not me.” In `roof01` the speaker means Omar. In `roof10` the same words refer to Mr. Kwan. A reader that detects worry but assigns it to the speaker misses both.

We fixed the [reader and scoring rules](../training/exam.md) before eight new sessions wrote [160 exchanges](affect/test.tsv). Each session wrote five pairs with identical replies and ten single examples. Of the 160 exchanges, 45 call for no current signal and 32 contain several. The 159 intended signals include 79 feelings, 49 wishes and 31 requirements. The writers marked 62 as implied.

| Requested writer | Session IDs |
| --- | --- |
| Grok 4.6 | `clay`, `night` |
| GLM 5.3 Flash | `pantry`, `roof` |
| GPT-6.1 Sol | `gear`, `tide` |
| GPT-6.3 Astra | `clerk`, `porchlight` |

Before any reader saw the exchanges, writers corrected an overlapping reply, two owner spellings and ambiguous scenes. We clarified the context in `pantry03`, `pantry05` and `pantry19`, and made the physical cues in `roof04` and `roof16` explicit in the text. We kept the intended people, kinds and stated or implied labels. Neither turn matched any of 90,125 earlier strings after removing case, accents, spaces and punctuation. This check cannot catch paraphrases.

All 160 count. The references describe what the writers meant. The [separate review](../training/interpretations.md) asks whether the local readers' paraphrases have support in the text. Neither exercise asks a person about their own feelings.

### One feeling per message

Eight other sessions wrote [256 fictional messages](affect/eight.tsv) for the [eight-choice test](../training/eight.md). Each session contributed one direct statement, one indirect example, one contrast and one casual message for each label. In a contrast, a person might mention a friend’s reaction or deny a feeling. The reader has to find the writer’s own response. The `neutral` label covers ordinary information and questions without a clear emotional stance.

| Requested writer | Subjects |
| --- | --- |
| Grok 4.6 | `brick`: sharing a home, `booth`: convention exhibits |
| GLM 5.3 Flash | `till`: small businesses, `paw`: fostering pets |
| GPT-6.1 Sol | `dune`: an outdoor club, `cable`: broken devices |
| GPT-6.3 Astra | `post`: long-distance friendships, `ladle`: a community kitchen |

These names record the requested routes. We can’t verify which checkpoint handled each session. A reader from the same family may recognize a writer’s style. The labels reflect what the writers intended. For judgments by human readers, see the [separate GoEmotions and BRIGHTER tests](../training/emotions.md). This repository contains neither dataset’s comments.

### What changes when the writer swaps places with someone else?

The [second set of 256 messages](affect/focus.tsv) includes 128 standalone messages and 64 pairs. A pair changes which reaction belongs to the writer. Each message has one intended answer. The two messages can use similar words, but the answers must differ. Each label occurs 32 times. See the [writer brief](../training/focus_writers.md) and [scoring rules](../training/focus.md).

Eight new GPT-6.3 Astra sessions each wrote 32 messages. The settings are pottery (`clay`), a newspaper (`copy`), a campsite (`dusk`), clothing repairs (`dye`), an airport (`gate`), pigeon racing (`loft`), a greenhouse (`moss`) and roller derby (`rim`). Four other sessions checked the intended readings. We gave recurring names distinct replacements across settings before sealing the messages. No message matched the 90,835 earlier strings after normalization. Similar wording or situations can still recur.

The question, weights and rules were fixed before the sessions wrote these messages. An outside reader saw 128 messages at a time, with the two sides of each pair in different sessions. A local reader saw one at a time. This exercise measures whose reaction the reader picks when it has to choose one. It doesn't test whether the reader can recognize two simultaneous feelings.

### What if the writer feels two things at once?

The [mixed-feeling file](affect/voices.tsv) has 80 pairs. The `without` message expresses `fixed` alone, which can be `none`. The `with` message keeps that reaction and adds the feeling in `added`. Someone else may feel the same way in either message. In half the pairs, the writer goes from one group to two. The other half go from none to one. Each group appears in 32 of the 160 messages.

We fixed the [comparison](../training/voices.md) before eight new sessions wrote the [assigned combinations](../training/voice_writers.md). We requested GPT-6.1 Sol for A, C, E and G and GPT-6.3 Astra for B, D, F and H. We clarified ambiguous wording before freezing the messages. No two messages matched each other or any of the earlier strings we checked after Unicode decomposition, case folding and removal of non-alphanumeric characters. This check doesn't rule out similar stories.

We split each pair across two shuffled packets. An outside reader saw only the numbered messages and instructions. The [saved answers](../benchmarks/affect/voices/answers/) use five digits in the order anger, fear, joy, sadness and surprise. For example, `01100` means fear and joy. No message or answer from this exercise goes into training.

### Does the writer share someone else’s reaction?

The [second set of 80 pairs](affect/sharing.tsv) uses the same five groups and answer format. The writer shares another person’s reaction in 40 pairs, takes their place in 20, and starts expressing a feeling in the remaining 20. The [writing schedule](../training/sharing_writers.md) gives the order in each setting. The [comparison](../training/sharing.md) counts a pair only if both messages have every label right.

Four other sessions wrote [60 calibration messages](affect/sharing_calibration.tsv). Only these messages and their intended groups set the cutoffs. We kept the [outside answers](../benchmarks/affect/sharing/answers/) separate from that decision. The [results](../benchmarks/affect/sharing/) identify the writing sessions and the limits of model-written tests.

### Can the other person change the answer about the writer?

Each [situation](affect/holder.tsv) has a common opening. Append one sentence for the writer (`w0` or `w1`) and one for someone else (`o0` or `o1`) in the order given by `first`. A `1` supplies evidence of the named feeling. We keep the two sentences independent, so swapping just one changes only one person’s reaction. The [four versions](../training/holder.md) go to four different outside sessions per reader.

We requested GPT-6.3 Astra for settings A, B, G and H and GPT-6.1 Sol for C through F. We reviewed the writing against the [brief](../training/holder_writers.md) and clarified ambiguous cues before prediction. None of the 160 messages matched the 66,399 earlier strings we checked after normalization. That check can’t rule out similar situations or writing styles. No test answers entered training.

### Who meant the words in quotes?

In the [quotation test](affect/quoted.tsv), `w0` and `w1` contain the same first-person line. Only `w1` uses it to express the writer’s current feeling. In `w0` someone else says it, the writer no longer feels that way, the line is a performance, or the writer is imagining a possibility. The [schedule](../training/quoted_writers.md) assigns ten stories to each change and sets the order of the companion’s cue. Each story has four versions just as above.

We requested GPT-6.1 Sol for A, C, F and H and GPT-6.3 Astra for B, D, E and G. We reviewed and edited the fiction before any predictions. We checked all 40 quotations for duplicates and all 160 messages against 66,761 earlier strings. We found no normalized text matches. Related models can still share a style. The answers reflect the writing assignments, not human judgments.

For the [written statements](affect/stance.tsv), eight GPT-6.1 Sol sessions used the [same four versions](../training/stance_writers.md) in 40 new situations. Every opening adds an independent wish or practical need. We edited the framing before prediction. The [five new fits](../training/stance.md) learned from the two preceding sets of stories, which now count as development material. No outside answers went into training.

### Does the line convey a feeling, a wish or a need?

Twelve new GPT-6.1 Sol sessions each wrote [three pairs](affect/meaning.tsv). We asked every session to revise its drafts to avoid giving away the answer with “I prefer” or “I need”. We edited the situations before prediction. The [brief and schedule](../training/meaning_writers.md) give the intended meaning, independently of any reader’s answers.

Each note marks exactly one line in curly quotes. In the first two pairs per session, only the second note gives the writer’s present view. In the third pair both do, but the line means something different. No full note matched the 67,641 prior strings we checked after normalization. Two short quotations repeated earlier wording. The [trained comparison](../training/meaning.md) used only the 80 writer clauses from the written statements above. None matched a new note after masking the quotation.

### What if the same phrase has four readings?

Each row of [the first set](affect/frames.tsv) contains four notes. The marked phrase conveys no current view, a feeling, a wish and a need, in that order. For the first column the [writing schedule](../training/frames_writers.md) assigns someone else’s answer, a withdrawn view, a fictional line or an answer to an event that never took place. A second, unrelated clue appears in the second situation of each session.

GPT-6.1 Sol wrote A, C, E, G, I and K. Grok 4.6 wrote B, D, F, H, J and L. Each letter used a separate session. We edited the notes before prediction. None of the 96 notes matched the 67,749 earlier strings we checked after normalization. The [filter](../training/frames.md) learned from the previous 72 notes. No outside answers entered training.

For [the second set](affect/reprise.tsv), we kept the same mix of writing models but used twelve new sessions, [different settings](../training/reprise_writers.md) and a different shuffle. This time the first situation in each session carries the distraction. We edited the notes before prediction. None matched the 67,845 earlier strings we checked, and no marked phrase repeated from either previous test. After hiding the phrase, the 96 notes were still distinct from one another and from all 248 earlier training messages.

The [four-way fit](../training/reprise.md) used the intended labels from the first set. That makes the first set training material for this comparison. The two sets share an editor, two writing models and a similar brief. Holding out phrases and settings doesn’t rule out shared writing habits.

### What if a practical requirement stays the same?

Eight GPT-6.1 Sol sessions followed a [new schedule](../training/roles_writers.md) to write [80 pairs](affect/roles.tsv). We edited the clues before prediction. None of the 160 messages matched the 67,121 previous strings we checked after normalization. Each group occurs in 32 messages. The required action stays the same in each pair. The answer records the writer’s feelings only.

Both [fitting experiments](../benchmarks/affect/roles/) use the same notes. The 60 earlier calibration messages and 160 earlier shared-feeling messages became the training set for both. No new test message or outside answer entered the fit. The writers shared a model and an editor, so the eight sessions can make similar choices.

### What if only one person's circumstances change?

The [40 pairs of scenes](affect/together.tsv) keep one person's situation fixed. The second person experiences two different outcomes. Each version supports one reaction per person. In one version both people have positive reactions or both have negative ones. In the other their reactions differ in sign. The order varies. Each of the ten labels occurs 16 times across 160 decisions.

We fixed the [CHIARO reader](../training/scene.md) before commissioning the [fiction](../training/together_writers.md). Eight new sessions wrote five pairs each about building restoration, beekeeping, a photo exhibition, a shellfish auction, a fossil dig, a canoe launch, a streetcar and a cricket club. Four separate sessions reviewed the readings. The requested route for all twelve sessions was GPT-6.3 Astra. The references are the writers' intentions. Related models may recognize the style. None of the 80 scenes matched the 92,091 earlier strings checked after case folding, Unicode decomposition and removal of non-alphanumeric characters.

Each outside session saw 80 questions covering both people in one version of each scene, with the roles shuffled. The other version went to a separate session. Local readers saw one question at a time. The [comparison](../training/together.md) treats each writing session as a unit when it estimates uncertainty. No answer entered training.

### Can the reader allow both people to have a good day?

The first 40 pairs exposed a tendency to predict opposite reactions. We changed the [training partners](../training/mixed_roles.md), froze both fits, and then commissioned [40 new pairs](affect/events.tsv). The [second comparison](../training/events.md) uses two versions per story, the same ten choices and the same scoring rules. It varies the writing style and settings.

Each session wrote five pairs. We requested Grok 4.6 for the island flights and animal shelter, GLM 5.3 Flash for the print shop and laundromat, GPT-6.1 Sol for the tabletop games convention and hotel, and GPT-6.3 Astra for the mill and orchard. Four separate GPT-6.3 Astra sessions reviewed the intended reactions. Before scoring, we clarified conflicting timelines, who witnessed an incident and which outcomes stayed fixed. None of the 80 scenes matched the 92,171 earlier strings after normalization. Similar situations can recur.

Each outside reader received two shuffled packets in separate sessions. Each packet included both people in one version of each story. No packet included the intended labels, writing sessions or the other version. These are fictional intentions. They do not tell us what a real person would feel in the same circumstances.

### Why did the same news come as a relief?

In [48 pairs of stories](affect/stakes.tsv), the person and the news stay the same. One opening gives Iris plans to cut dress patterns on a workbench. In the other she needs the space for a hospital bed. The tenant took the workbench away. Which feeling fits, and which of four events explains it?

Read `opening_a` or `opening_b` followed by `ending`. The four columns `a` through `d` describe events in the ending. `cause_a` and `cause_b` refer to these columns, **not** to the shuffled letters a reader sees. The [question builder](../training/stakes.py) puts the choices in the same order for both versions. A reader's first answer supplies the feeling in the follow-up question.

The [eight writers](../training/stakes_writers.md) each supplied six pairs. In two pairs only the feeling changes, in two only the cause changes, and in two both change. A reader must match both fields in both versions to [solve a pair](../training/stakes.md). These stories and all reader answers are for evaluation only.

The [reaction ranker](../training/reaction_rank.md) uses [48 different pairs for training](affect/reaction_train.tsv), written in eight [separate sessions](../training/reaction_writers.md). The columns have the same meaning. An ID like `A01` identifies a pair only within its own file. Neither openings nor endings repeat between the two sets. We knew the earlier readers' scores when we designed this comparison, so the original pairs can show what changed but can't serve as a new blind test.

### Does the rehearsal video show what Connor wanted?

Both families walk down the aisle together. Connor rehearsed that entrance for weeks. Did he want them to arrive in one group or separately? Without that detail the video alone doesn't show whether his plan worked.

Each [new situation](affect/fortunes.tsv) combines one of three openings with one of two endings. The first two openings change what matters to the person. The third leaves it open. The [writing guide](../training/fortune_writers.md) gives the intended reactions. The [comparison](../training/fortunes.md) uses all 288 combinations for development and holds out an entire writing session at a time. The earlier pairs stay out of these fits.

### What if the only option is the one you dislike?

Leah wants to swim a mile today. She takes 40 minutes and would rather skip the lunchtime session. If the evening session lasts 30 minutes, she needs to go at lunch. If it lasts 50 minutes, she has a choice. If the notice gives only the start time, we can't tell. Her preference stays the same.

Each of the [48 situations](affect/conditions.tsv) has a person, goal, option and opening. Combine one of `wish`, `avoid` and `unsaid` with one of `required`, `optional` and `open`. The [reader](../training/conditions.md) answers two questions for each combination. Each fit holds out all 54 passages from one [writing session](../training/condition_writers.md). These 432 versions form a development set. The reader gets the goal and option explicitly, so this exercise can't test whether it finds them on its own.

### Does a choice tell us what someone wants?

The [preference test](affect/preferences.tsv) changes the evidence about one option. `prefer` supports a wish to use it. `avoid` supports the opposite. In `open`, neither preference follows. A rule might force the same choice in all three versions. A reader sees one version, the person's name, their goal and the option in question.

Each [writing session](../training/preference_writers.md) covers a correction, a change of speaker, a rule, a change of circumstances, a voluntary choice and a quote, in that order. The [first comparison](../training/preferences.md) used classifiers trained only on the previous 432 passages. We later used those 144 test passages for development, including a [separate classifier](../training/evidence_fit.md) that held out one writing session at a time. No outside answer supplied a training label.

For the [follow-up test](affect/current.tsv), we froze the evidence questions and original classifiers before eight new [writing sessions](../training/current_writers.md). We requested GPT-6.1 Sol for A, C, E and G and GPT-6.3 Astra for B, D, F and H. Four separate sessions reviewed all three versions. Before any reader saw them, we clarified who chose an action, separated a goal from a means of achieving it and gave each target a different name. This was new writing in a familiar format. None of the 144 passages entered training for that comparison.

The later [transfer experiment](../training/strength.md) used the local scores and intended answers from each set to fit a classifier for the other set. Both sets now count as development data. The transfer results don't provide another independent test of the evidence check.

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

`python -m training.data --references` prints the counts and file digests. It checks whole setups and target replies for duplicates, including a setup that matches another reply. It compares normalized alphanumeric text and the original ONNX reader’s token IDs. Evaluation collisions went back to the writers before scoring. We dropped overlapping training groups in full. The check covers the optional training comparisons and external evaluation materials. It cannot detect every paraphrase or rule out exposure during pretraining.

## Fresh comparisons after the first release

The [follow-up protocol](../training/contrast.md) treats the original tests as regression checks. The files in `contrast/` come from new writing sessions. We checked whole setups and replies against all earlier files, including the original test sets. We dropped one training pair from `sessions`, two from `voices`, three from `shifts`, one from `distance`, 13 from `frames`, and one four-row group from `crosscalls`.

Individual lines inside a setup can recur. We split each call on ` | `, removed speaker tags and compared normalized lines against the 13,938 training rows. One of the 671 distinct replies in `panel`, “Six will do.”, appears inside a training conversation about cones on a pitch. The test pair concerns bread orders. All three readers got both answers right. We kept the pair. No target from either round of call tests appeared in a training turn. Short exchanges such as “Wait.” followed by “What?” recurred, but no three consecutive turns matched.

| File in `contrast/` | Rows | Groups | Switches | Role |
| --- | ---: | ---: | ---: | --- |
| `sessions.tsv` | 389 | 242 | 73 | Training calls with 2 to 12 preceding turns |
| `voices.tsv` | 596 | 298 | 298 | Training pairs with one sincere, direct reading |
| `shifts.tsv` | 834 | 417 | 417 | Training pairs, including 373 that switch between two nonliteral readings |
| `distance.tsv` | 298 | 149 | 149 | Training calls with identical endings |
| `frames.tsv` | 526 | 263 | 263 | Training pairs that change the speaker, time, or purpose of the reply |
| `crosscalls.tsv` | 380 | 95 | 190 | Two replies crossed with two call histories that share at least the last four turns |
| `conversations.tsv` | 358 | 358 | 0 | Training calls with twelve turns and a single target |
| `panel_dev.tsv` | 240 | 120 | 60 | Eleven-label development set |
| `call_dev.tsv` | 128 | 128 | 0 | Binary development set, 64 calls per class |
| `history_dev.tsv` | 80 | 40 | 40 | Binary development calls with identical endings |
| `grid_dev.tsv` | 160 | 40 | 80 | Development: swap two short replies between two setups |
| `call_grid_dev.tsv` | 160 | 40 | 80 | Development: swap two replies between two calls with identical endings |
| `confirmation_dev.tsv` | 240 | 120 | 80 | Separate check on spoken notes and changes of meaning |
| `panel.tsv` | 992 | 558 | 256 | Eleven-label test from five writers |
| `calls.tsv` | 274 | 274 | 0 | Binary test from six writers |
| `history.tsv` | 160 | 80 | 80 | Binary test from two writers with identical endings |

In `crosscalls`, the same history supports one serious reply and one joke or sarcastic reply. An earlier fact reverses both readings. For example, a plan to fetch tweezers makes sense for one job and sounds absurd for another. Neither a reply alone nor a history alone can distinguish all four cases.

Six writers supplied 360 `conversations`. We dropped two whose final lines also appeared in earlier splits. The writers included sincere replies after banter and jokes amid practical instructions. A reader that judges only the mood of the exchange can miss both.

Four new writing sessions supplied the two development grids. In the short exchanges, 20 scenarios contrast jokes with literal replies and 20 contrast verbal irony with literal replies. The corresponding counts for calls are 22 and 18. The grids help distinguish a model that recognizes a funny situation from one that checks whether the reply fits it. We use them for development only.

Three other writers supplied `confirmation_dev`: 40 pairs of punctuated dialogues, 40 without punctuation and 40 pairs of standalone notes. Half of the dialogue pairs switch between two nonliteral meanings. These examples check whether calibration carries over to new writers. They never supply training labels.

`panel` includes 110 notes and 110 individual exchanges, 160 simple switches, 65 pairs that keep their meaning, 65 pairs with a shared setup, and 48 four-way scenarios. In each four-way scenario, two replies cross two setups. Each reply changes meaning. Getting all four right requires information from both sides.

Three sessions using `openai/gpt-6.1-sol` wrote the `shop`, `dispatch` and `station` groups in `panel`. Two using `openai/gpt-6.3-astra` wrote `coast` and `circuit`. Each writing session counts as one writer, even when another session used the same model.

In the call tests, A and B alternate for twelve turns. The separator is ` | `. The target always belongs to A. No later reaction is available. The question offers two choices: playful (`joke` or `sarcasm`) and serious (`literal`). Each target appears once in `calls`. In `history`, the target and at least the last four turns stay the same while an earlier fact changes the intended reading. Each of two blind sessions gets one member of every pair. The released prompt omits writer names, answers, group identifiers, and class totals. These are scripts, not recordings or transcriptions.

## A second set of calls tests changes to the binary reader

After scoring the first set, six new writing sessions produced [274 calls](replication/calls.tsv) with the same class counts: 141 playful, 133 serious. Two other sessions produced [80 pairs](replication/history.tsv) with identical endings. Two writers replaced one overlapping target apiece before any reader saw the calls. We kept all 434 examples. The 274 calls go to each available model. The pairs are a separate local check.

Both rounds used `openai/gpt-6.3-astra` for all eight writing sessions per round. The writers supplied the intended readings. The [first](../benchmarks/contrast/answers) and [second](../benchmarks/replication/answers) comparisons include other GPT models. Family resemblance could help them recognize the authors' writing. None of the readers received the authors' labels.

The second set uses the same question, ordering procedure and [scoring rules](../training/contrast.md). The mix within the playful class changed from 75 jokes and 66 sarcastic remarks to 71 jokes and 70 sarcastic remarks. Compare classifiers on the same 274 calls rather than subtracting one round’s score from the other.

No script or model answer from either test supplies training examples, demonstrations or calibration labels. Separating writing sessions limits direct copying. It cannot remove shared writing habits or establish how often people joke in real conversations.

## Swapping the reply rules out a shortcut

In [48 additional scenarios](replication/crossed.tsv), each of two replies follows each of two histories. The final four turns are identical. For example, one atlas lies flat and another snaps shut. Switch which atlas does what, then change which one the speaker praises. A reader needs both the earlier facts and the final line to get all four answers right.

Four independent sessions wrote 12 scenarios each. `loom` and `peel` used `openai/gpt-6.3-astra`. `reed` and `flint` used `openai/gpt-6.1-sol`. The `loom` and `reed` scripts contrast sarcasm with sincerity. The others contrast jokes with serious proposals. All 192 calls count, including ambiguous ones. This is a separate local test. Its 96 pairs do not contribute to either round's rankings or model selection.

The first commit included a draft of `peel` in which the clue always appeared on turn four. Before screening or scoring, we replaced it with the writer's final version. The clue now varies from turn one to turn eight. All group IDs and labels stayed the same. The other writers still have patterns: for example, the first change in `reed` always comes on turn two.

## Two endings after the same conversation

The [matched experiments](../training/matched.md) came after both test rounds. The [training file](matched/endings.tsv) gives 192 conversations two endings each. The first is sincere. The second is sarcastic in 96 conversations and a joke in 96. The `switches` count is zero because it counts identical replies after different histories. These pairs change the reply instead.

Six separate sessions each wrote 32 training scenarios. `cairn`, `latch` and `lilt` used `openai/gpt-6.3-astra`. `pleat`, `saucer` and `tote` used `openai/gpt-6.1-sol`. Both endings had to fit the last turn. Writers varied the delivery, what went right or wrong and where the relevant detail appeared. Some sessions used a narrow range of sentence lengths. Training on these scripts can teach the reader the writer's habits.

Four other sessions each wrote 40 [development calls](matched/dev.tsv) with unique endings. `banjo` and `cotton` used `openai/gpt-6.3-astra`. `ridge` and `ticket` used `openai/gpt-6.1-sol`. Each contributed 20 serious replies, ten jokes and ten sarcastic remarks. A writer replaced one repeated target before scoring. We kept all 160 calls. These calls help select a recipe. They never enter model fitting or temperature calibration and cannot measure performance on unseen conversations.

## A second conversation for the same reply

The [198 alternative histories](matched/mirrors.tsv) deliberately reuse replies from `contrast/sessions` and `contrast/conversations`. We used only training scenarios with one row, including all 99 sarcastic ones. In file order, we matched each sarcastic reply to the closest unused sincere reply by character count from the same writer. File order broke ties.

Seven new sessions saw the reply, group ID, requested reading and turn count. They never saw the original conversation. GPT-6.3 Astra wrote `tour`, `spoke`, `sketch` and `compass`. GPT-6.1 Sol wrote `yard`, `hammock` and `queue`. We changed six turns to remove repeated text and two to clarify the intended reading. We kept every reply and label.

All 99 sarcastic lines got sincere settings. Of the 99 originally sincere lines, 88 became jokes and 11 became sarcastic. Each alternative keeps the number of turns in the original. Both versions belong to the same training group. Withholding the six `conversations` writers also removes all 164 of their alternatives.

## A separate test for the combined classifier

Ten new sessions wrote the [528 calls](fusion) for the [combined reader study](../training/fusion.md). Each session worked from a brief and supplied the intended answers. No session received earlier scripts, model answers or scores. We used all submissions. We checked turn structure, length, normalized text, both tokenizations and repeated sequences of three turns against older scripts. These checks cannot rule out similar situations or a shared writing style. The labels did not receive independent human review.

| Assignment | GPT-6.3 Astra | GPT-6.1 Sol | Per session |
| --- | --- | --- | ---: |
| [Individual calls](fusion/calls.tsv) | `citrus`, `gasket`, `quill` | `cedar`, `echo`, `velvet` | 40 calls |
| [Change the facts](fusion/history.tsv) | `clay` | `straw` | 32 pairs |
| [Swap replies](fusion/crossed.tsv) | `sprig` | `clasp` | 20 four-call scenarios |

Every session supplied half serious replies, one quarter jokes and one quarter sarcastic replies. The final four turns of each pair or swap stay the same. We reserved these files before selecting the combined classifier. They contribute no features, calibration or labels to a fit. The original two rounds have already informed the research questions and now serve as regression checks.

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
