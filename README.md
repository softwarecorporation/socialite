# Socialite

**“I have an early train.”** Is that travel information or a polite way to turn down another drink?

| What came before the reply | Socialite’s reading |
| --- | --- |
| What time are you travelling tomorrow? | `literal` |
| Are you staying for another round? | `indirect` |

Socialite reads English conversations and notes on your machine. One Qwen3.5 model with **9B parameters** and **4-bit weights** runs offline after a **[5.97 GB download](#read-an-exchange-locally)**.

| Ask | Use | Inspect the answers |
| --- | --- | --- |
| Who feels, wants or needs what? | `signals` | [Read the evidence](https://socialite.tsc.hk/#signals) and [compare the readers](https://socialite.tsc.hk/#exchanges) |
| What does one marked phrase mean to the writer? | `training.reprise` | [Compare four meanings of the same words](https://socialite.tsc.hk/#reprise) |
| Would they choose to do it? | `preference` | [See who picked the price tags](https://socialite.tsc.hk/#choice) |
| Do they want it or do they need it? | `training.conditions` | [Change the constraint, keep the wish](https://socialite.tsc.hk/#requirements) |
| Why did that news matter to this person? | `training.stakes` | [Change the opening, keep the ending](https://socialite.tsc.hk/#stakes) |
| Can a story convey pride without saying “proud”? | `training.masked` | [Compare twelve feelings with two specialists](https://socialite.tsc.hk/#hidden-feelings) |
| Can the writer feel two things at once? | `writer --multiple` | [Move the nerves from the director to the writer](https://socialite.tsc.hk/#voices) |
| Does the writer share someone else’s joy? | `training.sharing` | [Add three words to a bookbinder’s note](https://socialite.tsc.hk/#sharing) |
| Which reaction belongs to the writer? | `writer` | [Swap two people's reactions](https://socialite.tsc.hk/#writer) |
| Which feelings come across in a comment? | `emotions` | [Compare 28 labels and try the eight-choice test](https://socialite.tsc.hk/#emotions) |
| Is the last remark playful or serious? | `call` | [Read the calls](https://socialite.tsc.hk/#calls) |
| What does the speaker mean? | `read` | [Compare eleven possible readings](https://socialite.tsc.hk/#intent) |

[Reproduce the experiments](training/README.md) · [References and licenses](references.MD)

## What does “The kettle” mean?

On a ferry with a broken stove, the kettle is the only way to make tea. When both work, the writer picks the kettle because they can bring it to the table. [Keep the words and change the situation](https://socialite.tsc.hk/#quotation).

On [36 pairs of notes](benchmarks/affect/meaning/), the direct question got both readings right in 14 pairs. Splitting the question into “Whose view is it?” and “What does it mean?” got only 10. Training the first decision on [80 earlier statements](benchmarks/affect/stance/) raised the count to **26 pairs**. All ten outside readers solved 36. The trained reader made six false attributions and missed four current views. It got the kind right whenever it recognized a current view.

After [setup](#read-an-exchange-locally), try the two untrained questions on one marked line. They return forced choices, not evidence for taking action.

```sh
printf '%s\n' 'Stove or kettle for tea in the ferry canteen? “The kettle.” Both are working. I like being able to carry the kettle over to our table.' | python -m training.meaning try
# {"quote": "The kettle.", "direct": "wish", "split": "wish", "forced_choice": true}
```

## When does “the sleeper carriage” become a need?

Mum suggested it. I’m excited about it. I’d choose it for the view. We can’t reach the wedding on time without it. Those are four different readings of [the same phrase](data/affect/frames.tsv). The reader saw just one note at a time.

We trained a filter on the 72 notes above. It stopped all 24 false attributions in [24 new situations](benchmarks/affect/frames/) but rejected 29 genuine views. It got all four readings right in **7 situations**, compared with eight for the direct question and 23 or 24 for the three outside readers.

## What changes when the reader learns all four meanings together?

We turned those 96 notes into training data. One local 9B decoder reads each note with the phrase hidden and visible. A linear classifier then chooses among four answers. Here is what it returned for [four new notes about a library](data/affect/reprise.tsv#L11), one at a time.

| What the writer says about “the old date stamp” | Reading |
| --- | --- |
| Scratch that. I’d keep the lending records instead. | `none` |
| It’s making me cry into my sleeve. Mum used it every morning for thirty years. | `feeling` |
| They offered me a bookend. I’ll take the stamp for Mum’s sake. | `wish` |
| Without it I can’t make a comparison print. | `need` |

On the [same 96 fresh notes](benchmarks/affect/reprise/), the new reader got **93 right**, the two-stage filter 77 and the direct question 84. It solved 21 of 24 whole situations. GPT-6.2 Astra, Claude Opus 5.5 and GLM 5.3 each solved 24. The new reader made one unsupported claim and twice mistook a wish or need for a feeling. The improvement missed our statistical criteria.

[Try it locally](training/README.md#train-the-four-answers-together). These are forced choices on marked phrases in fiction. The reader doesn’t find the phrases itself. It doesn’t change `signals`, store a memory or authorize an action.

## Would Celia still need the machine if the courier came later?

Celia wants to use a folding machine. Folding by hand takes thirty minutes. If the courier arrives in twelve minutes, the machine is essential. If he arrives in forty, she can choose. Her wish stays the same.

On [432 versions of 48 situations](benchmarks/affect/conditions/), training raised the number of correct preference decisions from 336 to 424. It also raised the number of false claims that something was essential from seven to 39. **We kept that fit out of `signals`.** These questions give the reader a person, goal and option up front.

## Who chose the handwritten price tags?

Sefra can write the prices on her mugs or use preprinted tags. When she takes the pen and gives her partner the printed tags, Socialite reads a preference. When her partner assigns her to write the prices, it returns `unclear`.

On the [first test](benchmarks/affect/preferences/), the trained reader guessed 22 preferences in 48 passages that left the choice open. We split the question in two. Does the passage give evidence of a current preference? If so, which way does the person lean?

On [48 fresh situations](benchmarks/affect/current/), the evidence check got the wish, the reluctance and the open question right in **38 of 48**. The trained reader solved 26 and asking directly solved six. The check guessed six times instead of 40. Outside readers solved 44 to 48.

After [setup](#read-an-exchange-locally), pass a JSON object to `preference` on standard input. For example, did Mina want the early shift?

```sh
python -m socialite.context preference <<'JSON'
{
  "passage": "They put Mina on the morning crew without asking.",
  "person": "Mina",
  "goal": "help at the fair",
  "option": "work the morning shift"
}
JSON
```

Socialite returns `{"preference": "unclear"}`. Change the passage to “Mina asked for the morning shift because afternoons are for fencing practice.” The answer changes to `prefer`.

The [experimental check](training/README.md#try-an-example-without-saving-the-passage) uses the same 9B model six times per passage, needs no extra weights and saves nothing. A preference doesn't establish a need or grant permission to act.

## Is an empty room good news?

The previous tenant took his workbench. Iris had planned to cut dress patterns on it. Now change one fact: Iris needs the space for her father's hospital bed tonight. The local model knew the bench mattered in both versions, but it picked **relief both times**.

On [48 new pairs like this](benchmarks/affect/stakes/), the local 9B got the feeling and its cause right in both versions of **24 pairs**. The outside readers solved 43 to 48. Asking about the event first got 28, the same as asking 48 questions per story.

On a second look at the same stories, the model solved **33 pairs** with names and descriptions of feelings and 35 with descriptions alone. [Training on 96 different stories](benchmarks/affect/stakes/#a-trained-reader-tied-the-simpler-list) also got 35. It took 13 questions per story and still changed a feeling twice when it should have stayed the same. We kept `signals` unchanged.

[Compare the answers](https://socialite.tsc.hk/#stakes) or [replay them on CPU](training/README.md#change-the-opening-and-keep-the-ending). The later experiments measure progress on familiar writing.

On [193 matched EmoBench questions](benchmarks/affect/emobench/), the local reader got 22.02% of first attempts right across four answer orders. The archived GPT-4 run got 59.97%. Restricting the local answer to one of the listed letters raised its score to 34.46%, mostly by making more answers readable.

## Can a story convey pride without saying “proud”?

Writers described an event in response to an emotion prompt. With emotion words masked, the same 9B model recovered **566 of 857 prompts after training**, up from 367. It still confused pride with joy 20 times.

| Reader | Right of 857 | Macro F1 out of 100 |
| --- | ---: | ---: |
| Simpler 9B classifier, internal state only | 579 | 65.60 |
| Socialite, selected before the test | 566 | 63.86 |
| BamNLP DeBERTa-v3 | 529 | 59.78 |
| BamNLP XLM-R | 486 | 54.44 |
| 9B question alone | 367 | 41.27 |

Macro F1 gives each of twelve choices equal weight. The [adjusted intervals](benchmarks/affect/masked/) support a lead over XLM-R. They leave the difference with DeBERTa-v3 unresolved. The simpler classifier did well enough that we can't credit the extra event ratings for the improvement.

On 360 of these accounts with seven choices shared by the earlier readers, the selected classifier matched 246 prompts. The packaged `writer` got 210 and Pipecat Tone got 100. We used these accounts only for aggregate research. We publish the [training recipe](training/README.md#compare-twelve-feelings-on-masked-accounts) and [counts](benchmarks/affect/masked/comparison.json), without the stories or weights.

## Who’s nervous about the crossing?

| Message | `writer --multiple` |
| --- | --- |
| I’m proud of the boat we restored. My brother is nervous about the crossing. | `joy` |
| I’m proud of the boat we restored. I’m nervous about the crossing. | `fear`, `joy` |
| My brother is proud of the boat we restored. I wrote down the departure time. | `[]` |

After [setup](#read-an-exchange-locally), try the second message:

```sh
python -m socialite.context writer --multiple "I’m proud of the boat we restored. I’m nervous about the crossing."
```

The experimental command checks the writer’s **current** feelings. It asks about anger, fear, joy, sadness and surprise twice each, reversing the order of yes and no. Pride counts toward joy. An empty list means the reader found no match among these five groups. It doesn't mean the person feels nothing.

On [80 new fictional pairs](benchmarks/affect/voices/), asking about the writer raised macro F1 from **71.45 to 88.27** compared with `emotions --broad`. It got every label right in both messages of **48 pairs**, up from 10. All eleven outside readers solved more pairs, from 62 to 80. [Check each answer](https://socialite.tsc.hk/#voices), including the mistakes.

On [80 different pairs](benchmarks/affect/sharing/), we asked who felt it: the writer, someone else, both or neither. After setting cutoffs on 60 separate messages, four choices solved **53 pairs**, compared with 42 for `writer --multiple` and eight for `emotions --broad`. Seven outside readers solved all 80. The four-choice rule missed 15 fewer feelings than `writer --multiple` but added one more unsupported label. The adjusted interval included a tie, so the command still asks yes or no.

**Omar is nervous about going live. Is the person holding the spare microphone nervous too?** We named one feeling and changed the two people’s reactions independently. Across [40 stories with four versions each](benchmarks/affect/holder/), the four-choice rule with cutoffs solved 38 whole stories. Fitting both questions together solved 32. The original classifier solved four. [All three outside readers](https://socialite.tsc.hk/#holder) solved 40. This narrower test gives readers the feeling to look for.

**“I’m nervous about taking my first order.”** A waiter reads it off a cue card, then says it to the director between takes. The same four-choice rule called the waiter nervous both times. In [40 new stories with identical quotations](benchmarks/affect/quoted/), it solved **22**. Yes or no solved 23, the fitted combination solved 29 and [each outside reader](https://socialite.tsc.hk/#quoted) solved all 40. The earlier 38 didn’t hold up.

**“I could dance all the way home.”** An observatory volunteer texts that to a partner. A new fit recognized the volunteer’s joy until another person in the story smiled. Trained on the previous two tests, it made no false claims in [40 fresh stories](benchmarks/affect/stance/) but missed 30 of 80 genuine reactions. It solved 19 whole stories. Adding the two question scores without training solved 22, and each outside reader solved 40.

**The organ pipes need a night to warm up. Does the writer wish they could play now?** On [80 new pairs with a fixed requirement](benchmarks/affect/roles/), combining both questions got every feeling right in **62 pairs**. `writer --multiple` got 58, the original classifier seven and [the outside readers](https://socialite.tsc.hk/#practical-notes) 79 or 80. The combination took twice as many readings as the command and missed one more shared change. Its lead over the command was inconclusive. This test scores feelings, not whether the model found the requirement.

Using [the model’s internal response](benchmarks/affect/roles/#reading-inside-the-model-recovered-five-more-pairs) raised the count to **67 pairs on the same notes**. Averaging two readings did as well as subtracting them. Neither method has earned a place in the command.

**The gain from `writer --multiple` didn’t carry over to human comments.** On [256 English BRIGHTER comments](benchmarks/affect/voices/#the-writer-question-missed-more-feelings-in-human-comments), the writer question added 84 fewer labels the raters hadn’t picked but missed 79 more that they had. It scored 45.45, compared with 52.09 for `emotions --broad`, 55.54 for Socialite’s combined scores and 57.49 for VvG-1’s combined scores. Keep the two tasks separate: people can recognize fear in a story without the writer saying they feel it now.

We then asked [what the speaker might have felt](benchmarks/affect/voices/#asking-what-the-speaker-might-have-felt-recovered-more-fear). The score rose to **56.71** on the same comments. On [384 different comments](https://socialite.tsc.hk/#speaker-comments), the new question scored **61.08**. The strongest classifier settings were Socialite’s mean at 60.60 and VvG-1’s maximum at 60.32. Neither gap established a lead. The question took ten readings per comment instead of one.

## Who laughed when the lift lurched?

| Message | `writer` | Question alone |
| --- | --- | --- |
| Mona laughed when the lift lurched. I was terrified. | fear | fear |
| Mona was terrified when the lift lurched. I laughed. | amusement | amusement |
| Jo was furious about the leak. I just wrote down the meter reading. | neutral | neutral |
| I keep setting two places at breakfast. The second chair has been empty since May. | sadness | sadness |

After [setup](#read-an-exchange-locally), try one message. The command returns `choice` from the trained classifier and `question_choice` from the same decoder pass before correction. Both must choose **one of eight labels**, including neutral. The correction adds 32,840 parameters in a 266,908-byte file. Neither answer goes into memory.

```sh
python -m socialite.context writer "Mona laughed when the lift lurched. I was terrified."
```

On [256 new fictional messages](benchmarks/affect/focus/), `writer` got **242** right. The original classifier got 142, the strongest of seven specialist models got 177 after calibration, and six outside readers got 254 to 256. Asking the question alone got **247**. Training fixed four answers and spoiled nine. [Check all 64 pairs](https://socialite.tsc.hk/#writer) where the writer and another person traded reactions.

**Use caution with everyday comments.** On the [same 2,346 human comments](benchmarks/affect/focus/#the-original-classifier-did-better-on-human-comments), the original classifier got 85.29% right and `writer` got 58.78%. Mean recall was much closer, 68.10% and 67.18%. The new reader named an emotion in 746 of 1,606 comments that raters marked neutral. The original did that 100 times.

The result reversed on [336 accounts with emotion words hidden](benchmarks/affect/focus/#when-the-feeling-was-hidden-the-average-fell-behind). The trained reader matched the writer’s label **190 times**, the question alone 186 and the original 102. The correction recognized 16 more surprises but missed 16 more instances of anger. A four-answer lead doesn’t establish that training helped overall.

Now try “Ari is pleased the lab moved upstairs. I want the bench by the window, but I need a lift to reach it.” The correction chose `joy`, though the writer only describes Ari as pleased. The question alone chose `neutral`. Use `signals` for this kind of note. It gave the feeling to Ari and quoted the writer's preference and access requirement separately.

## Does “Just what I was hoping for” sound happy?

A volunteer hears about a cancellation. She might get the afternoon off or have to cover a second shift. We tested how much the situation matters on [300 indirect remarks from CEI](https://socialite.tsc.hk/#speaker). The local 9B model matched **79** reference answers with the full question, **62** with the words alone and **53** with the situation alone. It picked anger 138 times. The answer key listed anger only 52 times.

The seven [archived readers](benchmarks/affect/cei/) got 64 to 89 right. None of their gaps to the local model was conclusive. In 94 situations even the three raters gave three different answers. Training a classifier to predict their votes reduced the error in the mix of answers on 41 held-out situations, but training on the final label alone came close. This experiment doesn't change `writer` or `signals`.

## What does the driver want to change?

“I dread the overnight route. I'd rather drive the coast, but I need my licence renewed before I can switch.”

| Words in the note | What `signals` returned | How Socialite classified the evidence |
| --- | --- | --- |
| I dread the overnight route | Feeling: dread of the overnight route | Stated |
| I'd rather drive the coast | Want: to drive the coast | Implied |
| I need my licence renewed | Need: a renewed licence | Stated |

Socialite found all three, but “I'd rather” states the preference directly. The [emotion classifier](#can-a-comment-express-more-than-one-feeling) returns just `fear` for this note. It doesn't try to identify the driver's goal or what stands in the way.

```sh
python -m socialite.context signals "I dread the overnight route. I'd rather drive the coast, but I need my licence renewed before I can switch."
```

## Who needs a hand with the printing press?

[![Socialite attributes the excitement to Mirela, the need for help to Angus and the wish to print the first bookmark to the speaker](benchmarks/signals/press.png)](https://socialite.tsc.hk/#signals)

Mirela is thrilled about the new press. Angus needs help moving it. The writer wants to print the first bookmark. `signals` keeps the three people separate and quotes the words behind each reading.

After [setup](#read-an-exchange-locally), try the example locally:

```sh
python -m socialite.context signals "Mirela is thrilled about the library's new printing press. Angus needs help moving it, and I want to print the first bookmark."
```

When an overdue boat finally comes into view, the narrator lets out a breath and feels their shoulders drop. Socialite reads that as `implied` relief. Compare the tugboat passage under **Several people**. The narrator says “I'm anxious about the overlap.” Socialite recognizes the anxiety but calls it `implied` even though the narrator `stated` it.

On [80 new fictional passages](data/signals/test.tsv), Socialite matched every label and cue on **49**, including **19 of 25** with several signals. It solved both versions of just **1 of 12** context pairs. It mistook all four acted lines for the speakers’ own feelings. Check the quotes before trusting an interpretation. [Browse the mistakes](https://socialite.tsc.hk/#signals) or [repeat the test](training/signals.md).

We kept the single reading. On 34 separate development passages, it got 27 right. [Requiring agreement](training/signal_followup.md) got at most 20. [Checking each quote again](training/quotes.md) got 18.

## Is it a wish or a requirement?

“The chest waders.” The speaker would like them for a portrait. When the water is waist-deep and the safety rules forbid ordinary boots, the same words express a need. A revised reader got both right. It checked whether each claim still applied and whether the speaker said it outright.

On [160 new exchanges](benchmarks/affect/passages/), the revision matched **100**, up from **82** for `signals`. It solved both versions of 14 of 40 pairs, up from 11. Seven outside readers matched 136 to 154 exchanges. [Compare their answers](https://socialite.tsc.hk/#exchanges).

**Needs were the hardest to recognize.** The revision caught 16 of 31, just one more than the original. It caught 11 more feelings and six more wishes. The seven outside readers caught 24 to 29 needs. [Compare matches and extra predictions](benchmarks/affect/passages/#which-signals-did-each-reader-catch).

**The revision didn’t replace `signals`.** It corrected 18 readings without losing any matches, but the score checks labels and quotes, not the paraphrase. In two exchanges the revision made an unsupported claim sound more certain. For example, when someone read Mum’s message aloud, the revision said the speaker had stated a feeling of joy. The joy was Mum’s. [See the blind review](benchmarks/affect/passages/#fewer-passages-raised-concerns-but-two-errors-sounded-more-certain).

People can also ask for something on someone else's behalf. In [192 turns from human role-play](benchmarks/affect/beneficiaries/), `signals` matched who the negotiator argued for 53 times with the previous turn and 82 times without it. **It missed all 96 cases where the negotiator argued for someone else** when counting both wishes and requirements. Check whom the quote refers to before acting on a reading.

When `signals` couldn’t answer, a [second question about the role](benchmarks/affect/beneficiaries/#a-second-question-filled-the-gaps-but-often-picked-the-wrong-person) got nine of nine fictional exchanges right. On the negotiations it got 31 of 62, no better than always picking the speaker. It can’t supply the missing evidence, so the command still withholds those answers.

We also tried [asking about the speaker and other people separately](training/README.md#check-six-questions-about-the-speaker-and-other-people). Letting the answers influence each other got two more passages right on development examples, but it gave a signal to the wrong person eight times. `signals` did that once.

## Can a comment express more than one feeling?

“I'm delighted we sold out and nervous about tomorrow's orders.” `signals` quotes both “delighted we sold out” and “nervous about tomorrow's orders.” **`emotions` misses both.** None of its 28 scores passes the cutoff for that label, so it returns `[]`. That differs from choosing `neutral`. On the same message, `writer --multiple` picks fear and joy.

```sh
python -m socialite.context signals "I'm delighted we sold out and nervous about tomorrow's orders."
python -m socialite.context emotions "I'm delighted we sold out and nervous about tomorrow's orders."
python -m socialite.context writer --multiple "I'm delighted we sold out and nervous about tomorrow's orders."
```

Now try “Lina is proud of the new bread. I want to try a slice. Jo needs the ingredients list first.” `emotions` returns `pride`. `signals` attributes the pride to Lina, the wish to taste the bread to the writer and the need for a list to Jo. Neither reading establishes consent.

The [14 examples](benchmarks/affect/demonstrations.tsv) and [actual outputs](benchmarks/affect/demonstrations.json) include a climber who answers “A second rope.” Asked what would make the climb nicer, Socialite heard a wish. Asked what the climber couldn’t start without, it abstained. The classifier saw just the reply and picked `neutral` both times. These examples illustrate the two commands. They don’t count toward any benchmark.

The [28-label classifier](training/emotions.md) adds 344,092 trained parameters (1.38 MB) to the same 9B model. On 5,427 GoEmotions comments, **all seven specialists scored higher**. Socialite scored 51.39 macro F1 and Cirimus UltraBERT scored 55.75. We gave each feeling equal weight and chose each reader's cutoffs on validation comments only.

Socialite matched the complete set on [120 of 667 comments with several feelings](benchmarks/affect/#when-a-comment-carries-several-feelings). On BRIGHTER English, the same cutoffs put it second for five broader feelings, at 38.47 versus 39.11. That gap was inconclusive. [Compare the eight readers and their uncertainty intervals](benchmarks/affect/).

Use `emotions --broad` to also report anger, fear, joy, sadness and surprise. The new rule [raised macro F1 from 38.47 to 56.21](benchmarks/affect/#five-new-cutoffs-caught-more-feelings) on the same BRIGHTER test. All seven specialists got the same adjustment. Socialite beat six, but its 0.77-point lead over VvG-1 was inconclusive. It missed 2,571 fewer labels and made 1,756 more false calls. That's why the option is off by default.

```sh
python -m socialite.context emotions --broad "They chose my design. I have to present it tomorrow and my hands won't stop shaking."
```

`broad_emotions` comes from the same 28 scores, with no extra model pass. Several groups can pass at once. A group can pass even when no individual label does. An empty list means none of these five groups passed. It does not imply neutral.

What if fear and nervousness both count? [Combining related scores](benchmarks/affect/#should-nervousness-count-toward-fear) instead of taking the strongest one raised Socialite from 56.21 to **57.58** and removed 385 false labels on balance. VvG-1 scored 57.83 under the same rule. The difference was inconclusive. This was a replay, so the command still uses the strongest score.

## What if the writer only hints at a feeling?

On the [earlier 256 fictional messages](https://socialite.tsc.hk/#eight), the original classifier got 62 of 64 direct statements right and only 21 of 64 indirect clues. It matched 170 messages overall. Pipecat Tone matched 187, the underlying Qwen3.5-9B answered 224 correctly, and the six outside readers scored between 249 and 254. [See the first answers](benchmarks/affect/#one-feeling-from-eight-choices).

We went back to those same messages with `writer`. It got **246 of 256**, including **61 of 64 indirect clues**. The question alone got 243. Neither this [replay](benchmarks/affect/focus/#the-new-reader-caught-61-of-64-indirect-feelings) nor the later role swaps establish a benefit from the trained correction over asking the question directly.

In a [separate experiment](benchmarks/affect/choice-fusion/), we adjusted the scores using 2,312 validation comments. The classifier got 200 messages right after adjustment. Combining its scores with the same decoder’s answer got 212. The adjusted direct question alone got 233. The order changed on human comments, where neutral answers were more common. We kept the original classifier for `emotions`, which can return several feelings or none.

We also [trained a switch between the original classifier and the writer question](benchmarks/affect/focus/#even-a-perfect-switch-missed-six-messages). The switch solved 22 of 64 role swaps. Even with the answer key, choosing between those two answers could score at most 250 of 256 messages. The six outside readers scored 254 to 256.

## What if only one person's situation changes?

Bess looks down from the scaffolding and her knees shake. Hari has found the sign from his grandparents' shop. In one version he grins and traces the family name. In the other, the letters crumble under his thumb. Hari's reaction changes. Bess's doesn't.

On the [CHIARO test](benchmarks/affect/chiaro/), our paired classifier identified both people's reactions in 40 of 100 scenes with ten choices each. Supplying the positive or negative sign of each answer raised that to 43. The best archived reader, Qwen 3.6 Plus, got 59 with the same hint. [Naming the person before answering](training/role_field.md) helped on validation scenes but got only 38 on the test without hints.

We [trained a reader on 800 two-person scenes](training/scene.md) where one person has a positive reaction and the other a negative one. On [40 new pairs](benchmarks/affect/together/), the reader chose opposite reactions in **30 of the 40 scenes where both reactions had the same sign**. It got all four reactions right in four pairs. Direct Qwen got one pair right. Six outside readers got 27 to 40. The difference between the two local readers was inconclusive.

## Was the last remark playful or serious?

On [274 new calls](benchmarks/replication/calls.json), Socialite caught **106 of 141 playful remarks** and recognized **119 of 133 serious ones**. Its balanced accuracy was **82.33%**, above both older CPU readers. It trailed the seven outside models by **11.08 to 17.32 percentage points**, from Claude Haiku 5.5 to GPT-6.2 Astra. We calculate gaps before rounding the scores.

We gave each reader twelve lines of dialogue and one final remark. They saw no later reactions. The score averages the two success rates, giving them equal weight. A reader that always guesses “serious” scores 50%. We test indirect replies like the one about the train separately.

Rank the models by [playful remarks caught](https://socialite.tsc.hk/?test=calls&sort=caught#results) or [serious remarks recognized](https://socialite.tsc.hk/?test=calls&sort=direct#results). Select a model’s name to inspect every disagreement with Socialite.

The two rightmost columns count disagreements on the new calls. Select a score to read those disagreements. The two rounds use different scripts. Compare readers **down a column**, not across rounds. The [score download](https://socialite.tsc.hk/scores.csv) includes the counts and confidence intervals for each kind of remark.

| Reader | First calls, replay | New calls | Only Socialite right | Only other reader right |
| --- | ---: | ---: | ---: | ---: |
| GPT-6.2 Astra | [100.00%](https://socialite.tsc.hk/?test=first-calls&against=gpt-6.2-astra&show=different#call-controls) | [99.65%](https://socialite.tsc.hk/?test=calls&against=gpt-6.2-astra&show=different#call-controls) | 1 | 49 |
| Kimi K3.1 Pro | [99.27%](https://socialite.tsc.hk/?test=first-calls&against=kimi-k3.1-pro&show=different#call-controls) | [99.29%](https://socialite.tsc.hk/?test=calls&against=kimi-k3.1-pro&show=different#call-controls) | 2 | 49 |
| GLM 5.3 | [98.89%](https://socialite.tsc.hk/?test=first-calls&against=glm-5.3&show=different#call-controls) | [98.91%](https://socialite.tsc.hk/?test=calls&against=glm-5.3&show=different#call-controls) | 2 | 48 |
| Claude Opus 5.5 | [99.25%](https://socialite.tsc.hk/?test=first-calls&against=opus-5.5&show=different#call-controls) | [98.58%](https://socialite.tsc.hk/?test=calls&against=opus-5.5&show=different#call-controls) | 4 | 49 |
| MiMo V2.6 Pro | [98.91%](https://socialite.tsc.hk/?test=first-calls&against=mimo-v2.6-pro&show=different#call-controls) | [96.79%](https://socialite.tsc.hk/?test=calls&against=mimo-v2.6-pro&show=different#call-controls) | 8 | 48 |
| GPT-6 Luna | [94.09%](https://socialite.tsc.hk/?test=first-calls&against=gpt-6-luna&show=different#call-controls) | [96.24%](https://socialite.tsc.hk/?test=calls&against=gpt-6-luna&show=different#call-controls) | 6 | 45 |
| Claude Haiku 5.5 | [94.09%](https://socialite.tsc.hk/?test=first-calls&against=haiku-5.5&show=different#call-controls) | [93.40%](https://socialite.tsc.hk/?test=calls&against=haiku-5.5&show=different#call-controls) | 10 | 41 |
| Socialite | **87.06%** | **82.33%** | – | – |
| First 9B reader | [84.43%](https://socialite.tsc.hk/?test=first-calls&against=first-9b%2Ffull&show=different#call-controls) | [81.97%](https://socialite.tsc.hk/?test=calls&against=first-9b%2Ffull&show=different#call-controls) | 23 | 22 |
| Socialite + note | [80.45%](https://socialite.tsc.hk/?test=first-calls&against=grounded%2Ffull&show=different#call-controls) | [77.96%](https://socialite.tsc.hk/?test=calls&against=grounded%2Ffull&show=different#call-controls) | 32 | 20 |
| Socialite v1 | [63.24%](https://socialite.tsc.hk/?test=first-calls&against=reader%2Ffull&show=different#call-controls) | [65.75%](https://socialite.tsc.hk/?test=calls&against=reader%2Ffull&show=different#call-controls) | 75 | 30 |
| Simpler model | [64.47%](https://socialite.tsc.hk/?test=first-calls&against=mean%2Ffull&show=different#call-controls) | [63.27%](https://socialite.tsc.hk/?test=calls&against=mean%2Ffull&show=different#call-controls) | 78 | 26 |
| Gemini 4 Hydrogen | [100.00%](https://socialite.tsc.hk/?test=first-calls&against=gemini-4-hydrogen&show=different#call-controls) | [Later replay](benchmarks/later/#the-second-round-used-different-scripts) | – | – |
| Gemini 4 Neon | [100.00%](https://socialite.tsc.hk/?test=first-calls&against=gemini-4-neon&show=different#call-controls) | Not run | – | – |

In [later sessions on the same public scripts](benchmarks/later/), Gemini 4 Hydrogen got [all 274 second-round calls right](https://socialite.tsc.hk/?test=calls&against=gemini-4-hydrogen&show=different#call-controls). Grok 4.7, Muse Wonder 1.0 and DeepSeek V4.1 Flash scored 99.65%, 98.91% and 96.43% respectively. All twelve outside readers now have first-round results and eleven have second-round results. We keep replays separate because the scripts and answers were already public.

We knew the [first 274 calls](benchmarks/contrast/answers) when we changed the classifier. We set aside [274 different calls](benchmarks/replication/answers) first, and kept the language model and eleven-way classifier fixed. The change corrected 23 answers and spoiled 22 on the new calls. Its advantage over the first 9B reader was 0.35 percentage points (paired 95% interval: −4.38 to +5.21). That’s inconclusive.

The biggest gap was sarcasm. Socialite took 22 of 70 sarcastic lines and 13 of 71 jokes seriously. It also mistook 14 serious remarks for play. All seven outside readers got 39 of these 49 calls right, including the [security light that noticed a branch but missed a person](https://socialite.tsc.hk/?test=calls&call=37&against=gpt-6.2-astra#call-controls). In the other direction, Socialite caught [a joke about good socks](https://socialite.tsc.hk/?test=calls&call=18&against=haiku-5.5#call-controls) that five outside readers missed.

Fixing [all 22 missed sarcastic remarks](training/README.md#measure-the-gap-by-type-of-remark) would bring Socialite to **90.13%**. Matching Claude Haiku 5.5 takes at least 31 corrections with no new mistakes. The [four 9B classifiers](training/README.md#could-picking-a-different-classifier-for-each-call-close-the-gap) missed 19 of the same calls. Even with the answer key, picking the right classifier on every disagreement could fix only 30 mistakes.

Writing a short note about the scene before deciding lowered the score to 77.96%. It also [took longer](benchmarks/replication/timing.json): 1,524 ms per call versus 727 ms on an Apple M5 Pro, comparing the median of five runs with the model loaded. But on a [separate test of 80 pairs](benchmarks/replication/history.json) with identical endings, the model with a note got both answers right in 54 pairs, compared with 44 for Socialite. A reader seeing just the ending can’t solve any pair.

<details>
<summary>See how all 14 readers answered “Pass me the binoculars.”</summary>

In the first round, every reader took the request seriously when the speaker wanted to spot an eagle across a lake. When the speaker wanted to see a moth on their own nose, 11 of 14 caught the joke. Socialite missed it.

[![Two calls with the same request, the turns that changed and each reader’s answer](benchmarks/pair.png)](https://socialite.tsc.hk/?test=first-history&call=93&against=first-9b%2Ffull#call-controls)

</details>

Separate [GPT-6.3 Astra sessions](data/README.md#a-second-set-of-calls-tests-changes-to-the-binary-reader) wrote and labeled the fictional calls. Other GPT models may recognize that writing style. The outside readers saw anonymous batches. Socialite processed one conversation at a time. The readers shared the same words and task, but their [instructions, file access and computing budgets differed](references.MD#which-models-read-the-same-calls). Nobody ran this comparison on private calls.

## Did combining the conversation and the note help?

We [froze one classifier](training/fusion.md) that uses both, then tested it on 528 different calls. **The gain was inconclusive.** No outside model took these tests, so the results below cannot measure the gap to those models. Each column uses different scripts. A pair requires both answers, and a swap requires all four.

| Local reader | [Single calls](benchmarks/fusion/calls.json) | [Same reply, different facts](benchmarks/fusion/history.json) | [Reply swaps](benchmarks/fusion/crossed.json) |
| --- | ---: | ---: | ---: |
| Socialite (default) | 231/240 | 42/64 | 12/40 |
| Note alone | 229/240 | 39/64 | 13/40 |
| Combined | 233/240 | 42/64 | 13/40 |
| First 9B reader | 231/240 | 38/64 | 9/40 |
| Socialite v1 | 158/240 | 17/64 | 0/40 |
| Simpler model | 167/240 | 13/64 | 0/40 |

Combining the readings corrected four single calls and spoiled two (change: +0.83 percentage points, paired 95% interval: −1.25 to +2.92). It solved one more complete swap but missed eight more serious remarks within the swaps. [Inspect the tradeoffs by writer and training run](training/README.md#combine-the-conversation-and-the-note).

When we [replayed both rankings](training/README.md#replay-the-outside-comparisons), the combined reader scored 86.62% and 80.86%, below the default’s 87.06% and 82.33%. We kept the default, which skips note generation.

## How much did context help?

On a separate test of 882 replies and 110 standalone notes, Socialite got **833 of 992** meanings right. Removing the preceding line cost it 267 correct answers. The notes had no previous line in either run.

[![Correct readings for each of eleven meanings, with and without context](benchmarks/benchmark.png)](https://socialite.tsc.hk/#intent)

| Reader | Correct | Both readings right | Undecided | Mistaken for literal |
| --- | ---: | ---: | ---: | ---: |
| Socialite | 833/992 | 153/256 | 46 | 35 |
| Socialite without context | 566/992 | 0/256 | 88 | 212 |
| Socialite v1 | 632/992 | 65/256 | 91 | 76 |
| Simpler model | 633/992 | 71/256 | 113 | 79 |

In 256 pairs the exact same reply meant two different things. A reader earns the pair only if it gets both meanings right. An undecided answer counts as a miss. [Inspect each prediction](benchmarks/contrast/readings.json) or [browse the pairs](https://socialite.tsc.hk/#examples).

The [paired comparison](benchmarks/contrast/panel.json) puts the gain over the simpler reader at 20.16 percentage points (95% interval: 16.83 to 23.49). Across [five fits](benchmarks/contrast/seeds) Socialite got 829 to 836 answers right. Each fit used the same test. We chose the published seed before scoring it.

The new reader is much larger and trained on more examples. This comparison measures the whole change. It cannot tell us which change caused the gain. On the [original test](benchmarks/contrast/test.json), Socialite got 974 of 1,104 right, the simpler reader 763 and v1 733. We knew the old scores before training, so this is a regression check.

## Where does it go wrong?

“The parcel is in the stockroom.” A worker who just put it there is stating a fact. Someone guessing where it is might use exactly the same words. Socialite got the first one right but read the guess as a hypothetical.

[![An identical reply in two situations, with the writer’s intent and all three readers’ predictions](benchmarks/examples.png)](https://socialite.tsc.hk/?pair=2#explorer)

The setup alone can give away the answer. With the reply hidden, Socialite still got both labels right in 53 pairs. When we crossed two replies with two situations, it got all four readings right in only 10 of 48 new scenarios.

On [human-written study materials](benchmarks/contrast/transfer.json), Socialite got both sides right in 44 of 63 irony pairs, 23 of 33 indirect-answer pairs and **only 1 of 20 idiom pairs**. These studies do not measure accuracy on spontaneous speech, audio or a particular speaker.

On those same 63 irony pairs, [asking only whether the remark was playful or serious](benchmarks/replication/transfer.json) gave a different result. The new call classifier solved 41 pairs, up from 23 for the first 9B classifier. It recognized 19 more sincere remarks and missed one more ironic remark. Combining the eleven intent scores for that two-way choice did better still, solving 52 pairs. The call classifier was trained on longer conversations.

## Read an exchange locally

On Apple silicon, run these commands from the repository root with Python 3.12. The first setup verifies **5,970,213,746 bytes** (5.97 GB or 5.56 GiB) across two weight files, the tokenizer and the configuration. The files include vision weights, although Socialite reads only text. Download size excludes Python dependencies and does not measure memory use.

The commands share one 8.95-billion-parameter text model. The checkout includes 428,458 bytes for intent and playfulness together, 1,379,950 bytes for the emotion classifier and its 28 cutoffs, and 266,908 bytes for the eight-way `writer`. The experimental `preference` and `writer --multiple` checks use the same model without extra weights. [Check the sizes yourself](training/README.md#check-the-model-size).

```sh
python3.12 -m venv .cache/mlx
. .cache/mlx/bin/activate
python -m pip install -r requirements-mlx.txt
python -m socialite.context prepare
python -m socialite.context read 'I have an early train.' --previous 'Are you staying for another round?'
```

To read several exchanges, load the decoder once:

```python
from socialite.context import ContextReader

reader = ContextReader()
reply = "I have an early train."
print(reader.read(reply, "What time are you travelling tomorrow?")["intent"])  # literal
print(reader.read(reply, "Are you staying for another round?")["intent"])  # indirect
print(reader.call("Perfect timing.", "The bus left just as we ran up to the stop."))

text = "Mara feels uneasy beside the trench. She prefers the ridge campsite and requires a safety harness for the descent."
result = reader.signals(text)
for item in result["signals"]:
    print(item["person"], item["kind"], item["basis"], item["reading"])
    assert text[item["start"]:item["end"]] == item["evidence"]

comment = reader.emotions("I'm delighted we sold out and nervous about tomorrow's orders.")
print(comment["emotions"])
print(reader.writer("I’m proud of the boat we restored. I’m nervous about the crossing.",
                    multiple=True)["writer_emotions"])  # ['fear', 'joy']

shift = {"person": "Mina", "goal": "help at the fair", "option": "work the morning shift",
         "passage": "Mina says she would rather work any shift except mornings."}
print(reader.preference(shift)["preference"])  # avoid
```

`signals(text, previous="")` uses the previous turn only to interpret the current text. It calls the writer `speaker` and quotes other people’s names or descriptions. A valid empty result has `status: ok`. If the model stops mid-answer or a quote is missing or ambiguous, the reader returns `status: abstained` and no partial claims. A quote proves the words appeared, not that the interpretation is true. The reader saves nothing.

`preference(item)` asks about one person and one option you supply. It returns `prefer`, `avoid` or `unclear` in the `preference` field. Use `signals` when you need the words behind a reading.

`writer(text)` takes one message. It returns `choice`, `question_choice` and `forced_choice: true`. The options are neutral, joy, amusement, anger, sadness, fear, surprise and disgust. If the two answers agree, they can still both be wrong. They use the same model and the same question.

`writer(text, multiple=True)` returns a list in `writer_emotions` instead. It runs ten short questions on the 9B decoder. It supplies no quotes and saves no memory. Use `signals` for evidence or to distinguish several people in a note.

`emotions(text)` takes one comment without a previous turn. It returns the selected labels in `emotions` and all 28 raw scores in `scores`. A score is neither a diagnosis nor the probability that somebody feels that way. The [training comparison](training/emotions.md) explains whose judgments the classifier learned from.

`call` returns `choice` and `playful_probability`. Use it only when those two alternatives fit. For a longer conversation, separate turns with ` | ` and label the speakers `A: ` and `B: `. The target belongs to A. The reader keeps no conversation history. The prompt limit, including instructions, is 1,024 tokens for `emotions` and 512 for the other tasks. The reader rejects longer inputs rather than cutting off the end.

<details>
<summary>Try the note alone or combined with the conversation</summary>

This experiment uses the same decoder and a different call classifier. The decoder writes a short description of the situation before answering. The reader discards the description and returns the same two fields. Run this in a fresh Python process after setup:

```python
from pathlib import Path
from socialite.context import ContextReader

reader = ContextReader(weights=Path("benchmarks/replication/grounded/seeds/42.npz"))
print(reader.call("Perfect timing.", "The bus left just as we ran up to the stop."))
```

To try the [combined classifier](training/fusion.md) instead, change the path to `benchmarks/fusion/seeds/42.npz`. The eleven-way `read` classifier is identical in all three versions. The [timing comparison](training/README.md#reproduce-the-separate-experiment-with-a-note) covers only the default and the note alone.

</details>

<details>
<summary>Use the smaller CPU reader instead</summary>

Socialite v1 runs on the CPU. It also estimates emotion, intensity, conversational move and whether the speaker is signaling that they’re listening. Use a separate environment because the two runtimes need different tokenizer versions.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m socialite prepare
```

`prepare` downloads and verifies the tokenizer and base weights. It combines the base with this repository’s intent branch to build one 120.5 MiB model in `.cache/reader.onnx`. Compare the SHA-256 digest it prints with `reader_sha256` for seed 42 in the [selection record](benchmarks/selection.json).

```python
from socialite import Reader

reader = Reader()
reply = "The spare key is under the blue pot."
print(reader.read(reply, "Where did you put the spare key?")["intent"])
print(reader.read(reply, "What did the caretaker say in the voicemail? Repeat it word for word.")["intent"])
print(reader.read(reply)["intent"])
```

The example prints `literal`, `reported` and `unknown`. To read a standalone note from the command line:

```sh
python -m socialite read 'Actually, scratch that. I changed my mind.'
```

This note returns `retraction`. `Reader` keeps no conversation history. Pass the preceding turn explicitly each time. The model accepts up to 160 tokens including separators. The reader rejects longer exchanges instead of silently dropping part of the context.

</details>

## Interpret the result

The [eleven labels](data/README.md#the-labels-describe-a-reading-not-an-action) describe different uses of language. `uncertain` means the speaker seems unsure. `unknown` means no label reached 0.50 probability. Only the older CPU reader overrides that decision when a separate sarcasm score reaches 0.59.

Socialite called 227 of the 992 examples literal. The writer intended a different meaning in 35 of those cases. In [“I can collect it tomorrow”](https://socialite.tsc.hk/?pair=41#explorer), the speaker repeated a customer’s message. Both older readers caught the quote. Socialite missed it. A memory system that saved a pickup reminder for the speaker would assign the plan to the wrong person.

Keep the source text and the speaker’s identity separate from the prediction. A `reported` remark can be true. A `retraction` label cannot tell you which statement to withdraw. Never treat a reading as consent, approval, or evidence that somebody made a commitment.

## Run the benchmark site

The site displays saved predictions. It does not collect text or run an inference service.

Install Bun and [Crepuscularity 0.16.5](references.MD#what-runs-on-the-benchmark-page). The Linux x86-64 release needs glibc 2.39 or later and the XKB runtime, even for a static build. On Ubuntu 24.04, install `libxkbcommon-x11-0`. Put `crepus` on your path or set `CREPUS` to its absolute path, then run:

```sh
bun install --frozen-lockfile
bun run check
bun run dev
```

Crepuscularity compiles the transcripts, chart and example browsers for Moonshine. The scoreboards render at build time. Select a model to see where it disagreed with Socialite. Choose **Show every reader’s answer** to compare the whole field on that call. Under **Needs**, choose **Revised: same reply** and **Show all nine readers** to see how each answer changed with context. The arrow keys move between bars, pairs and passages when those controls have focus.
