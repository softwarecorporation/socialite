# One person can feel one thing and want another

The [signal reader](../socialite/signals.py) asks the same local 4-bit Qwen3.5-9B model to identify present feelings, wishes and requirements. This is an extraction task. We do not train another classifier, run a second model, or change the eleven-intent or playful/serious decisions. No prediction authorizes saving a memory or taking an action.

## What counts as a signal?

* An **emotion** is how someone feels, including what the feeling is about.
* A **want** is a preference, wish or goal. It does not mean the person has decided to do it.
* A **need** is a requirement. Something that might help someone is insufficient.

`stated` means the words express it directly. `implied` means the situation strongly suggests it, as in someone being unable to proceed without a particular item. Neither establishes the person's actual mental state. The task excludes guesses, hypothetical situations, withdrawn statements, past-only claims and lines performed as fiction. A real person's reported feeling belongs to that person, not the narrator.

We read one note or final turn. A preceding line can identify a person or change how we read a reply, but it cannot supply the only evidence. Each signal needs one unique, continuous quote from the current text. The model does not supply the offsets. The reader locates the quote in the original string and returns a zero-based, end-exclusive range in Python characters. It rejects the entire response on a missing or ambiguous quote, an unrecognized label, an invented person name, a duplicate item, invalid JSON or a generation that hits the limit. A valid empty list is different from an abstention.

## Score the complete reading

We use [34 development passages](../data/signals/dev.tsv) to choose the instructions. The English teacher and the examples in the prompts stay out of the independent test. We freeze the prompt, decoder revision, 192-token limit, scoring code and rules before the test writers see their assignments. Each writer supplies original fiction and intended labels without seeing the model's answers. We check the format, the uniqueness of each cue, label consistency and overlap with the development examples before generating any predictions. We keep every passage and do not tune on the test results.

Each TSV row has an ID, an optional preceding line, the current text and a list of expected signals. Each signal is `kind:person:basis:cue`. A semicolon separates signals. A dash means none. The cue must occur once in the current text. The writer chooses it before running the model. Each person has at most one reference per kind in a passage.

The primary score counts **whole passages**. A signal must get the kind, person and stated/implied distinction right. We ignore case and a leading English article when comparing people. The exact quote must contain the designated cue. A passage needs every signal and no extras. An abstention counts as a miss, even on an empty passage. Report correct, predicted and expected items per kind and per basis, errors on empty passages, and how often the reader gets every signal right in a multi-signal passage. Do not score the free-form paraphrase by word overlap. A quote that contains the cue can still support the wrong interpretation. Inspect the readings alongside the source.

Pairs repeat an identical reply after different preceding lines. Score both versions as a unit. Also run the same reader on each reply without the preceding line, keeping the labels fixed. It should never solve both versions when the required answers differ. Do not mix these scores with either call ranking or the eleven-way benchmark. This is a small challenge set, not an estimate of performance in real conversations.

## Choose the instructions on development passages only

Each version must get `note01` through `note04` right: the teacher's feeling and wish, a separate requirement, a denial and a routine. We also check that the teacher's reading does not invent a requirement, a diagnosis or a plan. To qualify it must get at least 24 of 34 passages, 7 of 9 empty controls, 8 of 12 passages with multiple signals and one complete pair right. It must match at least 4 of the 9 implied signals and 6 signals of each kind. Among qualifying versions, choose the most correct passages, then fewest unmatched predictions, then most complete pairs, then the first version. Do not use the reply-only results to choose.

Both initial versions failed. The garden version got the person, kind and cue right on five passages but confused stated and implied signals. The coast version attributed the teacher's statements to the narrator. We used those errors to design four more instructions. The rules, examples to score, decoder, parser and limits stayed fixed. These are development results, not six independent trials.

| Instructions in run order | Whole / 34 | Empty / 9 | Multiple / 12 | Implied items / 9 | Pairs / 3 | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Garden and locker](../benchmarks/signals/variants/garden.json) | 22 | 7 | 8 | 3 | 2 | 0 |
| [Coast, clause by clause](../benchmarks/signals/variants/coast.json) | 16 | 8 | 4 | 2 | 1 | 2 |
| [Garden with a clearer distinction between words and clues](../benchmarks/signals/dev.json) | **27** | 8 | 10 | 7 | 2 | 1 |
| [A barrier and a short wish](../benchmarks/signals/variants/barrier.json) | 23 | 9 | 5 | 4 | 3 | 7 |
| [Physical reaction and past feeling](../benchmarks/signals/variants/scope.json) | 17 | 9 | 7 | 2 | 1 | 0 |
| [Several people and a short requirement](../benchmarks/signals/variants/mixed.json) | 24 | 9 | 10 | 1 | 2 | 0 |

Only the third version qualified. It matched 10 emotions, 14 wants and 11 needs. It read the teacher's job dissatisfaction and musical ambition separately. It also read the knot in the speaker's stomach as anxiety and their daydream as a wish. It still treated yesterday's disappointment as current in `dock08`, and extracted a want from a denial in `note10`.

The separate test uses four more AI writing sessions. Each supplies six passages with multiple stated signals, four with strong clues, four controls and three pairs. The pairs change who the words refer to, whether something is wanted or required, or whether someone means a line as their own. We score the selected version once, then compare the same replies without context. We do not revise the prompts or the labels after seeing the test results.

## Socialite matched 49 of 80 new passages

The [test](../data/signals/test.tsv) contains 94 signals. The [saved readings](../benchmarks/signals/test.json) match 69 of them. Socialite got every signal right on 19 of the 25 passages with more than one, and returned an empty answer on 14 of the 20 passages that called for one. It abstained on five passages, all with a signal. The four writing sessions scored 10, 12, 15 and 12 complete passages out of 20 respectively.

| Group | Matched | Predicted | Expected |
| --- | ---: | ---: | ---: |
| Emotion | 29 | 44 | 36 |
| Want | 22 | 26 | 28 |
| Need | 18 | 26 | 30 |
| Stated | 55 | 60 | 69 |
| Implied | 14 | 36 | 25 |

The last two rows regroup the same signals. A wrong basis counts as both a missed reference and an unmatched prediction. In 13 of the 31 failed passages, the person, kind and evidence were right but Socialite confused a statement with an inference. Two more failed on the exact cue alone, including `arch05`, where it quoted “prefer a smaller survey grid” without the writer’s “would”.

The previous line helped on five passages and hurt on one. Without it, Socialite got 45 of 80 right. With it, Socialite matched both halves of **one of 12 pairs**, compared with zero without it. Identical inputs cannot produce different answers under greedy decoding. The zero is a check on the experiment, not a competitive baseline.

* For “A covered berth.”, the reader distinguished an insurance requirement from a personal preference. It missed at least one side of the other three want/need pairs.
* It assigned all eight pronouns to the right people, but marked seven directly expressed signals as implied. None of those four pairs passed.
* It treated all four lines performed as fiction as the speakers’ own feelings. On `reed12` it also carried a past requirement into the present and inferred pride from memorizing a pattern.

We checked the interpretations against the passages separately. Even a passing answer can lose meaning: in `tide01`, “the first run upstream” became “to run upstream first”, losing the ferry context. Treat each reading as a suggestion to check against the original. Do not turn it into a personal fact without confirmation.

We also tried [asking the same model twice and checking for agreement](signal_followup.md). That approach missed both of the English teacher’s signals on development. No alternative qualified for a new test.

## Repeat locally

After [preparing the 9B model](../README.md#read-an-exchange-locally), run:

```sh
python -m training.signals dev
python -m training.signals test
```

The runner processes one passage at a time with a new cache and greedy decoding. It writes the output under `.cache/signals/`. It does not load other examples into a prompt. Only these fictional benchmark runs write results to disk. The public reader returns its results to the caller and keeps no conversation history.

Each result includes the exact instructions. To reproduce all five rejected versions, run this in a separate process:

```python
import json
from pathlib import Path
from socialite import signals
from socialite.context import ContextReader
from training.signals import run

reader = ContextReader()
for path in sorted(Path("benchmarks/signals/variants").glob("*.json")):
    other = json.loads(path.read_text())
    signals.INSTRUCTIONS = other["instructions"]
    assert run(reader, Path("data/signals/dev.tsv")) == other, path
```
