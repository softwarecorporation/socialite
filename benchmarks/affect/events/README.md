# When Ron gets his pension, does Shirin still feel afraid?

Shirin faces an audit over missing cash. In one version of the story, Ron loses his pension. In the other, he gets a bonus and can buy a bungalow. Ron's reaction changes from sadness to joy. Shirin still fears prosecution. A reader has to match **both people in both versions** to get credit for the pair.

The [mixed-partner reader](../writers/) did that in **2 of 40 new pairs**. Its gain over opposite-only training was inconclusive. The six outside readers matched 30 to 40 pairs. These are the [writers' intended reactions](../../../data/affect/events.tsv), not observations of real people.

## A change for one person often changed both answers

In one version both reactions are positive or both negative. In the other, one is positive and the other negative. The middle columns count versions where the reader matched both people. The last column counts pairs where the answer for the unchanged person moved, even if neither answer was right.

| Reader | People right / 160 | Same sign / 40 | Opposite signs / 40 | Complete pairs / 40 | Changed the fixed answer / 40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Socialite, mixed partners | 77 | 6 | 10 | 2 | 19 |
| Opposite partners only | 70 | 1 | 15 | 0 | 20 |
| CHIARO only, both people | 64 | 1 | 11 | 0 | 22 |
| CHIARO only, one person | 67 | 4 | 6 | 1 | 19 |
| Direct Qwen3.5-9B | 36 | 0 | 1 | 0 | 12 |
| Claude Haiku 5.5 | 147 | 34 | 34 | 30 | 3 |
| GLM 5.3 | 155 | 38 | 37 | 36 | 2 |
| Kimi K3.1 Pro | 156 | 38 | 39 | 38 | 1 |
| GPT-6 Luna | 154 | 38 | 38 | 38 | 0 |
| Claude Opus 5.5 | 158 | 40 | 38 | 38 | 1 |
| GPT-6.2 Astra | 160 | 40 | 40 | 40 | 0 |

Training with mixed partners reduced mistaken opposites from 34 to 20 on the 40 same-sign scenes. It also lost five complete scenes where people had opposite reactions. The gain on complete pairs was five percentage points over opposite-only training. The simultaneous 95% interval ran from 0 to +15, based on 10,000 draws of whole writing sessions. The candidate [failed its requirements](../../../training/events.md). We kept the existing reader.

## Which answers can I check?

We froze the fits before asking [eight new writing sessions](../../../data/README.md) for stories. We requested four models for the writing. Related readers may recognize a style. A local call saw one question. Each of the [six outside routes](../together/#how-to-check-an-answer) received two shuffled packets in separate sessions. A packet covered both people in one version of each story. All twelve first answers were complete. We didn't use them for training. Route names identify requests, not independently verified checkpoints.

The [first answers](answers/) follow packet order. In the [scored report](comparison.json), the first four letters cover the fixed and changing person in version A, then the same people in version B. Each later group follows the same pattern in story ID order. [Rebuild the questions and scores](../../../training/README.md#change-the-training-partners-then-test-on-new-stories). The test forces a choice among ten reactions, with no option to abstain. It can't establish a person's wishes, needs or consent.
