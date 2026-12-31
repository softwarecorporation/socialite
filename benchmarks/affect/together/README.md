# One person's reaction should stay the same

In each [pair of scenes](../../../data/affect/together.tsv), something changes for one person. Each reader must identify two reactions in each version. **A pair counts only if all four answers match.** One version has two positive or two negative reactions. The other has one of each. Nobody sees that distinction in the question.

| Reader | People / 160 | Both right, same sign / 40 | Both right, opposite signs / 40 | Complete pairs / 40 |
| --- | ---: | ---: | ---: | ---: |
| Trained on both people | 74 | 4 | 16 | 4 |
| Trained on one person | 76 | 8 | 10 | 4 |
| Trained on answer scores | 62 | 0 | 12 | 0 |
| Shared scene, no role distinction | 50 | 0 | 0 | 0 |
| Socialite comment classifier | 49 | 0 | 0 | 0 |
| Direct Qwen3.5-9B | 42 | 3 | 3 | 1 |
| Claude Haiku 5.5 | 143 | 32 | 35 | 27 |
| GPT-6 Luna | 158 | 38 | 40 | 38 |
| Kimi K3.1 Pro | 159 | 39 | 40 | 39 |
| Claude Opus 5.5 | 160 | 40 | 40 | 40 |
| GLM 5.3 | 160 | 40 | 40 | 40 |
| GPT-6.2 Astra | 160 | 40 | 40 | 40 |

The [validation-selected reader](../chiaro/selection.json) assigned opposite signs in 30 of the 40 scenes where both reactions had the same sign. It changed the answer for the person whose circumstances stayed fixed in 18 pairs. Its gain of three pairs over direct Qwen was inconclusive. The paired 95% interval ran from −5 to +20 percentage points, resampling all five pairs from each writing session together.

The original comment classifier gives the same answer to both people. Its complete-pair score must be zero here because the intended reactions always differ. The shared-scene control has the same constraint. Neither is a purpose-built reader for this task. The other local readers use the same frozen 4-bit decoder. The trained ones used 800 CHIARO scenes, all with opposite signs. We selected one on 100 validation scenes before requesting the new writing.

## How to check an answer

The [report](comparison.json) contains each reader's decisions and the letter order. Sort the data by ID. The first four letters refer to the fixed and changing person in version A, then the same two people in version B. The remaining letters follow that pattern. The [outside answers](answers/) instead follow the shuffled packet order. [Recreate the packets and local comparison](../../../training/README.md#check-the-reactions-of-two-people).

We requested `anthropic/claude-haiku-5-5`, `openai/gpt-6-luna`, `moonshotai/kimi-k3.1-pro`, `anthropic/claude-opus-5-5`, `zhipuai/glm-5.3` and `openai/gpt-6.2-astra`. Each received two separate packets, with one version of every scene per packet. All twelve first responses were complete. Three readers returned identical perfect decisions. The routes identify the requested models. They don't prove which weights served a request or that the results are independent. All writing and editorial sessions requested GPT-6.3 Astra.

These are [fictional contrasts](../../../training/together.md), with writer intentions as references. Each local call answers one question. Outside models see many at once and may spend more time on each. No result measures performance on personal notes or authorizes saving a claim about anyone.
