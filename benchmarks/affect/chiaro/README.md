# One scene, two reactions

The paired reader identified both reactions in **40 of 100 scenes** without hints. Asking separately about each person got 32. The original classifier and local Qwen prompt got zero and two. The original classifier sees one text with no target, so it cannot assign two different answers. The one-person fit is the closer control.

[CHIARO](../../../references.MD#how-do-two-people-react-to-the-same-event) uses generated scenes with two human annotators. Its training set has 800 scenes, validation has 100 and test has 100. We trained the four new classifiers on the training scenes, [chose one on validation](selection.json) and scored every test scene against the human labels. We did not train on other models' predictions.

## Without hints, the reader has ten choices

Each reader picks one of ten reactions per person. A complete scene needs both answers. Macro F1 gives each reaction equal weight on a scale of 0 to 100.

| Reader | People / 200 | Complete / 100 | Macro F1 |
| --- | ---: | ---: | ---: |
| Socialite, paired | 127 | 40 | 61.61 |
| One person | 114 | 32 | 55.47 |
| Answer scores only | 89 | 20 | 42.29 |
| Shared scene | 70 | 0 | 32.40 |
| Qwen3.5-9B, local | 46 | 2 | 17.39 |
| Socialite, original | 28 | 0 | 11.03 |

Compared with the one-person fit, the paired reader corrected 24 reactions and spoiled 11. The 6.14-point macro F1 difference has a simultaneous 95% interval of −1.41 to +14.11. We can't tell whether the paired fit reliably beats the one-person fit.

## The archived comparison gives each person five choices

One person has a positive reaction and the other a negative one. Each list of five choices reveals which is which. We restricted the local scores to the same options after inference. All 200 human labels were among the choices. The eleven outside rows come from the authors' archived predictions. Their language models answered both questions together. We matched both roles and the scene text, and counted missing answers as errors.

| Reader | People / 200 | Complete / 100 | Macro F1 |
| --- | ---: | ---: | ---: |
| Qwen 3.6 Plus | 153 | 59 | 75.70 |
| GPT-5.5 | 153 | 57 | 73.07 |
| Llama 3.3 70B Turbo | 148 | 51 | 72.59 |
| DeepSeek V4 Pro | 150 | 52 | 72.40 |
| Qwen3.5-27B | 145 | 52 | 70.28 |
| Gemini 3.5 Flash | 141 | 47 | 68.40 |
| Socialite, paired | 130 | 43 | 63.26 |
| One person | 124 | 37 | 60.45 |
| Qwen3.5-9B, archive | 125 | 38 | 59.36 |
| Shared scene | 119 | 35 | 56.80 |
| Answer scores only | 96 | 22 | 45.56 |
| Qwen3.5-9B, local | 84 | 16 | 32.70 |
| ModernBERT large | 59 | 14 | 25.71 |
| Socialite, original | 54 | 6 | 22.42 |
| EmoLLaMA Chat 7B | 53 | 8 | 21.82 |
| ModernBERT base | 46 | 11 | 19.37 |
| Emo Pillars | 35 | 4 | 13.44 |

EmoLLaMA returned 198 of 200 answers. All other readers returned 200. The two Qwen3.5-9B rows are different experiments: the local one scores the next letter in a separate prompt per person. The archived run is a stronger control than that prompt.

The paired reader gained 30.57 macro F1 points over the local prompt (paired 95% interval +22.48 to +38.66). Against archived Qwen3.5-9B, the gap was +3.90 points (−5.31 to +13.10). The second interval includes zero. The paired fit beat the four archived emotion classifiers under the adjusted comparison. They did not get our in-domain training. Six archived language models scored higher than the paired reader.

[Full results](comparison.json) include 50,000 paired draws of whole scenes, ordinary and simultaneous intervals, missing answers and confusion matrices. [Reproduce the study](../../../training/README.md#check-the-reactions-of-two-people) or [see the new stories](../together/) where both reactions can have the same sign. This forced choice cannot establish what anyone wants or needs.

## Naming the person first helped on validation only

We changed the answer format. Before the model chooses a letter, the prompt now repeats the person's role in a JSON field. A [one-person classifier](../../../training/role_field.md) trained on those responses got both people right in [42 validation scenes](field/selection.json), up from 40 for the paired classifier. It uses one person's question at a time, without the other person's scores.

We froze that fit and used the **same 100 test scenes again**. These are [follow-up results](field/comparison.json). The earlier comparison above still reports the original selection.

| Reader | Choices | People / 200 | Both right / 100 | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Person first, question alone | 10 | 73 | 7 | 31.10 |
| Person first, trained | 10 | 124 | 38 | 60.41 |
| Paired | 10 | 127 | 40 | 61.61 |
| Person first, question alone | 5 | 101 | 22 | 42.74 |
| Person first, trained | 5 | 134 | 43 | 65.27 |
| Paired | 5 | 130 | 43 | 63.26 |

Without the hint, the new fit corrected 28 reactions and spoiled 31. With the hint, it corrected 29 and spoiled 25. Both simultaneous 95% intervals for the macro F1 difference include zero (−11.83 to +9.40 points without the hint, −9.38 to +13.51 with it). Neither result shows that the new fit assigns emotions more reliably.

## A description helped the question but fell short of the trained reader

We asked the same decoder to [describe what happened to each person](../../../training/outcomes.md) before choosing their reaction. It finished all 200 descriptions within 32 tokens each. We kept the scene and the question fixed and changed only which description the reader saw. These are [validation results](outcomes/validation.json) without hints.

| What the reader saw | People / 200 | Both right / 100 | Macro F1 |
| --- | ---: | ---: | ---: |
| No description | 75 | 10 | 32.81 |
| The other person's outcome | 65 | 7 | 28.86 |
| The target person's outcome | 86 | 20 | 39.16 |
| Trained paired reader, no description | 123 | 40 | 62.09 |

Describing the right person gained ten complete scenes over the question alone (paired 95% interval +3 to +17). It still lost 20 to the trained reader (−31 to −9), so we stopped before the test. A generated description isn't evidence of what someone felt. We kept the scores and lengths, not the descriptions.
