# How we collected the eight choices

This directory holds evaluation answers to [256 new fictional messages](../../../data/affect/eight.tsv). The [comparison](../../../training/eight.md) uses a single forced choice. It can't tell whether a reader can attribute several feelings to different people or identify a wish and its prerequisite.

From the repository root, `python -m training.eight questions` prints the question followed by the anonymous, numbered inputs. Its SHA-256 with UTF-8 and LF endings is `9672fa8d105d3709afc95779f155acd413725eb7f971f87e54e121a9a7c3592c`. The letters mean neutral (A), joy (B), amusement (C), anger (D), sadness (E), fear (F), surprise (G) and disgust (H). Each file pairs the input number with its answer letter. These numbers refer to the **export order**, not line numbers in the TSV.

We requested one independent session per available [route from the first call comparison](../../contrast/answers/README.md). The file names use the same route IDs. Only the new fiction went to outside readers. We didn't send human comments, author names, example groups, class counts, answers or private material. We kept the responses out of training and model selection.

Amp sessions could read the question file in chunks, write their own answers and check format and count. We asked them not to read any other file, look up answers, use a classifier or delegate the task. This was an instruction, not a filesystem barrier. Each outside reader could see other messages in its own batch. The local model gets one message at a time. These are requested routes, not independently verified provider checkpoints. Different sessions can share a model family, and a reader can share a family with a writer.

Six Amp sessions returned 256 decisions each: GPT-6.2 Astra, GPT-6 Luna, Claude Opus 5.5, Claude Haiku 5.5, GLM 5.3 and Kimi K3.1 Pro. In the Opus session the first transcription had 245 lines. That session rewrote the file from its own decisions after counting the lines. No one supplied labels or feedback. We checked all six final files for complete numbering and valid letters before scoring. All six files differ. Both Gemini 4 routes hit their shared monthly usage limit before returning answers. They have no scores on this test.

The local disk guard stopped the MiMo V2.6 Pro session and one identical retry before either saved any answers. The guard counted changes to the whole disk rather than the size of the response. We excluded that route from this comparison. A missing response tells us nothing about its accuracy.
