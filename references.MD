# What went into Socialite

The context reader and the two original ONNX readers use different pretrained models. The [intent and signal exercises](data/README.md) contain fictional English exchanges and notes. The emotion classifier learns from public comments with human ratings. No source below provides an eleven-way ground truth for real conversations.

## Who feels, wants or needs what?

The [signal reader](socialite/signals.py) uses the same pinned Qwen3.5-9B text decoder as `read` and `call`. It generates several short readings directly. We chose the first reader from six sets of instructions on [fictional development passages](data/signals/dev.tsv). A [follow-up](training/signal_followup.md) tested six other instructions and three ways of checking agreement on those same passages. That first reader used no additional weights. The [attribution experiment](training/attribution.md) uses [low-rank updates](https://arxiv.org/abs/2106.09685) and 320 new fictional passages, including pairs where the same answer means something different after another question.

The [signal test](training/signals.md) asks who a feeling, wish or requirement belongs to and which words support it. The writer’s labels describe a fictional situation. They are not observations about a real person. Neither the earlier Tone emotion predictions nor the outside models’ playful/serious answers supplied these labels.

We considered [REMAN](https://aclanthology.org/C18-1114/) for who experiences an emotion, [FrameNet](https://framenet.icsi.berkeley.edu/full-text) for the roles in a desire or requirement, and [job-offer attributes](https://huggingface.co/datasets/acmg/job-offers-attributes/tree/a2f95ced574ca3f65d65736a632b2e15df00376d) for the distinction between preferred and required qualifications. None supplies all the judgments this test needs. A job requirement, for instance, doesn't tell us what an applicant needs. We used no examples from these sources. We still lack a human-labeled test of all three signals together.

### Who is the speaker negotiating for?

[CaSiNo](https://aclanthology.org/2021.naacl-main.254/) by Chawla, Ramirez, Clever, Lucas, May and Gratch (NAACL 2021) contains conversations between people role-playing a camping trip. The [Hugging Face release](https://huggingface.co/datasets/kchawla123/casino/tree/290898d2d08b6591db17005504e40ce00ac1028e) uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Section 8 of the paper describes consent and anonymization.

For a [local evaluation](training/beneficiaries.md), we matched the strategy annotations to the dialogue. We sampled 96 turns where someone argued for themselves and 96 where they argued for others. A persuasive argument doesn't establish a real need. We don't use the profiles, train on the dialogue or publish turns or individual predictions.

### What changes when we repeat training?

The [directness study](training/directness.md) held the evidence checks fixed. Different training seeds lost different claims before the checks could help. [SeedLoRA](https://proceedings.mlr.press/v267/liu25o.html) compared several ways to combine low-rank updates. Its plain averaging baseline improved some tasks and hurt others, including TyDiQA in Table 4. We chose [weighted concatenation](https://huggingface.co/blog/peft_merging#concatenation-cat) to test a [uniform average of the actual updates](training/mean_update.md). We didn't use SeedLoRA’s filtering method, its weights or its training data.

We [compared 320 new passages with extra passes over the old ones](training/additional.md) at the same number of updates. [Orsini and Brunato](https://aclanthology.org/2026.nonliteral-1.2/) and [Elazar et al.](https://aclanthology.org/2024.findings-emnlp.205/) motivated a separate [prompt comparison](training/demonstration.md). We wrote our own examples and changed whether the two replies repeated the same words.

For the [ownership check](training/ownership.md), we kept the quoted claim fixed and changed the context, as [Srikanth and Rudinger](https://aclanthology.org/2022.naacl-main.350/) did with hypotheses. [Ishii et al.](https://aclanthology.org/2023.emnlp-main.631/) show why changing a phrase doesn't guarantee a wrong answer. We used the labels for each version of our own fictional conversations to decide which claims still fit.

We [subtracted a reading without the earlier turn](training/context_delta.md) to isolate what the context contributed. [Liu et al.](https://aclanthology.org/2023.emnlp-main.291/) and [Rathmayr et al.](https://arxiv.org/html/2610.04642v1) motivated a separate [comparison of the decoder’s internal state with its yes or no answer](training/confirmation.md). Those papers study other tasks. We used our own claims, with no examples or model weights from the papers.

[Lee and Lee](https://arxiv.org/html/2209.07742v1) asked whether a field applies before trying to fill it in. We [ask about the speaker and other people separately](training/presence.md) to distinguish failing to recognize a wish from failing to return a valid quote. We used our own dialogue and labels.

[Bian, Xie and Tao](https://proceedings.mlr.press/v22/bian12/bian12.pdf) modeled how pairs of labels can influence each other. We [score all 64 possible sets of answers](training/presence_joint.md) to the six questions. Their examples and model weights played no part in the fit.

[Evgeniou and Pontil](https://doi.org/10.1145/1014052.1014067) separated weights shared across tasks from weights specific to each task. We [compare the two approaches and their combination](training/presence_pooling.md) on the same six questions. A [separate comparison](training/presence_contrasts.md) tests whether the evidence for a particular person changes between a wish and a requirement.

We also considered [constraining the decoder to copy from the source](https://arxiv.org/html/2609.10046v2). That paper measures whether a quote appears in the source separately from whether it answers the question. A perfectly copied line can still belong to a character in a play. We kept the option to abstain and [reviewed what the claims meant](training/interpretations.md) separately from checking their quotes.

### A likely reaction isn't a supported reading

“Maya submitted her application” doesn't say whether she feels relieved. [COMET's ATOMIC relations](https://aclanthology.org/P19-1470/) predict a possible reaction, a wish after an event or a prerequisite before it. Treating those predictions as labels would reward the reader for guessing. The [ATOMIC 2020 release](https://github.com/allenai/comet-atomic-2020#license) also distinguishes the code license from the data license.

[Story Commonsense](https://uwnlp.github.io/storycommonsense) asks readers to infer characters’ motives and reactions. [DesireDB](https://nlds.engineering.ucsc.edu/DesireDB) uses [events before and after a wish](https://aclanthology.org/W17-5543/) to judge whether it came true. We couldn't verify training rights for either collection. [What Motivates You?](https://aclanthology.org/2021.acl-short.101/) uses “need” to mean autonomy, competence or relatedness. None of those labels tells us whether a second rope would be nice to have or essential to start a climb. We used none of these datasets.

Two Hugging Face readers ask a different question: does the passage support a proposed claim? [ModernBERT NLI](https://huggingface.co/tasksource/ModernBERT-base-nli) lists [CommitmentBank](https://aclanthology.org/D19-1630/) among its tasks. It tests whether someone stands behind a claim even when they mention it in a question or a conditional. [FDSpotter](https://huggingface.co/Inria-CEDAR/FDSpotter-DeBERTa-V3-Large) also checks links between claims. Its [authors](https://aclanthology.org/2025.findings-acl.46/) had people check the meaning after changing a connective. A change doesn't always reverse the answer. We considered these methods for checking attribution. We didn't import their data, predictions or weights, and their scores don't measure who expressed a particular wish.

### A writer and a reader can disagree

In [enISEAR](https://aclanthology.org/P19-1391/) and [crowd-enVENT](https://doi.org/10.1162/coli_a_00461), people described an event associated with a feeling. Other people tried to identify that feeling without seeing its name. Those judgments can differ from the writer’s answer. [x-enVENT](https://aclanthology.org/2022.lrec-1.146/) reuses many enISEAR descriptions and distinguishes people in the same event. We didn't use enISEAR or x-enVENT texts.

The [Appraisal enISEAR release](https://github.com/bluzukk/appraisal-emotion-classification/tree/master/corpora) specifies CC BY 4.0 for the appraisal annotations. That notice alone doesn't clear the underlying stories. The original seven choices also lack both neutral and surprise, two distinctions in our masked test.

For [our masked test](training/accounts.md) we used crowd-enVENT by Troiano, Oberländer and Klinger (2023), via the [BamNLP Emotion Hub](https://www.emotionanalysis.de/datasets/#crowd-envent@writer) ([Klinger, 2026](https://arxiv.org/abs/2611.38303)). The [archive](https://www.emotionanalysis.de/assets/downloads/data/crowd-envent.zip) includes a [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). We kept the release’s masked text, mapped `no-emotion` to neutral and sampled 48 accounts for each of seven labels. We used them only for local evaluation. We publish [aggregates and checksums](benchmarks/affect/focus/accounts.json), not the narratives.

[Wegge et al.](https://aclanthology.org/2022.nlpcss-1.3/) mark the person whose feelings the model should identify. Socialite has to find that person too. [Singh et al.](https://aclanthology.org/2024.naacl-short.51/) compare the words that influence an emotion prediction with the events people say caused the feeling. Our quotes serve a narrower purpose. “I’m worried” supports a reading of worry. It doesn’t tell us why.

The [BamNLP perspective model](https://huggingface.co/bamnlp/emotionhub-xlmr-base-general-dims-perspective) takes a token telling it whose emotion to predict. Its [training method](https://arxiv.org/abs/2611.38303v2) shares an encoder across tasks and trains each output only where its annotations exist. Its nine categories omit amusement, and its weights allow noncommercial use only. We studied the approach without importing its weights or pooling its scores with our eight choices.

We looked for another independent test of the same 28 labels. [EduAffect](https://doi.org/10.1007/s44217-026-02098-1) uses those names but keeps just one dominant feeling. Its survey consent covers academic research only, and its [release terms](https://www.kaggle.com/datasets/adomaacheampong/the-eduaffect-dataset) differ from the paper’s data availability statement. [EmoBench](https://huggingface.co/datasets/SahandSab/EmoBench) asks about a specified character’s emotion and its cause in [handwritten scenarios](https://aclanthology.org/2024.acl-long.326/). Neither supplies another test of all the feelings a writer expresses. We used no examples from either collection.

## What emotions do readers hear in a comment?

[GoEmotions](https://aclanthology.org/2020.acl-main.372/) by Demszky et al. (Google Research, 2020) supplies the English comments, 27 emotions and neutral. We use the [original splits and individual ratings](https://github.com/google-research/google-research/tree/7951440944924ac61b6e2f9a2a3c715834005c40/goemotions), not model-generated labels. The [preparation script](training/goemotions.py) removes text overlaps from earlier splits, excludes empty or unclear ratings and counts the votes per comment. It discards author and thread metadata. The [release card](https://github.com/google-research/google-research/blob/7951440944924ac61b6e2f9a2a3c715834005c40/goemotions/goemotions_model_card.pdf) describes the Apache 2.0 release, Reddit source, rater population and limitations. The original posts remain third-party writing. We don't redistribute the comments or annotations.

Seven Hugging Face checkpoints provide comparisons for the [28-label task](training/emotions.md). Each reads the same comments. We pin the versions and verify the [configuration, tokenizer and weights](training/specialists.py). We don't train on their predictions, ship their weights or download and execute model code.

| Checkpoint | How it informs the comparison | Declared checkpoint license |
| --- | --- | --- |
| [SamLowe RoBERTa](https://huggingface.co/SamLowe/roberta-base-go_emotions/tree/d75048347613a25d77de8cf6412eaae9fa7b26be) | A widely used 28-label baseline. Its model card illustrates how much the decision cutoff matters. | MIT |
| [Cirimus ModernBERT base](https://huggingface.co/cirimus/modernbert-base-go-emotions/tree/808f9dbabf006d17d68cbbf232580e2580e83931) and [large](https://huggingface.co/cirimus/modernbert-large-go-emotions/tree/28ae9f00c23e4c73b2935bcc70c2b32184c51258) | Two sizes of the same encoder family. We refit cutoffs on validation instead of using the authors’ training-set choices. | MIT |
| [Fyaronskiy ModernBERT large](https://huggingface.co/fyaronskiy/ModernBERT-large-english-go-emotions/tree/e295b11fa3136595612f71c0c53ae3ed2803c313) | A separate English fine-tune with validation-selected thresholds. | MIT |
| [VvG-1](https://huggingface.co/willt-dc/VvG-1/tree/d728a609dc241363e4579d6e0474cbdfb5145ec7) by Willinton Triana Cardona | This DeBERTa-v3 reader motivated our experiments with vote fractions and comments without a consensus label. | Apache 2.0 |
| [Cirimus UltraBERT](https://huggingface.co/cirimus/ultrabert-380M-go-emotions/tree/39e26b7544a789629f345a56ad8f0d612f34d6dc) | A 380M-parameter fine-tune. Use the Transformers implementation rather than the model repository’s Python. | Apache 2.0 |
| [EmoAxis](https://huggingface.co/Hidden-States/roberta-base-goemotions/tree/f93dd97046a1dd2ddddacd74d771e3cecf0c39ec) by Subinoy Bera and Arnab Karmakar | Local research comparison only. The [paper](https://zenodo.org/records/18123882) describes a normalized mean of RoBERTa token states and a two-layer classifier. | Apache 2.0, see [authors’ notice](https://huggingface.co/Hidden-States/roberta-base-goemotions/blob/f93dd97046a1dd2ddddacd74d771e3cecf0c39ec/NOTICE.md) |

[Vu et al.](https://doi.org/10.1049/sfw2/5612036) showed that using a fixed cutoff can hide the effect of [weighting rare labels](https://github.com/binhvd/DeepEmotion-Lab/blob/cf05fb7774d05933c96b3adcd7b453500d14b53a/implementation.py#L604-L617). We fit cutoffs the same way for every model and also report fixed-cutoff results. The authors [searched a grid](https://github.com/binhvd/DeepEmotion-Lab/blob/cf05fb7774d05933c96b3adcd7b453500d14b53a/calibration.py#L23-L73). We consider every distinct validation score. We don’t put scores from published papers in the ranking.

[Ohman and Koufakou](https://aclanthology.org/2026.cas-1.1/) distinguish matching a yes/no label from estimating the fraction of people who would choose it. Socialite’s scores should not be read as a percentage of people or as the probability that someone feels a particular way.

For the secondary test we use the [English category files](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories/tree/419566ac8f46f951b51584be36c13e5363008144/eng) from [BRIGHTER](https://arxiv.org/abs/2502.11926) by Shamsuddeen Hassan Muhammad et al. (2025). The release lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [authors' ethics statement](https://arxiv.org/html/2502.11926v4) requires explicit approval for commercial use or high-risk use by state actors. We use the texts only for local research comparisons. We don't train on them or distribute them.

The [shared task paper](https://arxiv.org/abs/2503.07269) describes a different release. We check for overlapping text and [group predictions](training/brighter.py) using [Google’s Ekman mapping](https://github.com/google-research/google-research/blob/7951440944924ac61b6e2f9a2a3c715834005c40/goemotions/data/ekman_mapping.json). This measures transfer from another dataset. It does not reproduce a shared task submission.

In a [follow-up on five feelings](training/group_cutoffs.md), we used [Youden's J](https://pmc.ncbi.nlm.nih.gov/articles/PMC2959030/) to balance the fraction of positives missed against the fraction of negatives called positive. We fitted the cutoffs on GoEmotions for all eight readers. [Saito and Rehmsmeier, Table 2](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432) show why precision and F1 can change when the frequency of a label changes, even if those two error rates stay the same.

We considered [SemEval 2018 E-c](https://aclanthology.org/S18-1001/) for another test of those five labels. The [publisher's terms](https://saifmohammad.com/WebPages/SentimentEmotionLabeledData.html) allow free research use, direct commercial users to contact the authors and prohibit redistribution. We used no tweets or labels from that collection.

The [eight-choice exercise](training/eight.md) gives the original CPU readers and general language models a common task. Only new fictional writing goes to outside readers. An eight-choice accuracy cannot be compared with 28-label F1, and neither tells us how well a reader can attribute a wish to the right person.

For a [separate experiment](training/choice_fusion.md), we combined the classifier’s eight scores with the same decoder’s scores for a direct question. [Carne et al.](https://www.isca-archive.org/interspeech_2022/carne22_interspeech.pdf) motivated the comparison against each reading calibrated on its own. We used [inverse-frequency weighting](https://arxiv.org/abs/2007.07314) to give each feeling equal influence. We didn't assume that only the frequency of each label changes between comments and fictional writing, a condition of [label shift](https://proceedings.mlr.press/v80/lipton18a.html). These studies supplied methods, not training examples or weights.

[Ghazi et al.](https://aclanthology.org/W10-0217/) and [Liang et al.](https://aclanthology.org/S19-2060/) reported different tradeoffs when identifying comments with no clear emotion. We [tested a separate neutral decision](training/neutral.md) against moving just the cutoff. [Zheng et al.](https://proceedings.iclr.cc/paper_files/paper/2024/file/54dd9e0cff6d9214e20d97eb2a3bae49-Paper-Conference.pdf) motivated a [check on the order of the eight choices](training/answer_order.md).

[Alzahrani et al.](https://aclanthology.org/2024.acl-long.744/) and [Zhao et al.](https://aclanthology.org/2026.oracle-main.35/) compared answer formats. We [scored letters and emotion names](training/answer_names.md) at the same position and [checked the token boundary](https://arxiv.org/html/2509.15020#S5.T1) for each answer.

[Fang et al.](https://aclanthology.org/2026.findings-emnlp.421/) and [Khan et al.](https://arxiv.org/html/2611.13744v1) motivated [an experiment on the writer's own reaction](training/focus.md). We trained on 1,024 GoEmotions comments and compared corrections using the decoder's internal state, its answer scores or both. [Shvets](https://aclanthology.org/2025.findings-acl.10/) and [Yuan et al.](https://arxiv.org/abs/2505.20738) describe risks when AI models write the tests. We separated the writing and reading sessions and report results by writer. Separate sessions can still share a model family.

For the [withholding experiment](training/caution.md), we used the competing-label margin in [Boman, equation 17](https://arxiv.org/html/2605.24983v3) and the CLASSWISE cutoff in [Ding et al., section 1.2](https://proceedings.neurips.cc/paper_files/paper/2023/file/cb931eddd563f8d473c355518ce8601c-Paper-Conference.pdf). [Vovk, section 4](https://proceedings.mlr.press/v25/vovk12/vovk12.pdf) explains the assumptions behind label-specific guarantees. Earlier model selection used our development data, and we also tested a different kind of writing. We report observed rates without claiming a guarantee. [Cresswell et al.](https://arxiv.org/html/2401.13744v3) use a different GoEmotions subset. We don't compare their scores with ours.

[Kumar et al., equations 2.1–2.4](https://proceedings.mlr.press/v180/kumar22a/kumar22a.pdf) inspired a [two-pass comparison](training/averaging.md). We matched each reading's mean confidence to its own development accuracy before averaging the probabilities. We used two readings of one decoder, so their errors can be related. We used no examples or weights from the paper.

[Sun et al.](https://proceedings.mlr.press/v162/sun22d.html) estimated how unfamiliar an image was using its nearest neighbors. We [compared a message with training comments](training/nearness.md) to choose between two readings. This lost to a word-count rule on average. We used no images, code or weights from the paper.

[Mao et al.](https://papers.neurips.cc/paper_files/paper/2023/file/0b17d256cf1fe1cc084922a8c6b565b7-Paper-Conference.pdf) studied how to choose between a fixed classifier and an expert. We trained a [choice between two readings](training/assignment.md) on GoEmotions comments where only one answer matched the raters. [Reuel et al., section 6.2](https://aclanthology.org/2022.findings-acl.83/) motivated a comparison with and without pronouns. Saying “I” can accompany a personal disclosure. It doesn't establish which emotion the writer felt.

For comments with several labels, [Dembczyński et al.](https://doi.org/10.1007/s10994-012-5285-8) describe using one label’s score to correct another. Following the distinction in [Senge et al.](https://arxiv.org/abs/1906.02915), our [corrections](training/other_scores.md) used predictions only on writing the base classifier had not trained on.

### How do two people react to the same event?

[CHIARO](https://github.com/cincynlp/Chiaro/tree/a1a3616dd88ba68b7e15087052116987aa06e151) by Divyesh Bommana, Mohammad Saim and Tianyu Jiang uses GPT-5.2 to turn Reddit narratives into scenes. Two people labeled the reactions and resolved differences together. The [license](https://github.com/cincynlp/Chiaro/blob/a1a3616dd88ba68b7e15087052116987aa06e151/LICENSE) covers the `data/` directory under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and code under MIT. We [turn each training scene into two questions](training/scene.md), one per role, and fit a reader to the human labels. We don't retrieve the original posts or republish the scenes.

The authors also [archived eleven readers’ predictions](https://github.com/cincynlp/Chiaro/tree/a1a3616dd88ba68b7e15087052116987aa06e151/evaluation). We use those locally for comparison only. We don't train on them, distribute them or assume the data license extends to raw model responses. Each role gets five possible emotions, all positive or all negative. We also ask the local readers to choose among all ten without that hint.

[Wegge et al.](https://aclanthology.org/2022.nlpcss-1.3/) motivated the control that treats both people alike. [Maiya et al.](https://aclanthology.org/2025.acl-long.444/) studied differences between representations of answers. We compare the decoder’s internal states when the question changes from one person to the other. Neither paper supplies training examples.

[Wilf et al.](https://aclanthology.org/2024.acl-long.451/) filtered stories by what a character knew before answering questions about beliefs. We [tested a different question](training/outcomes.md): does describing what happened to one person help the same model identify that person's reaction? The generated descriptions stay out of training and memory.

[x-enVENT](https://aclanthology.org/2022.lrec-1.146/) describes cases where two people react alike. [Gardner et al.](https://aclanthology.org/2020.findings-emnlp.117/) and [Ribeiro et al.](https://aclanthology.org/2020.acl-main.442/) motivated a [test that changes one person’s outcome](training/together.md) and leaves the other alone. We use new fiction, not the self-reports in x-enVENT.

[Pivovarova et al., §3 and Table 1](https://aclanthology.org/S17-2143/) joined two texts about different companies. That helped on microblogs but hurt on headlines by one development measure. [Păduraru et al., Table 5](https://arxiv.org/html/2410.18970v5#S4.T5) tested what happens when training data lacks counterexamples. We used neither group’s data. We [paired the same GoEmotions comments two different ways](training/mixed_roles.md) and compared the resulting readers on separate comments and stories.

[Guo et al., Appendix C.7](https://arxiv.org/html/2609.33179v1) found that a space before the answer could change how much probability goes to the allowed choices while leaving most decisions unchanged. [Cappelletti et al., sections 4.2 and 4.4](https://arxiv.org/html/2505.15323v2) found that starting the answer for the model could help on some tasks. We check how often the first token is a valid choice separately from how often the reader gets a person's reaction right. We use neither paper's examples or model predictions.

### What does a speaker feel behind an indirect remark?

Jon Chun and colleagues wrote [CEI: A Benchmark for Evaluating Pragmatic Reasoning in Language Models](https://doi.org/10.5281/zenodo.18528705). We use the [split assignments](https://huggingface.co/datasets/jonc/cei-benchmark/tree/251afdb2eb98147fd3bb3fd97d0217c5be9a5c70) with the [five original scenario files](https://github.com/jon-chun/cei-tom-dataset-base/tree/ef39daebccc0012cef7fc6970c96fbaac7808050/data/human-gold). The [authors' license](https://github.com/jon-chun/cei-tom-dataset-base/blob/ef39daebccc0012cef7fc6970c96fbaac7808050/LICENSE) covers the data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the code under MIT. We turn each set of three ratings into vote shares, fit a classifier on 211 scenarios, and remove parts of the input for two [controls](training/cei.md). We don't publish the text or identify the raters.

The [authors' reanalysis](https://github.com/jon-chun/cei-tom-dataset-base/blob/ef39daebccc0012cef7fc6970c96fbaac7808050/reports/v2/REPORT_ANALYSIS_V2.md) explains how the original run lost answers. We use the corrected base question and [seven saved runs with structured answers](https://github.com/jon-chun/cei-tom-dataset-base/tree/ef39daebccc0012cef7fc6970c96fbaac7808050/reports/v2/rerun_constrained/schema) for evaluation only. The replay reads the template as text. It never executes downloaded code, trains on another reader's answer or republishes those answers.

[Zhou et al., section 4 and Appendix D](https://arxiv.org/html/2309.17249v3#S4) subtract each answer's average score across a batch. We [tested the idea](training/priors.md) on speaker, role and writer questions, using only earlier training inputs to estimate the average. We used no examples or weights from the paper.

## Which models read the same calls?

We collected [nine sets of answers in the first round](benchmarks/contrast/answers) and [seven on the new calls](benchmarks/replication/answers). The records list the requested model IDs, instructions, input checksums and missing runs. All the outside models saw the same twelve turns and final remark for each call. Their answers are for evaluation only. We trained on the writers’ labels for separate scripts.

The [writers](data/README.md#a-second-set-of-calls-tests-changes-to-the-binary-reader) and readers ran in separate sessions. The question files omitted the answers. We instructed Amp readers to use only the question file and check the format of their own responses. Those instructions did not enforce filesystem isolation. MiMo received the questions on standard input with tools disabled. The recorded checksums verify the inputs and answers, not the providers' internal model versions.

The comparison asks two questions: how many playful remarks did a reader catch, and how many serious remarks did it take seriously? We give those rates equal weight. Play includes jokes, teasing, sarcasm, pretend plans and playful exaggeration. A polite refusal can be indirect without being playful. We test indirect replies separately.

Each round has 141 playful and 133 serious remarks. Matching the class counts of a private benchmark does not reproduce its difficulty. We did not have the full recordings or answer key. Here, a scriptwriter chose the meaning in advance. No later reaction confirms it. Compare scores only within the same round.

The two rates have 95% Wilson intervals that treat each call as one independent observation. Six sessions using the same model wrote each round, so the intervals can understate uncertainty. For differences between models, the [scorer](training/calls.py) resamples the same calls for both readers and keeps related calls together.

## Qwen3.5 supplies the context reader’s text representations

We compared [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) and [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a). Their text decoders repeat three Gated DeltaNet blocks and one gated attention block eight times. The 4B decoder has 2,560 values per token, the 9B decoder 4,096. We use the text path only. The original pretraining examples are not included in these releases, so we cannot check them for overlap with the tests.

The local weights are the MLX community’s four-bit conversions of [4B](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit/tree/32f3e8ecf65426fc3306969496342d504bfa13f3) and [9B](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631). Both releases use [Apache-2.0](licenses/Apache-2.0.txt). [The loader](socialite/context.py) pins the revisions and verifies each downloaded file. [MLX](https://github.com/ml-explore/mlx) and [MLX LM](https://github.com/ml-explore/mlx-lm) use the MIT license. This repository does not redistribute either decoder.

We selected the 9B decoder and kept its weights fixed. Two [classifiers](training/readout.py) read its final non-padding token. The eleven-intent classifier uses blocks 27 and 30 and 13,938 labeled examples. The first playful-or-serious classifier used block 32 and 1,425 of those same examples.

The [follow-up experiment](training/replication.md) held the intent weights fixed. We compared seven ways to present the same 1,425 calls, including one that asks the decoder to describe the situation before judging the reply. We wrote the demonstrations in the `examples` prompt separately. Neither the demonstrations nor the local descriptions came from test answers. None of the readers stores the speaker’s words.

The [primary classifier](benchmarks/replication/selection.json) reads block 27 twice, once with two examples of changing context and once with a request to check the facts. One classifier reads the two sets of features together. The [separate experiment with a note](training/grounding.md) lets the same decoder write a short description of how the reply fits the conversation. The model discards the text after each reading. We froze both sets of weights before scoring the second round.

The [combined experiment](training/fusion.md) trains one classifier on both direct readings and blocks 20 and 24 from that same local description. It uses no other decoder or outside answers. We [froze the weights and inputs](https://github.com/softwarecorporation/socialite/commit/206e362ad835d3e7399e408608f3b6c86f5ab043) before evaluating [528 new calls from ten writing sessions](data/README.md#a-separate-test-for-the-combined-classifier). No outside model judged those calls. We knew both sets of outside results by then, so comparisons with them are replays.

The selected intent classifier also learned from 575 Tone pairs with the same reply and 575 Fig-QA comparisons chosen by a fixed hash order. These examples teach the model which side is more sarcastic or more figurative, without assigning a label to the other side. The [development score](training/contrast.md) went from 0.72872 to 0.72985 with that extra training signal. Both variants solved the same number of complete switches on `panel_dev` across three runs. The [small difference](benchmarks/contrast/tune.json) does not establish an advantage on new examples.

## The original ONNX experiment

Socialite v1 uses Pipecat’s Tone rc2 weights and an intent branch trained on 8,225 fictional English examples. It also saw 2,045 ambiguous replies with the preceding turn removed. Those replies reuse training text.

We tested Qwen’s predictions and two sets of published training comparisons before choosing the model. Here’s what changed on the 480 development examples. The numbers are mean [selection scores](training/protocol.md) across seeds 42, 43 and 44, not percentages.

| Training objective and extra material | Without Qwen | With Qwen |
| --- | ---: | ---: |
| Penalize the harder reading in a pair | 417.0 | 407.5 |
| Same objective, plus 444 playful contrasts | **417.5** | Not tested |
| Rank each label across a pair | 411.8 | 405.0 |
| Same ranking, plus 568 pairs of notes | 404.2 | 400.3 |
| Same ranking, plus 16,490 Tone and Fig-QA comparisons | 409.0 | 407.7 |

We [selected the recipe](benchmarks/selection.json) with the highest mean. Its half-point lead was small. The same recipe without the extra playful examples won on seed 42. We kept the preselected seed 42 for the published weights and used no test scores to make that choice.

The chosen ONNX branch uses neither Qwen targets nor the extra Tone and Fig-QA comparisons. Both ONNX readers use the same original Tone weights.

## Pipecat supplies the ONNX encoder and five predictions

The [Tone rc2 release](https://github.com/pipecat-ai/pipecat-tone/tree/9ac7bcda1c061d20a4466c46b2d3a3c3fab6bb20/releases/reader/rc2) uses a six-layer MiniLM encoder. The [implementation](https://github.com/pipecat-ai/pipecat-tone/blob/9ac7bcda1c061d20a4466c46b2d3a3c3fab6bb20/src/lab/reader/model.py) averages token states for emotion, intensity, and backchannels. Move and sarcasm also use four learned attention queries. The encoder reads the reply first, then the preceding turn. Socialite v1 retains those five outputs. Its added branch copies and fine-tunes upper layers and learns which tokens to read in each turn.

Pipecat's [student training record](https://huggingface.co/pipecat-ai/tone-models/blob/903e845254ec6705a94e94e6c4df1755cccd2894/data/reader/models/tonetext/tonetext-r3c-student-minilm-l6-seed2/result.json) lists 24,200,471 parameters, 1,111,319 training lines, and five Ettin-1B teachers. The [loader](https://github.com/pipecat-ai/pipecat-tone/blob/9ac7bcda1c061d20a4466c46b2d3a3c3fab6bb20/src/lab/reader/data.py) combines committee judgments with teacher distributions where a judgment is missing. It protects the preceding turn from dropout when the sarcasm depends on that turn. Socialite uses the released weights. It did not reconstruct or train on all 1.1 million lines.

The optional `--contrasts tone` experiment uses 8,732 pairs from the [published synthetic labels](https://huggingface.co/pipecat-ai/tone-models/tree/903e845254ec6705a94e94e6c4df1755cccd2894/data/reader/runs/tonetext/labels). The committee must agree unanimously on opposite labels. In 575 pairs the reply stays the same. The other 8,157 share a preceding line. Only the training partition contributes pairs. We exclude pairs that reuse either turn from Tone’s development or test sets. The loss asks the irony score to rise on one side. A negative sarcasm label alone doesn't say whether someone is joking, quoting, or speaking directly.

The [source checks](benchmarks/sources.json) found no numerical change in Tone's five outputs on the batches we tested. The final label can still differ: the intent branch can call a reply sarcastic even when Tone doesn't. On the 862 disjoint `flips` examples this caught four more sarcastic replies and added 21 false positives. The published reader trades precision for recall on that test.

[Daily's BSD-2-Clause terms](licenses/Tone.txt) cover Tone's model and its own data. The [MiniLM checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) uses [Apache-2.0](licenses/Apache-2.0.txt). Pipecat's third-party corpora retain their respective terms. This repository does not redistribute those corpora.

## Qwen3 supplied competing readings for the ONNX experiment

[Qwen3-1.7B Q8_0](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/90862c4b9d2787eaed51d12237eafdfe7c5f6077) is an [Apache-2.0](licenses/Apache-2.0.txt) causal decoder with 28 blocks, 16 attention heads and eight key/value heads. The [Qwen3 report](https://arxiv.org/html/2505.09388v1) describes about 36 trillion pretraining tokens for the family. The small models first learned from larger models' responses, then matched teacher logits on sequences the small models generated. We used the published decoder. We did not obtain its original training corpus or reproduce that training procedure.

[The teacher script](training/teacher.py) asks Qwen to choose one of eleven names, with a conversation and a note per class as demonstrations. The server runs locally, with reasoning disabled. It returns a distribution over the distinct first tokens of the names. This comparison measures that prompt and constraint, not Qwen's best free-form reasoning. The `--qwen` experiment softens the distribution with temperature eight and gives it 12% of the label weight. The other 88% comes from the original annotation with label smoothing. Neither ONNX reader needs Qwen at inference time.

We chose the prompt on training data. An earlier version asked for letters. It chose “I” on 3,237 of the 3,991 initial examples. On a balanced sample of 110 training turns the letter prompt matched 13 labels and the final prompt matched 50. These are prompt development results, not a test of either reader. We used [llama.cpp build 10150](https://github.com/ggml-org/llama.cpp/tree/dee2a846b) to run the teacher.

The final prompt agreed with the writer on 3,020 of the 7,337 training examples common to all finalists. It got both readings of 193 of the 1,933 identical-reply pairs right. These counts include the 22 demonstrations. We kept the authors’ labels, then tested whether the teacher’s alternative readings helped on development. The [selection record](benchmarks/selection.json) pairs each `+ teacher` run with the same recipe without teacher scores.

On the [1,104 held-out examples](benchmarks/test.json), the forced-choice comparison gave Socialite v1’s intent branch 775 correct answers and Qwen 493. Applying the same Tone sarcasm threshold to each raised those counts to 778 and 519. These numbers exclude abstention as an option. Socialite v1’s normal decision rule allowed it to abstain 110 times and scored 733 correct answers.

## Fig-QA distinguishes a metaphor from its paraphrase

The optional `--contrasts figures` experiment uses 7,758 distinct comparisons from the `train_xl` split of [Liu et al., *Testing the Ability of Language Models to Interpret Figurative Language*](https://arxiv.org/abs/2204.12632). [Fig-QA](https://github.com/nightingal3/Fig-QA/tree/fb638f847fb6ef0f336c6f6fd71a3a5311d0b48b) uses the [MIT license](licenses/Fig-QA.txt). We exclude a question group if its text or either ending overlaps Fig-QA development or test material. The model learns to rank the metaphor above the annotated paraphrase for figurative language. It never answers Fig-QA's multiple-choice question. The [source check](training/source_checks.py) also compares the metaphor with the wrong ending. If both scores are high, the reader may recognize a writing style without understanding the metaphor.

For either source, the trainer shuffles the comparisons and visits one fifth per epoch. Each full five-epoch cycle covers the complete pool once. The fit report records the number of distinct pairs seen by the selected checkpoint.

## Ideas we used without taking the data

[HIPO](https://aclanthology.org/2026.aacl-long.191/) separates what a sentence says from what its speaker wants. That distinction led us to pair direct answers with replies that imply a request or refusal. [PragReST](https://arxiv.org/html/2606.18624v2) tests interpretations by changing a premise. We wrote conversations in which one change to the setup flips the meaning of an identical reply, plus controls where the change should make no difference. We did not find a licensed HIPO training set to reuse. The [PragReST release](https://github.com/jihyung803/PragReST/tree/af69c6e021c52965ce895a97655dfaa76a749500) includes its generation code but omits the generated training corpus.

We kept the following sources out of the training pool:

* [PILAPS](https://github.com/JianiCao/PILAPS/tree/896376b64d6ef91ffe13deeb96eca621d3b4b0be) separates its code from its data. The [paper](https://arxiv.org/html/2611.25459v1) restricts original evaluation items to noncommercial use. Other items keep their upstream terms.
* [Titcomb's sarcasm classifier](https://huggingface.co/sennatitcomb/sarcasm-detector-json-joshi-gutenberg-final/blob/deec358dc08e067319a17380a401ab4d2898367e/README.md) has a model license. We could not establish provenance and separate training rights for [the dialogues](https://huggingface.co/datasets/sennatitcomb/sarcasm-sincere-sentences/tree/a4b96df4868b3025a61a9de48cf4da2ef2eba8ce).
* [IndirectRequests](https://huggingface.co/datasets/msamogh/indirect-requests/tree/9a06e685c89286eb2bb8026411d150532f86ccb3) annotates an implied value, such as a cuisine preference. A speaker can imply a cuisine while directly asking for a restaurant. Those annotations cannot decide our `indirect` versus `literal` distinction.

## Human study materials are evaluation only

[The transfer script](training/transfer.py) downloads the cited versions, verifies file digests, extracts English text, and pairs conditions. It omits subsequent reactions and speaker attributions that would give away the answer. The table records how we adapted the stimuli. No study author rated Socialite. The materials use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) except where indicated.

| Source | Comparison |
| --- | --- |
| Boux, Margiotoudi, Dreyer, Tomasello & Pulvermüller, [iCO-Eval2](https://osf.io/b9yeu/) | 33 negative replies from set 2, after a question they answer indirectly and one they answer directly. |
| Beck & Weber, [Context and Literality in Idiom Processing](https://doi.org/10.1007/s10936-020-09719-2) | 20 congruent idiomatic and literal sentence pairs. Exclude items 18 and 19 as in the study. Report high-literality items separately. |
| Jankowiak, [Normative Data for Novel Nominal Metaphors, Novel Similes, Literal, and Anomalous Utterances in Polish and English](https://doi.org/10.1007/s10936-020-09695-7) | 120 English metaphor and literal pairs. Also restrict to the 19 pairs that match on starting with “This” or “These.” |
| Țurcan & Filik, [An Eye-Tracking Investigation of Written Sarcasm Comprehension](https://doi.org/10.1037/xlm0000285), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 30 pairs across ten scenario families in appendices A and E. Keep the setup and identical remark only. |
| Thompson, Mackenzie, Leuthold & Filik, [Emotional responses to irony and emoticons in written language](https://doi.org/10.1111/psyp.12642) | Five criticisms and five compliments. Use the full-stop versions in each condition. |
| Filik, Ingram, Moxey & Leuthold, [Irony as a Test of the Presupposition-Denial Account](https://doi.org/10.1007/s10936-021-09795-y) | Nine identical remarks using “many” with two different setups. |
| Pfeifer, Mehl & Lai, [That was clever of you!](https://doi.org/10.58734/plc-2024-0014), [materials and ratings](https://osf.io/wxa7s/) | 14 pairs across eight context dyads in the “other” condition. Require the same remark once per condition, with mean irony below two and above two respectively on the 0–4 scale. |
| Kugler & Kuhbandner, [That’s not funny!](https://doi.org/10.3389/fpsyg.2015.01296) | Supplementary Table 1: the authors’ English translations of 48 humorous captions. Compare each with the description and separately with the rationalizing comment about the same picture. Use text only. The two comparisons reuse the same jokes. |
| Koudenburg, Greijdanus & Angelini, [The Individual and Social Benefits of Confronting Sexism With Humor](https://doi.org/10.1002/ejsp.70129), [preregistrations](https://doi.org/10.17605/osf.io/h2gts), [CC0](https://creativecommons.org/publicdomain/zero/1.0/) | Four situations from three studies. Keep the triggering remark or situation and compare the humorous and direct responses. Remove stage directions, laughter and speaker names. Study 2 used Italian videos; we use the English scripts. |

The 63 irony pairs reuse situations, and three papers share an author. Most labels describe experimental conditions rather than consensus on individual remarks. For humor, report the exact `joke` reading and a separate, broader `joke` or `sarcasm` count. The captions lack their visual context, and a serious reply can still express emotion. These controlled comparisons do not estimate accuracy on spontaneous dialogue.

We asked both 9B call classifiers to choose between playful and serious. Each cell below counts pairs where the reader got **both** answers right. The last column uses the unchanged eleven-way classifier. It compares the combined probability of joke and sarcasm with the probability of a literal reading.

| Study material | [First 9B reader](benchmarks/contrast/transfer.json) | [Socialite](benchmarks/replication/transfer.json) | Intent scores |
| --- | ---: | ---: | ---: |
| Ironic and sincere remarks | 23/63 | 41/63 | 52/63 |
| Humorous captions and picture descriptions | 22/48 | 27/48 | 30/48 |
| Same captions and rationalizing comments | 23/48 | 29/48 | 29/48 |
| Humorous and direct responses | 2/4 | 3/4 | 2/4 |

The two caption rows share all 48 jokes. Count them separately. The [replay instructions](training/README.md#check-the-external-materials) explain how to recover the counts from the original materials.

## What runs on the benchmark page

[Crepuscularity 0.16.5](https://github.com/softwarecorporation/crepuscularity/releases/tag/v0.16.5) compiles the transcripts, chart and paired examples for [Moonshine](https://github.com/softwarecorporation/moonshine). [Moonshine DOM 0.4.49](https://www.npmjs.com/package/@tschk/moonshine-dom/v/0.4.49) renders these views at build time. Its signals update the comparisons, filters and pagers in the browser. Both projects use the ISC license. The deployed bundle includes [Moonshine's notice](https://github.com/softwarecorporation/moonshine/blob/main/LICENSE).

The page uses the Latin variable fonts from [Inter 6.0.1](https://www.npmjs.com/package/@fontsource-variable/inter/v/6.0.1) and [Source Serif 4 6.0.2](https://www.npmjs.com/package/@fontsource-variable/source-serif-4/v/6.0.2). Their [Inter](site/fonts/inter-LICENSE.txt) and [Source Serif](site/fonts/source-serif-4-LICENSE.txt) Open Font License notices accompany the files. [Bun](https://bun.com/) builds the static site. [Cloudflare Workers](https://developers.cloudflare.com/workers/static-assets/) serves those files. Neither the model nor a text submission endpoint runs on the site.
