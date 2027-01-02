# Reading the words twice didn't improve the classifier

The 9B model already reads the whole comment. We tested whether counting words, adjacent pairs and pieces of words could correct its 28 emotion scores. The correction recovered five more complete sets on comments with several labels, on average. **It lost about 53 complete sets across all comments.** We kept the original reader.

## The correction lowered average precision in all three runs

These are means over three training seeds on the same 5,414 GoEmotions validation comments. The text-only control is a single fit. Macro F1 and mean average precision give each label equal weight. Micro F1 pools all decisions. We show those scores out of 100. The last two columns count comments with every label right.

| Reader | Macro F1 | Micro F1 | Mean average precision | Complete /5,414 | Several labels /878 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 52.19 | 58.20 | 51.28 | 1,962 | 144 |
| Text counts alone | 48.01 | 54.48 | 44.10 | 1,722 | 148 |
| Correction with shuffled text | 46.46 | 53.05 | 44.54 | 1,664.7 | 113.3 |
| Correction with words and pairs | 52.35 | 57.83 | 51.16 | 1,962 | 146.3 |
| Correction with words, pairs and pieces | 52.05 | 57.10 | 50.69 | 1,908.7 | 149 |

The full correction beat the shuffled control. Against the original, its macro F1 rose in two runs and fell in the third. Its average precision fell in all three. Dropping word pieces didn't restore average precision across runs. The [rule set before training](../../../training/lexical.md) required gains in both measures, so we stopped before the test comparisons. These validation scores don't rank Socialite against other models.

The [training instructions](../../../training/README.md#check-whether-the-same-words-help-a-second-time) reproduce the [aggregate scores for each seed](comparison.json). We keep the comments, vocabulary, feature identifiers and coefficients out of the repository.
