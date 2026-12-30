# Can the reader quote the original words more reliably?

The [original reader](attribution.md) abstained on 12 of 96 development passages. When we replayed those generations, eight used straight quotation marks where the author used curved ones. Those eight came from **one writer**. Even a perfect fix for their punctuation would not necessarily recover their meaning. The other errors included a paraphrase presented as a quote and a name that didn't appear in either turn.

This follow-up tests two changes on the same development set. Run it only if the [token-weighted fits](retention.md) fail to qualify. We do not change any reference, score, decoder parameter or decoding instruction. The [original qualification rules](attribution.md#how-a-candidate-qualifies) still apply. No test example informs the choice.

## Keep the source intact

Give the original decoder a copy of both turns with the four Unicode marks U+2018, U+2019, U+201C and U+201D replaced by their straight equivalents. Each replacement takes one character, so the character indices stay the same. Run the original exact parser against those inputs. For every valid quote, take the corresponding slice of the untouched final turn. For an owner other than the speaker, require exactly one original spelling among the matching mentions in both turns. Validate the entire list against the original turns once more. Keep abstentions. Never substitute words, ignore case, search nearby, use the previous turn for evidence or drop just the invalid part of a reading.

## Keep uncertainty about what someone meant

The [basis classifier](components.md) can promote an inferred feeling to a statement. Test a more conservative threshold for that change. Require a margin above **every** indirect example held out by writer in training, as well as above the original boundary. A tie stays implied. Keep the original cutoff for a proposed direct item and keep the original empty-passage threshold. This uses no new training labels. A stricter boundary might also leave plainly stated signals marked as guesses.

For each of the original and punctuation-normalized inputs, compare the unmodified generator, the passage veto, both existing classifiers, and both with the conservative boundary. Score the verified original signals and margins, not an assumed correction. Compute margins from the original source, even when generation used the normalized copy. Reuse the generator output on unchanged inputs. Compare all eight totals, including previously rejected controls. Rank the new alternatives in that order, breaking ties by the original [selection rule](attribution.py) first. Test qualifying candidates on the original 34 controls. The two fitted decisions are deterministic. Verify them from the training records and replay the selected reader on single passages before requesting new writing.

Report how many quotes, claims and abstentions changed, plus gains and losses by writer, both members of contrast pairs, and recognition of implied feelings, wishes and requirements. Check free-text readings for invented or overstated meanings. A development gain cannot by itself justify changing the default reader.
