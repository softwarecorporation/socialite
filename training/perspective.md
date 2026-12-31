# Can the reader put itself in someone else's place?

Two cyclists reach a checkpoint. One was afraid the gate would shut and gets through just in time. The other has just set a personal record. Both had a good day. Calling them both happy misses the difference between relief and pride.

The [paired reader](scene.md) uses information from the other person's question. That may help when one person benefits and the other loses, as in CHIARO. On [new pairs](together.md) the same approach failed to show a clear gain. Here we ask twice about **one** person. The reader never gets the other person's scores, the reference polarity or a list restricted to that polarity.

## Keep the person fixed and change the point of view

Use the frozen 4-bit Qwen3.5-9B and all 100 official validation scenes. Keep the original scene and two roles. First ask what the named person feels. Then ask the model to take that person's place. The final question and the response prefix name the target in both versions. Only the point of view changes. Both prompts list the same ten names with the same letters in alphabetical order. Ask for one answer without prescribing the format. From the same prefix, compare the letters and the corresponding names. These are restricted scores, not a transcript of what the decoder would have written.

Score each complete candidate, including the leading space, with the mean of its token log probabilities. Check that appending it preserves all original prompt tokens. Score all continuations of a split word. Never substitute a synonym or use its first token alone. Use no prior correction. Break ties by alphabetical label order. Record ties, token counts and how many unrestricted top tokens actually start a name or a letter.

[D'Avenia et al., Table 2](https://ceur-ws.org/Vol-4315/paper22.pdf) found that asking from the speaker's perspective helped Gemma-3-4B on enISEAR but hurt it on GoEmotions. [Meinert et al., Table 3](https://journals.flvc.org/FLAIRS/article/download/141818/147062/292978) found no consistent advantage from first-person phrasing. Neither study isolates two people in a shared scene. We use the same decoder for every question and don't use their data.

## Decide which comparison counts before seeing the answers

The candidate takes the mean of the two sets of **word** scores for the same person. Average the letter scores separately as a matched control. Also report both single perspectives for each format. Compare with the original direct answer, the earlier question with a blank answer and a repeated name, and the trained paired reader. For every method count individual reactions, scenes with both answers right, reversed roles and cases where the two answers are the same. Use ten-way macro F1, including all ten classes. Keep both people together over 50,000 paired draws, as in the [original comparison](scene_score.py).

To advance beyond development, require more complete scenes and higher macro F1 than both earlier direct questions, at least as many scenes and as high a macro F1 as either word question alone and the two-perspective letter control, and no more reversed roles than the trained paired reader. Require a positive ordinary 95% lower bound for the macro F1 gain over the original direct question. Do not claim that either viewpoint alone helps without a separate paired comparison. No other control can advance.

If the candidate passes, freeze the scores and replay the exact rule on the 100 CHIARO test scenes without hints and the 40 earlier fictional pairs. These are secondary checks. The existing paired reader remains the primary CHIARO result. Require an improvement against it on complete scenes and macro F1, and on complete fictional pairs, with no decline in complete scenes for either sign condition. A claim of transfer to new situations still needs fresh writing after the rule is fixed. Neither outcome changes the free-form reader or licenses saving an interpretation.
