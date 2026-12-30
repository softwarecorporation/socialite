# What changes when a call is described as playful?

Take the same exchange twice. In one version, tell Socialite that A is being serious. In the other, tell it A is being playful. Ask whether the conversation supports that reading. The [prompt](../socialite/context.py) changes by exactly one token. Can that change distinguish a real request from a joke better than the original examples and fact check?

## Compare five readings with the published classifier

Use the existing 9B decoder. Take the normalized state of the last prompt token at block 27. Process each exchange alone, with no generated text. Call the two states S and P. Compare S, P, their average, the difference P − S and the concatenation of S and P, in that order. A win for S or P alone would favor a different prompt. Only attribute a gain to the difference if it beats both single prompts and their average.

Use the same 1,425 training calls, 368 development calls and [160-call screen](../data/matched/dev.tsv) as the matched experiments. Reproduce the original classifier with its original training batches first. For each alternative, transform the states before standardizing them. Use only the fitting rows for centering, scaling and class frequencies. Keep the loss, dropout, optimizer and temperature grid fixed. Check that folding the sum or difference into the weights preserves the probabilities and every decision.

## Decide without test calls

Use the [matched 60/40 score](matched.md#score-each-change-against-the-same-control), including the second fit that leaves out six writing sessions. Choose the highest mean over seeds 42, 43 and 44. Keep the first exact tie. Against the original classifier require all of the following:

* Gain at least 0.005 on the mean score and win on at least two seeds.
* Solve at least six more complete pairs and swaps in total across the three seeds.
* Lose at most three correct answers in total on the 128 individual development calls.
* On the separate 160 calls, lose no correct answers overall or on the 40 sarcastic examples. Allow at most three more serious errors across the seeds.

Stop on failure. None of these scores measures performance on new calls. Before an independent test, freeze a qualifying recipe and five sets of weights, keeping seed 42 primary. Keep the eleven-way classifier unchanged. Both outside rankings and the earlier combined-reader test count as replays. A default change needs an independent gain.

## Reproduce the comparison

Use the two [Python environments](README.md#replay-the-call-and-intent-comparisons) and the original 9B training states for `examples` and `evidence` at block 27. The [matched-call instructions](matched.md#repeat-the-experiments) give the extraction commands.

```sh
"$M" -m training.matched extract readings
"$P" -m training.matched compare readings
```

The [extractor](readings.py) checks the one-token change and saves batches of 64 individually processed calls. Each block records the prompt digest and decoder layer. The comparison writes the six sets of predictions to `.cache/matched/readings.npz` and the scores and selection checks to `.cache/matched/readings.json`.
