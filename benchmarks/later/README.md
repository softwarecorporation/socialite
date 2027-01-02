# Four more readers on the same calls

Grok 4.7, Muse Wonder 1.0 and DeepSeek V4.1 Flash completed both rounds in later sessions. Gemini 4 Hydrogen completed the second. **Each scored above Socialite on the calls it read.** These are replays of public scripts. They can't show that a reader would recognize a joke it hadn't seen before.

We kept [the first nine results](../contrast/answers/) and [the next seven](../replication/answers/) intact. Each new session received the original anonymous question packet. We checked both files against the original hashes and reconstructed every question from the published data. Each call has twelve lines of dialogue, one final remark and no later reaction. Readers marked the last line playful or serious. Seven new sessions supplied 274 distinct, valid answers each. Gemini 4 Neon hit a usage limit before answering the second packet, so it has no score there.

## The first round now has all twelve readers

Socialite identified 113 of 141 playful remarks and 125 of 133 serious ones. The average of those two rates was **87.06%**. All twelve outside readers got 28 of Socialite's 36 mistakes right. Socialite got none right that all twelve missed. The two Gemini readers and GPT-6.2 Astra got every answer right, leaving ten distinct sets of answers.

| Later session | Playful /141 | Serious /133 | Average | Only Socialite right | Only other right | Socialite minus other, adjusted 95% interval in points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Muse Wonder 1.0](https://socialite.tsc.hk/?test=first-calls&against=muse-wonder-1.0&show=different#call-controls) | 139 | 132 | 98.91% | 2 | 35 | −11.85 (−16.99 to −6.72) |
| [DeepSeek V4.1 Flash](https://socialite.tsc.hk/?test=first-calls&against=deepseek-v4.1-flash&show=different#call-controls) | 140 | 131 | 98.89% | 2 | 35 | −11.83 (−16.97 to −6.69) |
| [Grok 4.7](https://socialite.tsc.hk/?test=first-calls&against=grok-4.7&show=different#call-controls) | 136 | 131 | 97.48% | 6 | 35 | −10.41 (−15.55 to −5.28) |

## The second round used different scripts

Socialite identified 106 playful remarks and 119 serious ones for **82.33%**. All eleven outside readers got 38 of Socialite's 49 mistakes right. On every call that Socialite got right, at least one outside reader agreed. Grok 4.7 and GPT-6.2 Astra made the same single mistake. Gemini 4 Hydrogen got all 274 right.

| Later session | Playful /141 | Serious /133 | Average | Only Socialite right | Only other right | Socialite minus other, adjusted 95% interval in points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Gemini 4 Hydrogen](https://socialite.tsc.hk/?test=calls&against=gemini-4-hydrogen&show=different#call-controls) | 141 | 133 | 100.00% | 0 | 49 | −17.67 (−23.41 to −11.94) |
| [Grok 4.7](https://socialite.tsc.hk/?test=calls&against=grok-4.7&show=different#call-controls) | 140 | 133 | 99.65% | 1 | 49 | −17.32 (−23.06 to −11.58) |
| [Muse Wonder 1.0](https://socialite.tsc.hk/?test=calls&against=muse-wonder-1.0&show=different#call-controls) | 139 | 132 | 98.91% | 2 | 48 | −16.59 (−22.33 to −10.85) |
| [DeepSeek V4.1 Flash](https://socialite.tsc.hk/?test=calls&against=deepseek-v4.1-flash&show=different#call-controls) | 132 | 132 | 96.43% | 7 | 46 | −14.11 (−19.84 to −8.37) |

## What the gaps measure

We kept Socialite's saved decisions and compared each model on the same calls. Each of 10,000 draws resamples playful and serious calls separately with replacement. Every reader in that round gets the same draw. The 95th percentile of the largest absolute change in a gap sets the interval width for all comparisons in that round. The [results](scores.json) include the adjusted intervals for the earlier readers too. Intervals cover variation in the scripts, not changes to hosted models.

We also left out each of the six writing sessions in turn. Every outside reader stayed ahead, by 6.25 to 14.29 points in round one and 9.40 to 19.91 points in round two. These ranges describe sensitivity to the writers, not statistical intervals. The sessions share a model family.

Socialite read one call at a time. The new readers could see other calls in their packet. We withheld the keys and asked them to use only the packet. We couldn't enforce filesystem isolation or verify the provider's internal version and compute budget. Neither these answers nor the earlier rankings contributed training examples. The paired calls and reply swaps are separate exercises.

[Inspect the later answers](answers/) · [Check the arithmetic on CPU](../../training/README.md#check-later-answers-to-the-same-calls) · [Read the original comparison](../../README.md#was-the-last-remark-playful-or-serious)
