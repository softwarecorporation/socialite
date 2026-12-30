# Does the reply change which facts matter?

The two statements “The red one works” and “The blue one works” can mean opposite things in the same conversation. If the circumstances change, both readings can reverse. An additive score for the circumstances plus a score for the words cannot capture that pattern. Socialite’s two prompt states can already encode it. This study tests whether the classifier can find the relation more easily if we give it products of two sets of coordinates.

## Separate the two kinds of changes

Use the [95 training swaps](../data/contrast/crosscalls.tsv). They are the only four-call training groups and remain in both the full and reduced training sets. Use the same two block-27 states as the released reader. Each call has 8,192 coordinates. Never use a label to orient a difference or choose a direction.

Within one group let A and B describe the same reply in two conversations. C and D describe a second reply in those conversations, in the same order. Compute two vectors:

* History: the mean of A and C minus the mean of B and D.
* Reply: the mean of A and B minus the mean of C and D.

Normalize each difference to unit length. Take the first 32 right singular vectors of each 95-row matrix without centering it. Subtract the average of the 380 training states from each input, project onto the two sets of directions, and append the 1,024 pairwise products to the original 8,192 coordinates. These directions need not capture only history or only reply. Topics and writing habits could also influence them.

Compare three fits in order. First reproduce the published reader. For the second, interchange the history and reply differences in 47 of the 95 groups before taking the singular vectors. Select the first 47 entries in a NumPy permutation of the groups with seed 907. The shuffled control keeps the same calls, topics and feature count. For the last fit use all the differences in their original roles. Use identical dropout draws for both enlarged inputs. Keep the optimizer, training statistics procedure, regularization and temperature grid fixed.

## Decide before measuring new calls

Repeat the [matched screen](matched.md#score-each-change-against-the-same-control), with full and reduced fits for seeds 42 to 44. Require all [seven original checks](readings.md#decide-without-test-calls) against the released reader. Also require a higher mean score than the shuffled control. On the 40 development swaps, require an average of at least three additional complete scenarios over **each** control after full training. With six writing sessions omitted, still require more complete swaps than either control over the three seeds. For each training size, require that the mean log loss on the 368 development calls and on the separate 160-call screen does not exceed the corresponding mean for the unmodified reader.

Only the unshuffled fit can advance. Keep the first qualifying experiment. A failed check leaves the fresh test unscored. Either way, report every condition and leave the eleven-intent classifier alone. Neither outside ranking may select a model.
