# How we test the next reader

The first reader lost 30 answers to the simpler one on the [original test](../benchmarks/test.json). Of that difference, 26 answers came from the `literal` class. Forcing an answer from the intent head left a gap of 33. The first reader also solved 15 fewer pairs where the same reply changed meaning. We know these results, so repeating that test is a regression check. New examples decide whether the change generalizes.

## Two questions need separate tests

1. What does the speaker mean? Use eleven labels on new exchanges and notes. Count an abstention as a miss. Compare the released behavior, the top choice before abstention and the number of pairs where the reader got **both** meanings of the same reply right. Count a false `literal` separately. Keep unchanged replies, crossed scenarios and standalone notes in the overall score, and report them separately.
2. Did the speaker mean it as said? Give every model the same twelve preceding turns and the next remark. Show no later reactions. Use one binary answer for each of 274 original scripted calls. Count `joke` and `sarcasm` together, opposite `literal`. Report the fraction of 141 jokes caught, the fraction of 133 serious remarks recognized and the average of those fractions. The average decides this comparison. Guessing the same answer throughout earns 50%.

The second question restricts the possible readings. A model that returns eleven probabilities can choose between the sum for `joke` and `sarcasm` and the score for `literal`. Use the same procedure for both original readers. Report the reply-only control and a final-turn-only context control separately from full context. Report any dedicated binary head as such. Never use this forced choice to infer that a speaker consented, made a commitment or wanted a fact saved.

### Can the model use an earlier turn?

Keep an extra diagnostic separate from the 274 calls. In 80 pairs of calls the target and at least the last four preceding turns are identical. One reading is serious and the other playful. Report balanced accuracy and how often the reader got **both** readings right. A deterministic reader that sees only the shared ending can score 50% and cannot solve a pair.

Give each external reader two independent sessions with one side of each pair per session. Choose the side by a hash of the group ID and order each session by a hash of the history. Publish the two sets of decisions in sequence, without ever giving a session its counterpart. Resample whole pairs for the paired interval on this diagnostic. Keep all cases regardless of whether models agree with their author.

## Keep the comparison blind

Separate writing sessions supply training, development and evaluation material. Each writer gives the intended reading. Authors have no access to predictions or one another's examples. Check each complete setup and target for overlap by normalized text and by token IDs. Resolve collisions and token limits before scoring. Keep every scenario intact. Use no real calls or private notes. Shared model families can create shared stylistic cues. These tests measure written English in invented situations, not how people label their own speech.

Choose the architecture, training recipe, checkpoint and decision rules on development data only. Record weights and input digests before opening the new test results. Use seed 42 for the primary run. Repeat the final recipe with seeds 43 through 46 to check stability. Never switch the packaged seed after scoring. Keep the old graphs, decisions and selection record available. If a follow-up uses a revealed result, evaluate it on a new holdout before claiming a gain.

For the binary comparison, shuffle the calls once. Give other models identical, anonymous inputs without group IDs, answers or class counts. Ask for predictions only. Record the exact question, execution method, version, response coverage and individual decisions. Reject incomplete runs from the ranking. Do not train on any model's answers to the test. Do not combine published results on different material with results from these calls.

## What would count as better?

Compare both original models on the same examples. Require a positive 95% paired interval for the eleven-label accuracy change and more complete context switches against each. Also check the original 1,104 examples, error types, calibration, coverage, and variation across fits. Report any cost in false literal answers even if accuracy rises. Keep results on human research materials separate from scripted conversations.

Use 10,000 paired bootstrap draws. For eleven labels, sample whole scenarios within each writing source. For binary calls, resample the same call indices for both models within each class. Report the paired interval for the difference in balanced accuracy. A higher point estimate alone cannot establish a clear lead. Comparisons with multiple external models are descriptive. No result on these examples establishes superiority on a separate, private benchmark.
