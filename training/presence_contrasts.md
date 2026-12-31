# Does comparing questions help identify the right person?

Consider “I’d like an aisle seat. My partner can’t board without a ramp.” The second sentence supports a requirement for the partner. A classifier could combine the person from one sentence with the requirement from the other. Counting wishes and requirements alone won’t detect a swap.

Run only if the independent, joint and partially shared fits all fail to qualify. Use only the six existing readings of each exchange. Never compare it with the other version of its reply at prediction time. Keep the earlier four folds, inputs, thresholds, optimizer, penalty and label order. This comparison adds no decoder runs and no supervision.

Arrange each reading in a table of three kinds and two owners. Split every feature, including the answer score, into four terms:

1. The mean of all six questions for the exchange.
2. The mean for this kind minus the overall mean.
3. The mean for this owner minus the overall mean.
4. The part left over after subtracting those three from this reading.

Their sum is the original input. The first three terms alone can distinguish a wish from a requirement, and the speaker from another person, but cannot preferentially assign just one kind to the other person within an exchange except via the six fixed offsets. The last term allows the evidence for an owner to vary with the kind. The candidate gives each term a separate weight vector shared across all six questions. Standardize the hidden features and answer score within each term using the training passages alone. Divide each group by the square root of its width times the number of groups, with both factors inside the root. Compare against the shared fit and a fit without the last term. No search over combinations or penalty values. Reconstruct each feature and gradient independently and verify that swapping either role or kind swaps corresponding features.

On the 640 held-out training predictions, require more complete sets than both controls, no fewer complete pairs, matched wishes or requirements, and no more false additions or role swaps than either. Count the same outcomes separately on the 96 and 34 development passages. To advance, require all these comparisons on combined development counts too, plus every original development condition against `signals`, raw and calibrated answers. Report either outcome. A gain here still needs new, independent, sealed writing and cannot identify a specific individual, supply evidence or change memory.
