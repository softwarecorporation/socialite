# Does the same line support a different person or a different claim?

Suppose a courier says, “I’d like a lift. My colleague can’t get home without one.” A lift is a wish for one person and a requirement for another. A question about either claim alone can pick up the other person’s words. We want to know whether comparing the possible readings helps us check one specific quote, even when there’s no alternative conversation to compare it with.

The [earlier test](ownership.md) ranked the right context above the wrong one in 192 of 222 cases, but accepted just 79 supported claims. Asking for a [yes or no](confirmation.md) on the entire proposed claim and [removing the previous turn](context_delta.md) both failed. This time the comparison stays inside a single exchange. The reader sees no counterfactual reply or alternate question from the writer. The [six-question study](presence.md) tried to predict every signal at once. Here the existing generator has already proposed a person, a kind and a quote. We only decide whether to allow it to call a previously implied signal stated.

## Give the same decoder three competing scores

Keep the exact [support question](ownership.py) and its normalized block 26 state. Reuse the separate [six questions](presence.py) from the same decoder. For each take the score of Yes minus the score of No. Use the one for the proposed person (speaker or someone else) and kind (feeling, wish or requirement). Take its difference from the score for the other role with that kind. Also take its difference from the **larger** of the two scores for other kinds with the same role. A high score for another answer is evidence to weigh, not a veto. Several answers can be right. The six scores alone cannot distinguish two named people. Only the support question includes the actual name and quote.

Use the [same 222 contrasts](ownership.md), keeping all 70 unchanged claims out of training and calibration. Keep the same 16 nested writer splits, optimizer, penalty for a width of 4,096, and false-acceptance rule. Reproduce the existing support fit and compare three further fits:

* Use only the three scores described above.
* Use the support state and only the first score.
* **Candidate:** use the support state and all three scores.

Standardize on each training fold only. Split the input weight equally between the state and the score group when both are present. Within each group divide by the square root of the number of coordinates. Do not select a different penalty, cutoff or combination after scoring.

## Refuse to trade an owner error for a higher count

Require every [original check](ownership.md), including acceptance of at least 111 supported claims. Against both the support state alone and the state with the single score, require more pairs with both decisions correct, at least as many such pairs where the person changes, no additional false accepts in total, and at least as many accepted unchanged claims. Also require no fewer complete pairs than the scores alone. Report 10,000 paired draws of whole writers with the original seed. These are checks on the training set using held-out writers, not new test results.

Keep the original 96 development passages and 34 controls. Use the earlier proposal list and allow a promotion with context only above the calibrated boundary. The original requirements include **zero unmatched contextual upgrades** on both panels. Show every control whether or not the training checks pass. Only the candidate can advance. The [fresh writing](exam.md) and [independent review](interpretations.md) requirements remain in force. No new permission to save a claim follows from this score.
