# Is the person asking for something the person it is for?

“I need to reserve a ground-floor room for my aunt. She can’t manage the stairs.” A booking task falls to the speaker, but the accessible room is for the aunt. A reader can quote the request correctly and still miss that difference.

## Ask about the recipient, not the messenger

Read one final message and the previous turn as JSON. Choose the speaker, someone else, both or neither. Count current wants and requirements together. If a speaker wants one thing and another person needs something else, both roles count. This question can’t identify a particular person or distinguish a preference from a constraint. Keeping all four answers, including neither, lets the reader reject a false premise. A separate experiment [asks six questions](presence.md) and tests the distinctions this one leaves out.

Fit one four-class linear classifier on all 640 [fictional training exchanges](presence.md#learn-from-fictional-training-exchanges-only). Collapse their annotations to two bits: any wish or requirement for the final speaker, and any for another person. Use no human negotiations, test examples, other models' answers or private notes in training. Train no new decoder. The candidate combines the normalized hidden state after block 26 of the frozen 4-bit Qwen3.5-9B and its four answer logits. Subtract each row’s mean logit. Save the normalized state as 16-bit floats before fitting, but keep the answer scores in 32-bit floats. Verify the prompt boundary for every choice. Check an example from each chunk against a separate forward pass.

Use the [scene classifier's](scene.py) feature scaling and double precision optimizer with unit penalty, no search. Compare the candidate with the same fit on the answer scores alone, the same fit on the hidden state alone, the untrained choice and the original `signals` answers reduced to the same roles. Treat an abstention as a miss even for neither. Also report the six-question classifier's results after the same reduction. Neither a score nor a prediction supplies evidence, changes memory or authorizes an action.

## Check development before testing on new writing

Use the same two known panels of 96 and 34 exchanges as the [six-question study](presence.md). Keep both sides of any identical final message together. Report all four reference roles and count complete matches, correct pairs, false additions and swaps between the two exclusive roles. A false addition counts each claimed role absent from the reference. Also score inputs on which `signals` returned a valid answer. A gain concentrated on abstentions does not mean the reader can distinguish the roles better.

To advance, the joint classifier must beat `signals` in total matches and complete pairs, match it or do better on its valid answers, and have no more swaps or false additions. It must match or beat the other four readers on total matches and pairs. At most one fewer match than `signals` is allowed on either panel. Do not promote a different answer after seeing the results. A pass justifies a new independent test. Don't retry a failed setting on development or use a negotiation benchmark to choose the wording.
