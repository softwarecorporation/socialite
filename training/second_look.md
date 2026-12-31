# Can a narrower question recover a missing role?

The [recipient classifier](recipient.md) did worse than `signals` where the latter produced a valid reading. It did recover all 13 missing answers in development. That is a reason to test a **different use**: ask only when there was no answer. We do not advance the failed classifier as a replacement, reassign a single valid reading or change any prompt, weight or threshold.

## Keep failed input checks separate from abstentions

Reuse the [160 exchanges](../benchmarks/affect/passages/) and [192 human role-play turns](../benchmarks/affect/beneficiaries/). The earlier results are known. The recipient fit used only the 640 fictional training examples. This is a diagnostic on two reused sets, not another blind test. Both datasets ask about the speaker and somebody else, but one describes wishes and requirements and the other labels arguments in a negotiation. Never pool them.

Read only the 9 and 62 parser abstentions, respectively. Keep the earlier turn and the exact four-way question, decoder and joint fit. Do not retry the 15 rejected inputs or shorten them. The comparison is restricted to roles: neither, speaker, someone else or both. Count any unfilled answer as a miss. A filled role lacks the quote, person, kind and explanation required for a `signals` response. It cannot turn an abstention into a recorded claim.

Compare recovery with the same question without training, the state-only and score-only controls, retrying the original reader without context and always choosing either the speaker or neither. Show the number right among missing answers, wrong roles added, complete matches on the entire set, and separate counts for each true role. On fiction also project the first responses of the revised reader and all seven outside readers onto the same four roles. They attempted a harder task. Don't equate their full-passage score with these role counts. Do not send any human text to outside readers. Publish aggregate counts only for negotiations.

Require at least 80% right on **each** set of missing answers, more matches than each simple retry, and at least half of the human other-person arguments recovered among abstentions. This check can only motivate a fresh test. No change to the public command or evidence rules follows from it.
