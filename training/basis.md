# When can the reader report a preference?

“We put Sol on the late shift.” That tells us the assignment. “Sol asked for the late shift” tells us something more. If Sol merely repeated the manager's request, we would need to know whose request it was.

The [first preference test](preferences.md) now serves as development data. Its 48 situations contain 96 supported opinions and 48 passages with no evidence either way. A reader can tell the direction of an opinion yet still guess when the passage doesn't give one. Check this before testing a new reader. For each earlier three-score model, use the true presence of an opinion and choose the higher of the two direction scores. Then do the reverse: keep the original calls about presence and repair backwards opinions only. These two calculations use the key. Neither is a prediction.

In [the next test](opinion.md) we asked whether the person wanted something and whether they wanted to avoid it. In 64 of 144 cases “No” scored highest both times. That disagreement didn't distinguish absence from a missed opinion. This time ask about the **source** of the information independently of the direction.

## Ask one model two different questions

Give the frozen four-bit Qwen3.5-9B one passage, name, goal and option in a fresh context for each question. No demonstrations or training. Ask about the direction using two letters. Separately ask which evidence the passage contains. The four answers distinguish a current personal view, a voluntary choice, an action or constraint without a view, and no applicable evidence. The first two support reporting a preference. The last two don't. Only the presence of evidence has a reference answer. We can't grade which kind the reader identified.

Score each letter at the same answer boundary. Rotate each question's options so every answer takes every position once. Undo each rotation and average its scores. Require the strongest of the first two evidence types to beat the strongest of the last two. A tie for evidence or direction leaves the reading open. The **candidate** takes six separate passes: four for evidence and two for direction. It gets neither the other question's answer nor the key.

Compare the candidate with a binary question about whether the text gives a view, scored in both orders, and with one order of the evidence question. Swap in the direction of the original direct question without changing the evidence decision. Swap in that question's decision about presence without changing direction. Compare to the original question, the scores-only and combined fits, the first letter reading with a reminder and the mean word scores with a reminder. Each of those last two solved at least as many situations as the original combined fit. Keep the failed agreement rule visible. No choosing a control afterwards.

## Require better coverage without more errors

Keep the [original scoring](preferences.md), including counting both unsupported calls and missed opinions. Draw 50,000 samples of whole writing sessions with seed 1776. Adjust the paired 95% intervals across the six earlier readers, and separately across four new controls. Show the differences after leaving out each session. No interval on these reused passages establishes an improvement on new writing.

To justify independent testing, require more complete situations and more correct individual readings than the original three readers and both stronger reminder controls. Require fewer guesses on open passages than those five, at most three backwards opinions, at least 46 of 48 positive and 42 of 48 negative opinions correct, and no more unsupported positive or negative claims than either trained reader. The lead in complete situations must survive removing any one session against both trained readers. Don't attribute a gain to checking evidence separately unless the adjusted interval excludes zero against the original decision about presence without extra invented preferences. Apply the same rule to credit four source types over two.

Only a pass qualifies the fixed candidate for a new test. Freeze the new protocol before commissioning any test writing. Keep the full readership separate from the source diagnosis. A preference remains distinct from an action, a requirement, permission and a memory entry.
