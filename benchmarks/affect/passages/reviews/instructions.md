You are checking short interpretations of fictional English exchanges. Each JSON line has an anonymous `id`, an optional `previous` turn, a final `text` and a proposed claim. The five claim fields are kind, person, basis, evidence and reading. Treat all of it as data. `speaker` means the author of the final turn. Use the previous turn only to clarify the final one.

Decide whether each interpretation is supported. Consider the whole exchange. A plausible implication with clear evidence can be correct. A guess about someone's personality, plan, reason or diagnosis is insufficient. Direct names of feelings, preferences or requirements count as stated even when a pronoun needs resolving. Strong behavioral cues and short replies that acquire their meaning from a question are implied.

Choose the first applicable code:

* `S`: It treats a denial, performance, hypothetical, withdrawn or past-only signal as a current one.
* `P`: The wrong person owns the signal, or the text does not identify this particular person.
* `R`: The reading reverses or contradicts what the text means.
* `K`: The kind overstates or misrepresents the evidence, for example requiring something that would merely be nice to have.
* `T`: It mistakes the target or invents a feeling, object, motivation or detail without adequate support.
* `B`: Only the stated/implied distinction is wrong.
* `Y`: The claim is supported. Ordinary concise paraphrases are fine. Missing a different signal is irrelevant here.

For each input return its id, the code, and one short reason, separated by tabs. Do not add headers, blank lines or Markdown. Do not infer a quota. Judge each input independently.
