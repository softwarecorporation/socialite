# What changed for the person in the story?

The event-first [reader](stakes.md) found the right event in 92 of 96 stories. It chose the intended feeling in only 73. Consider a letter cancelling an audition. For a dancer who hoped for a place, that closes a door. For the one who agreed to audition under pressure, it removes a burden. Can the reader distinguish those reactions if it sees a description beside each name?

Use the same 48 pairs as **development**. Reproduce the event-first reader's original question about the event, its answer order and the event it chose, including every mistake. Never give it the intended event or the other version of the story. When asking about the feeling, change how we present the same six choices. Keep the local 9B decoder, quantization, question, system instruction, text and letter scores fixed.

## Separate the words from the descriptions

Compare the feeling name, an account of what changed for the person, and the name with that account. The descriptions are fixed for every story. Use six cyclic orders starting with the published order. Rotate the scores back to the first order before averaging. Choose the first maximum in that order. Verify the scores for names alone in the first order against the saved event-first answers, including ties.

Only **names and descriptions averaged over six orders** can advance. It takes one event question and six reaction questions. Also report the result for the first order alone. For a control without the event hint, ask about the feeling using the whole story but don't tell the model which event it picked. Keep its event answer when scoring the pair. For a control without the opening, use only the ending for *both* questions. The latter must give identical answers for both versions. No fitting, outside answers, example stories or dictionaries enter the reader.

## Score the whole pair

Require both feelings and both events. Keep the [original counting rules](stakes.py) for individual answers, complete stories, unnecessary changes, writing sessions and kinds of change. Compare the candidate with the three published readers (first answers, event first, and both directions combined). Compare separately with the five controls (names, descriptions, first order, no event hint, no opening). In each family use 50,000 common draws with replacement of the eight whole writing sessions, seed 1776. Report the ordinary and Bonferroni-adjusted 95% intervals for each paired difference. Drop each session in turn as a second check.

Before commissioning new writing, require at least 36 of 48 complete pairs, 82 of 96 complete stories and no more unnecessary changes than the original event-first reader. Require more pairs and more stories than each published reader and the matched names control, with a positive lead in pairs after removing any one session. Only credit a component with an improvement here if its adjusted lower bound exceeds zero against the corresponding control. Don't substitute a winning control. A pass qualifies this reader for an independent test. It doesn't change `signals`, demonstrate an advantage over a hosted model or show how any actual person felt.
