# A second blind reading

Seven of the nine [original routes](../../contrast/answers/README.md) returned all 274 decisions on a second set of fictional calls. File stems identify the same routes as in the first round. Both Gemini routes hit a usage limit before providing answers. We leave those cells empty. The new history pairs are a local diagnostic only.

Each route received one anonymous session. We reused the original question, offered no later reaction, and showed no answer key, group names or class counts. Amp sessions could read chunks, write decisions and check the file format. MiMo ran through OMP without tools. We checked the case numbers and recorded the responses before choosing the next classifier. We never used the answers to teach it.

From the repository root, `python -m training.calls --questions --split replication/calls` prints the input. Its SHA-256 with UTF-8 and LF endings is `60ec003f15064c59075b8c9458496d6d845d7f3a1afb3d8bb0a8f9df648cbab0`. Each file has one line per question, in order. `J` means playful and `S` means serious.
