# What the KVDeck coding experiments tell us

**Can the model write working code?** Start with [five Python problems](quality5/RESULTS.md). The model wrote a function, and we ran it on inputs it had never seen. KVDeck solved all five after the judge removed Markdown code boxes. Stock Flare solved four. One more problem would have changed the result, so this is a quick check for obvious breakage.

**Can software apply the model’s edits to an existing file?** Read [the overnight comparison](repairs/OVERNIGHT.md). We checked whether the edit found exactly the requested source lines and produced valid Python. We did not run those modified projects. [The 12-issue comparison](repairs/STOCK_074.md) adds the standard NVIDIA release. Each comparison answers a different question.

**Can the next reader trust an edited file?** The [direct-edit plan](direct_edits/PLAN.md) tests how to update a file and the model’s memory of it together. The earlier studies used simulations. A later local prototype tested real file replacement and process exits on one file. The [journal](../../docs/lab_notes/RELINKING_2026-12-12.md) distinguishes that test from live KV updates.

**What changes when a request resumes?** [H9](../relink/CONTINUITY.md) compared the first sampled choice with the model's ranking. The [50-task repair study](release/FIFTY.md) remains the relevant result for elapsed time per verified task. The cumulative log below preserves the original study sequence through study38.

## Reading the scorecards

| Term in earlier notes | How to read it |
|---|---|
| Arm | One setup being compared. S is stock Flare. C sends source as text to the custom server. D sends it using KVDeck. |
| Pair | Two answers to the same task with the same selected source and sampling seed. An issue can appear in more than one pair. |
| Seed | A starting value for the model’s random choices. Changing the seed helps test repeatability. |
| Raw module | The complete reply was valid Python source before removing any Markdown. This says nothing yet about what the program does. |
| Applied and parsed | Each edit found a unique match in the intended file and the changed file passed the Python syntax check. |
| Reference tree or AST match | Python represents code as a tree of operations. The edited file’s tree matched the known fix, ignoring details like whitespace and comments. A different correct solution can have a different tree. |
| Hidden test | The evaluator called the program with an input the model had not seen and compared its output with an expected result. |
| Token | A unit of text processed by the model. It can be a word, part of a word or punctuation. |
| Fresh prefill | Input the engine had to process again. Count the work to prepare reusable memory as well as the later questions. |
| KV cache | Stored information from previously processed text that the model can reuse. Ordinary prefix caching reuses a matching beginning. KVDeck can attach prepared pieces of context. |
| MeanGen, MaxGen and cutoffs | Average generated tokens per answer, longest answer in tokens, and how many answers hit the output limit. These include reasoning tokens. |
| Reconciled | The model’s response records and the engine totals agree for the measured interval. That verifies the bookkeeping, not the answer. |
| Regression | A case the previous setup handled correctly that the new setup gets wrong. Show losses alongside gains. |

[Original validation proposal](quality5/NEXT.md) · [Cumulative research and teaching log](LEARNINGS.md)
