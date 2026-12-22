# Other models

**Muse Glimmer 1.5 30B and Inkling 2 Mini show the same fault as Qwen4, and the same repair brings their values back. File order on Muse is still wrong after a shuffle.**

| | |
|---|---|
| Date | December 22, 2026 |
| Models | Inkling 2 Mini, Muse Glimmer 1.5 30B |
| Engines | Inkling on Flare. Muse in our own PyTorch test engine with 4-bit weights, **not** in KVDeck |
| Sizes | 4 files of 2,048 tokens |
| Runs | One run per model. Inkling 24 sets of files, Muse 8 sets, a small run |
| Thinking | Off |

[Back to the short story](README.md)

## Why we looked

Qwen4 is an unusual model. Most of its layers are recurrent, which means they keep a running summary next to the KV cache. We wondered if that was the cause. Inkling has no such layers, so it is a good check.

It has the fault too.

## The numbers

Four files share a setting name. We count the values that are right for the files that are loaded. "Old way" compiles each brick behind the same opening text. "New rule" compiles it behind the files already loaded.

| Model | Test | Old way | New rule | Normal reading |
|---|---|---|---|---|
| Inkling | Same order | 30 of 96 | 96 of 96 | 96 of 96 |
| Inkling | New order | 34 of 96 | 96 of 96 | 96 of 96 |
| Inkling | One edited, one removed, new order | 33 of 72 | 72 of 72 | 72 of 72 |
| Muse | Same order | 6 of 32 | 32 of 32 | 32 of 32 |
| Muse | New order | 3 of 32 | 32 of 32 | 32 of 32 |
| Muse | One edited, one removed, new order | 6 of 24 | 24 of 24 | 24 of 24 |

## The same test with easy questions

We gave every setting on Inkling a name of its own. In the same order, the old way now got 83 of 96. In a new order it got 92 of 96. That is how the fault hides: change the question, and a broken setup looks nearly fine. [More on that](how-to-test-memory-bricks.md).

## What is still wrong on Muse

We also asked which file comes first and which comes last. After a shuffle, bricks under the new rule got both right in 2 of 8 cases. Normal reading got 8 of 8. In all 6 cases with a wrong first file, Muse named the file that had been *compiled* first. The brick remembers where it was made, not only where it stands.

So for Muse the repair is half a repair. **Open.**

## Not tested

- Gemma 4, Qwen2.5 and Llama 3 with these harder questions. Law 10 may be wrong there too.
- Either model with thinking on.
- Larger files.
- Muse inside KVDeck. KVDeck has no real bricks for Muse today.

The state of each law on each model is in [Engine laws: what still stands](../ENGINE_LAWS_STATUS.md).
