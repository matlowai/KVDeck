# Other models

**Muse, Inkling, Qwen3-8B and Qwen3.5-4B all show the fault that we first saw in Qwen4, and the same repair brings the values back. So a model needs nothing unusual to have it: Qwen3-8B is an ordinary model with attention only. File order on Muse is still wrong after a shuffle.**

There are two tests on this page: a small one with made-up files from December 22, and a harder one with [real files from December 25](#december-25-real-files-and-a-wrong-guess). The table is about the first.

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

## December 25: real files, and a wrong guess

| | |
|---|---|
| Models | Qwen3-8B, Inkling 2 Mini, Qwen3.5-4B |
| Engines | Inkling on Flare. The two Qwen models in our own PyTorch test engine, **not** in KVDeck |
| Files | 64 sets of 8 real files from 33 projects, about 3,000 to 16,000 tokens a set |
| Runs | Two for Qwen3-8B and Inkling, one for Qwen3.5-4B. The rules for judging were written down before the first answer |
| Thinking | On |

Inkling had already told us that a running summary is not needed for the fault. Two days later we doubted it again.

In another test, Qwen3-8B had read files that were each stored alone, and it kept nearly everything: 97% of the pieces of words that we checked, normal reading 99%. Qwen3-8B is an ordinary model. It has attention in every layer and no running summary. Qwen4 had just lost badly in a test with real files: 55% right, normal reading 93%. So we guessed: the running summary brings the fault, and ordinary models are spared.

**The guess was wrong.** The two tests differed in two things, the model *and* the question. Qwen3-8B had been asked about names that only one file sets. Qwen4 had been asked about a name that another loaded file sets too, to another value. So this time we kept the question and changed the model.

**The test.** Eight files are loaded. Five of them were compiled behind the files in front of them. The other three were compiled alone, behind the opening text only, and never saw their neighbours. Then we ask: "In the file X, which value is `name` set to?" X is one of the three, and another loaded file gives the same name another value.

Right answers of 64:

| Model | Running summary | Normal reading | Three files compiled alone | The three compiled again behind their neighbours | As much text compiled again, but other files |
|---|---|---|---|---|---|
| Qwen3-8B, first run | none | 55 | **31** | 55 | 29 |
| Qwen3-8B, second run | none | 55 | **27** | 56 | 31 |
| Inkling, first run | none | 60 | **28** | 60 | 47 |
| Inkling, second run | none | 59 | **36** | 60 | 44 |
| Qwen3.5-4B, one run | in 24 of 32 layers | 57 | **21** | 55 | 29 |

The ordinary model has the fault as well. Over both runs Qwen3-8B loses 41 points of 100 (95% range 30 to 50), Inkling 43 (32 to 54), and Qwen3.5-4B loses 56 in its one run (43 to 69). With the three files compiled again, Qwen3-8B and Inkling are level with normal reading in both runs, and Qwen3.5-4B is two answers behind. The last column is the control: as much text was compiled again, but not the three files. That did not help Qwen3-8B and helped the other two only in part. So it is the neighbours that count, not the extra reading.

**The value is there, under the wrong name.** 54 of the 70 wrong answers that Qwen3-8B gave in the bold column were the value that this name has in another loaded file. For Inkling it was 36 of 64, for Qwen3.5-4B 26 of 43.

**Names that only one file sets are safer.** We asked for such a name too, in the 33 sets that had one. Three files compiled alone, normal reading in brackets: Qwen3-8B 31 (32) and 29 (31) of 33, Inkling 30 (33) and 32 (33), Qwen3.5-4B 25 (33). So all three lose less there, though Qwen3.5-4B still loses a good deal. Our two runs together rule out a loss of 15 points or more for Qwen3-8B and Inkling, but only just, and not for Qwen3.5-4B. This is why the earlier test looked so good.

**A look inside Qwen3.5-4B.** This model has both, attention and a running summary. We compiled the three files again and let them hear of their neighbours through one of the two only. One run, right of 64:

| The three files heard of their neighbours through | Right |
|---|---|
| Nothing | 21 |
| The running summary only | 22 |
| The running summary, but of a foreign project (to check the method) | 23 |
| **Attention only** | **50** |
| Both, compiled again as usual | 55 |

So in this model the news of the neighbours comes in through attention. It does not show that the running summary plays no part in Qwen4.

**What this test does not show:**

- **How often it happens in daily use.** We searched for sets in which a name collides.
- **The other order.** The file with the other value always stood *in front of* the file we asked about.
- **Questions that are all clear.** 30 of the 64 are not clearly put, for example because the file sets the name more than once. On the 34 clear ones the loss is as large: 41 points for Qwen3-8B, 49 for Inkling, 53 for Qwen3.5-4B.
- **Which model is better at this.** They differ in size, engine and settings.
- **KVDeck's own repair.** KVDeck decides by itself which files to compile again. Here our test plan decided.
- **Other questions.** The second run asked the same 64 again, with other random numbers.

What we took from it: change one thing at a time. And read your own notes first. The answer had been on this page for two days, and [the CacheBlend page](cacheblend.md#files-stored-one-by-one) had it too: with *all* files stored alone, the same Qwen3-8B got 29 of 560 right.

## What is still wrong on Muse

We also asked which file comes first and which comes last. After a shuffle, bricks under the new rule got both right in 2 of 8 cases. Normal reading got 8 of 8. In all 6 cases with a wrong first file, Muse named the file that had been *compiled* first. The brick remembers where it was made, not only where it stands.

So for Muse the repair is half a repair. **Open.**

## Not tested

- Gemma 4, Qwen2.5 and Llama 3 with these harder questions. Five of the five models that got such questions have the fault, so we expect it there too.
- Muse with thinking on, and with the real files of December 25.
- Larger files.
- Muse inside KVDeck. KVDeck has no real bricks for Muse today.

The state of each law on each model is in [Engine laws: what still stands](../ENGINE_LAWS_STATUS.md).
