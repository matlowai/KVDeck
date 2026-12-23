# How to test memory bricks

**Our old scores were real, but our tests could not show the fault. These 15 rules each close one hole that we fell into ourselves.**

| | |
|---|---|
| Date | December 22, 2026 |
| Models | The examples come from Qwen4-35B-A3B |
| Engine | Flare and PyTorch, named with each example |
| Sizes | Given with each example, in tokens per file |
| Runs | One run per example unless it says more |

They should help with any system that stores and joins pieces of a KV cache, not only ours. [Boxoffice](https://arxiv.org/abs/2609.31415) showed before us that easy tests hide the damage. [Back to the short story](README.md)

## What was wrong with our old tests

| Hole | Why it hid the fault |
|---|---|
| Every value had a name of its own | The model can find `RETRY_LIMIT_QUEUE` without knowing which file it is in |
| One file was enough for each answer | Nobody noticed that the files did not know of each other |
| Each scene ran once | A lucky run looks like a law |
| Every setup scored full marks | A test that nobody can fail tells you nothing |
| The map in front held the answer | The model could read the map in place of the brick |
| No setup that we knew was bad | We never saw that the test could not fail |

## How often does this happen in real projects?

We counted. For each file we looked for the neighbour that shares most of its lines, ignoring values such as numbers and quoted text.

| Python code | Files | Lines a typical file shares with its closest neighbour | Files that are more than half alike |
|---|---|---|---|
| KVDeck's own code | 100 | 9% | 3% |
| NumPy | 295 | 9% | 3% |
| Python's standard library | 518 | 12% | 24% |
| Model files of Transformers | 700 of 2,378 | 69% | 71% |

*December 22, 2026. A small script, no model. Files between 800 and 60,000 bytes. 123 of the 518 standard library files are character tables. For Transformers we took a random sample and compared only within it, so the true share may be higher. Another version of Transformers gave 72% and 72%.*

Some projects rarely meet the look-alike fault. Others meet it all the time. Four codebases are too few to say which is normal.

The other fault, "only one file is loaded", does not need look-alikes. We took the old-way answers about files that share at most 10% of their lines with any neighbour. 210 of 236 were right (Qwen4-35B-A3B on Flare, thinking on, several runs put together). Nearly all of these files were real library code cut to 1,024 tokens, with the asked values changed so that the model could not answer from what it learned in training. Most of the misses said that the file was not there. Normal reading of the same kind of files missed 1 of 339.

That is why the main number should come from ordinary code, and why targeted cases still matter.

## The 15 rules

### Make the test able to fail

1. **Run a setup that you know is bad.** Take the naive way of joining bricks. If it does not fail, the test proves nothing.
2. **Use look-alikes.** Most questions need files that share names or lines. With names of their own, the old way got 119 of 128 right. With one shared name, 45 of 128. (PyTorch, 32 sets of 4 files, 320 tokens each, first answer word only, thinking off.)
3. **Change something.** New order, edit, removal, swap, putting back. Testing bricks only in the order in which they were compiled is not enough.
4. **Repeat.** Use several sets of files and several seeds. Our December test, repeated eight times per scene, gave 19 of 24. Normal reading gave 24 of 24.
5. **Leave room to fail.** If every setup is perfect, the test is too easy.

### Do not help by accident

6. **No answers in the map.** An index or a list of symbols must not hold the value you ask for. Try a plain first page too. Ours, with a file list, [cost us 43 of 243 answers](how-a-perfect-law-fell.md#the-second-fault-our-own-map).
7. **Ask across files.** Some questions should need two or three files, and some should name no file at all.
8. **Ask for things that are not there.** Count how often the model correctly says "absent" apart from the values it gets right.

### Measure what people will get

9. **Whole answers, thinking on.** Endless thinking counts as wrong. Scores from the first word, and numbers for how similar two memories are, are only hints. One of our repairs was perfect by the first word and [got 15 of 32 with thinking on](what-did-not-work.md#the-file-gate).
10. **Use the real product at least once.** Not only the model server behind it.
11. **Fill whole pages.** If your engine stores memory in pages (ours holds 64 tokens), text in front of a brick should end on a full page. Otherwise filler can stick to the next file. [It happened to us](what-did-not-work.md#the-filler-that-spoiled-a-morning).
12. **Write real sizes.** Tokens per file *and* tokens in all. We mixed them up once.

### Be fair

13. **Give the rival the same chance.** Normal reading gets the same files, chosen and ordered in the same way.
14. **Keep some data back.** What you used to choose a recipe cannot also judge it.
15. **Real code gives the main number.** Take ordinary codebases as they are. Targeted cases like our look-alikes are a stress test: useful, and reported apart. We have not yet done this well ourselves.

## Four lessons from the evening of December 22

- **Take a test you could not have learned for.** Our newest recipe beat the old rule 159 to 30 on our own sets. On files that no version had been tuned on, it was 15 to 16. Write down the questions, the right answers and what would prove you wrong before the first answer. Then change nothing.
- **Take edits from real history.** Our script put real words where they made no sense. The model took such lines for damage and gave the usual wording back. We thought we had found a fault in our bricks. With real commits it was gone, and another, more dangerous one showed up: a file that nobody had edited was quoted with the *new* wording.
- **Load files at different times.** All our tests with changes began with every file loaded in one go. Look-alike files that were loaded in turns had never read each other, and [answers in one project mixed them up](how-a-perfect-law-fell.md#files-that-never-met).
- **When a rival does badly, look for a fault before you claim a win.** CacheBlend got 413 of 560 where we got 508. With one attention mask repaired [it got 508 too](cacheblend.md).

## A small stress test to start with

- Four files that share a setting name, each with another value.
- Four arms: the naive way, your way, normal reading, and your way after a shuffle with one file edited and one removed.
- Eight sets of files or more. Ask for all values, and for the first and the last file.
- Count four things: right, a value from another file, "absent" for a file that is loaded, and an old value.

The third and fourth counts tell you more than the score. "A value from another file" and "that file is not loaded" were the two faces of our fault.

## Where we break our own rules

Some results in these pages are still one run, some count only the first answer word, and most use small files. We say so where it happens.
