# What did not work

**We tried many ways to make bricks that need nothing from their neighbours. Most failed, and the most promising one has a problem with quoting that is still being tested.**

| | |
|---|---|
| Date | December 22, 2026 |
| Model | Qwen4-35B-A3B |
| Engine | Flare. The gate and the correction ran in PyTorch |
| Sizes | 256 to 1,024 tokens per file, given with each result |
| Runs | One run each, over the number of sets given |

[Back to the short story](README.md)

The goal behind all of this: compile a file *alone*, and still join it with any others later. Our repair today does not do that, because it compiles each file behind its neighbours.

## One tiny made-up file

[Inside a brick](inside-a-brick.md) we learned that a file must have seen another file. So why not put one small made-up file in front of each brick and take it away afterwards?

With thinking off it looked great: 92 of 96 values right, against 36 the old way (24 sets of four files that share a setting name). We were already smiling. Then we shuffled eight files and turned thinking on. 64 questions:

| In front of each brick | Right |
|---|---|
| Nothing (old way) | 47 |
| One small made-up file, three versions tried | 47, 48, 48 |
| New rule, or normal reading | 64 |

No gain at all.

## One library for everything

Next we tried five realistic sample files, the same for every kind of brick. On shuffled code files that gave 41 of 64, and the old way got 43 on the same questions. Made-up files that looked like the test files gave 64. On our files, the company had to match. In the PyTorch test, three code modules in front hardly helped a brick of JSON settings.

## Correcting the stored values

If a brick made alone and a brick made in company differ, perhaps we can learn the difference and add it. We tried a fixed correction, one built from the file name, and one computed from the brick's own numbers. 16 sets, thinking off, first answer word only, files of 320 tokens:

| | Shared setting name | JSON settings |
|---|---|---|
| Old way | 25 of 64 | 46 of 174 |
| Fixed correction | 23 of 64 | 34 of 174 |
| From the file name | 26 of 64 | 47 of 174 |
| From the brick's own numbers, four versions | 2 to 9 of 64 | 2 to 29 of 174 |
| New rule | 64 of 64 | 174 of 174 |

At best it did nothing. The more it knew about the brick, the more it broke.

## The file gate

This one hurt, because it began so well. Early in the model, a few parts already find the right file by its name, even with old bricks. So we used them as a gate: find the file that is asked for, and turn the others down.

With thinking off and only the first answer word counted, the old bricks went from 24 to 64 of 64, and from 47 to 174 of 174. Then came whole answers with thinking on, 8 files of 384 tokens, 32 questions per test:

| Test | Old way | With the gate | Normal reading |
|---|---|---|---|
| First page with a file list | 23 | 28 | 32 |
| Neutral first page, set A | 10 | 15 | 32 |
| Neutral first page, set B | 16 | 15 | 32 |

On questions like "which file holds this value?" it made things worse, 4 of 8 against 8 of 8. Those questions name no file, so the gate picked a wrong one. (Each arm had about three minutes. Answers that ran out of time count as wrong.)

A cousin of the gate turns down the stored keys of the files that are not asked for. It was perfect in four kinds of test with thinking off. With thinking on, old bricks went from 24 to 52 of 64 (two sets of 32 questions, in PyTorch), and normal reading got 64. Each arm had about 80 seconds, and answers cut off by that count as wrong. So it helps a lot and is no full cure. It has the same weak spot: somebody must know which file is meant. **Open.**

## Made-up twins that make the model brood

We then made copies of each file with another name and other values, and put them in front. Facts improved a lot. But now and then the model fell into a loop. It would recall a sheet that was no longer there, doubt itself, and start again.

The longest one was about a sheet of house rules. We stopped it by hand after 208,353 tokens, which is about as long as a thick novel. We count such answers as wrong.

Changing only the file name and keeping all values was worse: none of the 3 finished answers was right, and the others were still thinking when we stopped them.

## Several decks at once

The idea: split the bricks into small decks with no look-alikes together, ask all decks at the same time, let a script join the answers, and let a normal read of everything confirm them. An early answer, and then a safe one.

It works, but one deck is faster. Model files from Transformers, thinking on, one question at a time, questions about the whole set such as "which file has the largest", "how many files", "list all". 12 questions per size. Typical times of two runs: December 22 on a 450 W card / December 23 on a 300 W card. Right answers are from the first run:

| | Right, 100,000 tokens in 73 files | Typical time | Right, 200,000 tokens in 143 files | Typical time |
|---|---|---|---|---|
| **One deck** | 11 of 12 | 1.0 / 1.5 s | 12 of 12 | 1.3 / 1.4 s |
| Normal reading, already in the cache | 12 of 12 | 0.9 / 2.0 s | 12 of 12 | 1.4 / 1.3 s |
| 7 decks at once, joined by a script | 12 of 12 | 4.2 / 3.4 s | 12 of 12 | 4.2 / 3.0 s |
| The same, confirmed by the full read | 12 of 12 | 7.4 / 8.2 s | 11 of 12 | 13.0 / 12.9 s |
| Normal reading, first time | 12 of 12 | 5.2 / 6.7 s | 12 of 12 | 9.7 / 10.8 s |

One deck stays ahead in both runs, but by less in the second: seven decks took 3.2 to 4.3 times as long on December 22, and 2.1 to 2.3 times on December 23. With 12 questions a single long answer moves the typical time a lot.

On ordinary questions (52, about 95,000 tokens, new files) one deck and seven even decks had all of them right, like normal reading, and decks without look-alikes had 51.

The reason is simple. Several decks solve a problem that [the new rule](how-a-perfect-law-fell.md) already solved: look-alikes in one deck. What is left is the price. A question waits for the slowest deck, and the decks together write about five times as much.

Bricks have to be compiled first: 6.7 / 8.2 seconds for one deck of 100,000 tokens, 16.1 / 16.5 seconds for 200,000. That is not in the table.

**What we keep is the check.** We planted 14 wrong answers, and a quick second look by the full read let none of them through. It also refused 5 of 21 right ones, which costs time. It could stand in front of actions that must not go wrong.

## Patching a file in place

*December 23, 2026. Qwen4-35B-A3B, thinking on, our Flare server. 30 edits in 9 projects, 192 questions.*

When you edit a file, KVDeck reads the whole file again. Why not only the changed part? We cut the brick around the edit, read the new middle, and put the old end back behind it. In a second way we also read the lines right after the edit again ("relink"). In a third, which we had chosen as the main one, also every place that uses a name from the changed lines. The end of a brick can only move by whole pages of 64 tokens, so a small filler comment often goes in behind the edit.

| | Right, first run, of 192 | Right, two runs, of 384 | Tokens read per edit |
|---|---:|---:|---:|
| Whole file again, as KVDeck does | 177 | 351 | 10,635 |
| Patch and relink | 170 | 334 | 977 |
| Patch, relink, and the places that use the names (main way) | 164 | 327 | 1,628 |
| Patch only | 165 | 327 | 738 |
| Normal reading | 166 | 340 | |

The first run decides, and the limit was written down before it: the main way may be at most 10 behind the whole file. It was 13 behind, so it failed.

**The old end of the file is probably not the reason.** We had expected that it still "remembers" the old text. So we ran the test once more and read the end anew too, in the same three pieces. That did not help: 157 right, the plain patch 159, the whole file 173. The whole file with only the filler comment got 165. So about half of the loss seems to come from the filler, and the rest from cutting the file into pieces. In up to 39 of 384 answers the model said that a patched file was cut off or shortened. With whole files it was 1 of 384. We first guessed that it takes the end of a piece for the end of the file. On December 27 we looked through the kept answers again, and they speak against that. Where the edit needed no filler, none of 198 answers called the patched file cut off. Where a filler comment stood in it, 29 of 339 did, and so did 11 of 113 when the whole file with that comment was read in one go. So it was our comment, a line of `# x x x`. That does not explain the whole loss: only 8 of those 29 answers were wrong, and without a filler the patch was still behind, 164 right against 184 of 198.

There is little time to win as well. After an edit the next question can start after 0.18 seconds already, because KVDeck reads the rest quietly. The patch alone took 0.06.

A fair second try needs a server that can join the pieces into one brick again. Ours cannot do that yet. It can swap pages in files that are already joined, but that does not give one stored file with a state of its own.

## The filler that spoiled a morning

Our engine stores memory in pages of 64 tokens. When the text in front of a brick does not end on a full page, the engine adds filler. Our made-up files did not end on a full page. So a crumb of filler stuck to the title line of the next file, and the model took the whole file for a comment.

Most tests with made-up files on Flare before 11:16 that morning had this flaw. A few ended on a full page by luck. So the results above about one tiny file, the shared library and the made-up twins may look worse than they should, and we have not repeated all of them. Filling whole pages is now [rule 11](how-to-test-memory-bricks.md#measure-what-people-will-get).

## Still running: made-up files that are taken away

**Interim results, counted at 11:50 on December 22, 2026. Open.**

With the filler fixed, we compile every brick behind at least three made-up files of its own kind, a different number for each brick, and then take them away. Thinking on:

| Files | Tokens per file | Old way | Made-up files in front, then removed | Normal reading |
|---|---|---|---|---|
| Small code files, shuffled | about 330 | 13 of 32 (1 set) | 512 of 512 (16 sets) | 227 of 227 (8 sets) |
| Real library code | 1,024 | 64 of 83 (4 sets) | 251 of 252 (12 sets) | 82 of 83 (4 sets) |

The number of sets differs between the columns, so compare with care. Three more answers of the old way on library code were stopped by hand while they were still thinking.

That looks like victory. Then we asked the model to *copy* a passage word for word:

| Files | Normal reading | New rule | Made-up files kept in memory | Made-up files removed |
|---|---|---|---|---|
| House rules, nearly the same text | 12 of 12 | 8 of 8 | 8 of 8 | **0 of 7** |
| Code where one line differs | 5 of 8 | 7 of 8 | 6 of 6 | **0 of 4** |

The facts are there and the wording is gone. The model gives the gist and makes up the wording.

Our guess: when a brick has already seen the same words in front of it, it stores something like "same as before". Take "before" away, and the note points at nothing. The new rule has the same problem. We compiled four look-alike sheets one behind the other and then left out the first two: 0 of 12 paragraphs were copied right, against 14 of 14 with normal reading. With all four in place it copied 20 of 20. Real library files kept their wording, 24 of 24.

These are small numbers from a test that is still running. We give no verdict yet.

## A trained add-on: good in small sets, not yet in large ones

*December 23 and 24, 2026. Qwen4-35B-A3B in PyTorch, one training each. Not public and not in KVDeck.*

A model can learn to store a file alone. We trained a small add-on (a LoRA) that is switched on only while a file is stored. The unchanged model then answers. [SemPIC](https://arxiv.org/abs/2607.28069) described this way before us.

| Right | Questions | Normal reading | Stored alone | Stored alone, with the add-on |
|---|---:|---:|---:|---:|
| First add-on, four files at a time, two projects it was not trained on | 161 | 140 | 75 | **142** |
| The same, files in another order | 161 | 138 | 81 | **139** |
| Second add-on, a broad mix | 469 | 376 | 246 | 324 |
| Of these, ordinary code with one to five files | 62 | 54 | 42 | 55 |
| Of these, six to twelve files | 90 | 58 | 22 | 29 |

So in small sets it closes the gap, and over the broad mix 60% of it. With many files, and with lists and counts above all, it stays far behind. The questions of the first two rows are of the kinds that it was trained on. It has not been tried in our engine yet.
