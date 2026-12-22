# The echo chain: how little must a brick know?

**A brick does not have to read its neighbours in full. So far it is enough to show it the title of each earlier file, and the lines that look like its own.**

| | |
|---|---|
| Date | Interim results of December 22, 2026, 15:24 EST. **Work in progress, not in KVDeck yet** |
| Model | Qwen4-35B-A3B, thinking on |
| Engine | Our Flare fork |
| Sizes | Seven whole projects of 60,000 to 200,000 tokens, 24,000 loaded at a time. Smaller sets of mostly 7 files |
| Runs | One run over several sets. Where a count is small, the number of sets is given |

[Back to the short story](README.md)

**The code is public too:** [`experiments/echo_chain/`](../../experiments/echo_chain/), a single Python file with its tests. KVDeck does not use it yet.

**In short, so far:** as right as normal reading, on ordinary projects and on look-alikes, where our present rule slips.

**This page shows work while it happens.** It runs on our test engine only, and it may still hit a wall. If it does, we will write that here.

## The problem with the new rule

Today KVDeck compiles each new file behind *all* files that are already loaded. That gives right answers, [also on whole projects](real-codebases.md). But the last brick has read everything in front of it, so it depends on everything in front of it.

Bricks that know nothing of each other would be ideal. We tried hard, and [facts came back](what-did-not-work.md#still-running-made-up-files-that-are-taken-away). Two things did not: exact quotes, and questions that go through all files, like "which one has the largest value?". With 13 look-alike settings files, bricks behind made-up neighbours got 30 of 35 and 37 of 55. Normal reading and the new rule got 42 of 42.

**To go from file to file, a line must have read the same kind of line in its real neighbours.** At least, that is what our tests say so far.

## The recipe

In front of a new brick we put, for every file that was compiled before it, loaded or not:

1. its title,
2. the lines that look like one of the new file's own lines,
3. common lines that most earlier files have and this one lacks.

A passage of three or more equal lines stays out, so that the brick keeps the wording itself. After compiling, this front is thrown away.

**Near twins are the exception.** When seven of ten lines are equal, up to three such files stand in front whole. If one of them leaves later, one brick is compiled again.

We changed the recipe several times on December 22. The public code is version 7. The whole projects ran with version 4, which does not have the exception yet. In those seven projects no two files are that much alike.

## On whole projects

The same 120 questions per project for all three, files swapped in from RAM and edited on the way. One run each, Isaac Lab three runs of the same questions.

| Project | Echo chain | New rule | Normal reading |
|---|---|---|---|
| Flask | 105 | 105 | 106 |
| image-to-3dlab | 119 | 120 | 120 |
| `django/core` | 106 | 106 | 106 |
| pytest | 109 | 109 | 109 |
| **Ordinary code, of 480** | **439** | **440** | **441** |
| Model settings from Transformers | 115 | 113 | 113 |
| Items of the game Space Station 14 | 112 | 111 | 112 |
| Robot settings from Isaac Lab, 3 runs, of 360 | 338 | 317 | 339 |
| **Look-alikes, of 600** | **565** | **541** | **564** |

On ordinary code all three are the same. On look-alikes the echo chain was right 27 times where the new rule was wrong, and wrong 3 times where that was right. Nearly all of that comes from Isaac Lab. Against normal reading it is 8 to 7.

It also read less. Over a whole session on the four ordinary projects, compiling, edits and questions together, the model read 1.86 million tokens with the echo chain, 2.57 million with the new rule, and 10.5 million with normal reading that starts afresh for every question.

(Flask with the new rule is the repeat on our newest engine. The first run had 104, that is why [the page on real codebases](real-codebases.md) says 439.)

## On near twins

Version 7, only questions that both got. The new rule is being measured again here, because some of its very long answers had been cut off too early.

| Near twins | Questions | Echo chain | Normal reading |
|---|---|---|---|
| Copy 6 lines, half of the files taken out | 16 | 14 | 15 |
| Copy 6 lines, first file taken out | 24 | 23 | 21 |
| Copy 6 lines, all files loaded | 32 | 28 | 30 |
| Facts from 4 versions of one library file | 84 | 83 | 84 |
| **All** | **156** | **148** | **150** |

Without the exception for near twins it did not work: version 4 often got lost in thought there.

## Other tests, with earlier versions

| Test | Questions | Echo chain | New rule | Normal reading |
|---|---|---|---|---|
| Largest, smallest, how many, after a larger file was added. Nearly identical settings files | 84 | 84 | 84 | 83 |
| Everyday questions, KVDeck's own files | 160 | 157 | 160 | 159 |

These run again with version 7, and so do questions about what is *not* in a file.

**The values in the echo do not matter.** We put wrong values into the echoed lines and kept the true file names. The score stayed at 167 of 168. Our reading of it: the brick learns that others have this kind of line too, and that seems to be enough.

**An old value in the echo did no harm so far.** After two edits, the other bricks had still been compiled behind the old lines. The answers were right 162 of 162 times with files that differ, and 36 of 36 times with look-alikes (only 2 sets).

**What it saves, and what it costs.** Suppose one line changes in a workspace of 24 KVDeck files, 13,004 tokens each. If every brick that saw this line is compiled again, the new rule reads about 156,000 tokens. An earlier form of the echo chain read 7,000 to 13,000.

The first compile can be dearer. The bricks of the new rule share the text in front of them, and echo bricks cannot. When eight files of 2,048 tokens are all loaded at once, the new rule read 16,392 tokens, an earlier echo chain about 25,000. In the whole projects above, where files come and go, the echo chain read less.

## Quotes can come back

The new rule had a fault: take out the files in front, and a look-alike behind them cannot be quoted word for word. The cure may be small. **Compile one of the remaining look-alikes again, with no look-alike in front of it.** With half of the files taken out:

| Files | Before | After | Normal reading |
|---|---|---|---|
| Near-identical settings files from Transformers | 6 of 11 | 31 of 32 | 29 of 32 |
| Look-alike rule sheets | 0 of 16 | 16 of 16 | 16 of 16 |

This was measured with an earlier form of the echo chain, which showed look-alikes whole. KVDeck Studio has [a repair of its own](how-a-perfect-law-fell.md#when-a-file-leaves) since the same day. It compiles every brick again that shared wording with the file that left. Whether one brick is enough there too is being tested.

Why one is enough: the bricks behind it seem to hold shared wording only as "same as before". If one loaded brick has the full wording, the model can look it up there.

## The soft spots

**What is missing.** An earlier form credited files with an import that they do not have. An echo shows a brick the lines that are alike, and says nothing about a line that is missing. That is why common lines are now shown too.

**Near twins.** They need the exception above, and with it a repair when one of them leaves. That is simple in a program like Studio, less so elsewhere.

## Open

- Questions about what is *not* in a file, with version 7.
- Old values in the echo of look-alike files, with more sets.
- Can a brick be carried into another project, with other neighbours?
- Version 7 on the whole projects. Other models. Thinking off.

One trap we fell into: marking the left-out lines with "..." made the model call the *real* files truncated. A blank line works better.
