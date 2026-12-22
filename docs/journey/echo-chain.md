# The echo chain: how little must a brick know?

**A brick does not have to read its neighbours in full. So far it is enough to show it the title of each earlier file, and the lines that look like its own.**

| | |
|---|---|
| Date | Interim results of December 22, 2026, 14:27 EST. **Work in progress, not in KVDeck yet** |
| Model | Qwen4-35B-A3B, thinking on |
| Engine | Our Flare fork |
| Sizes | Mostly sets of 7 files. KVDeck's own files at 2,048 tokens each |
| Runs | One run over several sets. Where a count is small, the number of sets is given |

[Back to the short story](README.md)

**The code is public too:** [`experiments/echo_chain/`](../../experiments/echo_chain/), a single Python file with its tests. KVDeck does not use it yet.

**This page shows work while it happens.** It works on our test engine so far, and it may still hit a wall. If it does, we will write that here.

## The problem with the new rule

Today KVDeck compiles each new file behind *all* files that are already loaded. That gives right answers, [also on whole projects](real-codebases.md). But the last brick has read everything in front of it, so it depends on everything in front of it.

Bricks that know nothing of each other would be ideal. We tried hard, and [facts came back](what-did-not-work.md#still-running-made-up-files-that-are-taken-away). Two things did not: exact quotes, and questions that go through all files, like "which one has the largest value?". With 13 look-alike settings files, bricks behind made-up neighbours got 30 of 35 and 37 of 55. Normal reading and the new rule got 42 of 42.

**To go from file to file, a line must have read the same kind of line in its real neighbours.** At least, that is what our tests say so far.

## The recipe

In front of a new brick we put, for every file that was compiled before it, loaded or not:

1. its title,
2. the lines that look like one of the new file's own lines,
3. common lines that most earlier files have and this one lacks,
4. nothing else. A passage of three or more equal lines stays out, so that the brick keeps the wording itself.

After compiling, this front is thrown away. We changed the recipe several times today. This is the form that we now take to whole projects.

## What we have

Only questions that all three got, word for word the same, about the same files.

| Test | Questions | Echo chain | New rule | Normal reading |
|---|---|---|---|---|
| Largest, smallest, how many, after a larger file was added. Nearly identical settings files | 84 | 84 | 84 | 83 |
| Copy 6 lines after half of the files were taken out. Nearly identical settings files | 32 | **30** | 23 | 29 |
| The same, files that differ in one line | 16 | **14** | **0** | 14 |
| Everyday questions, KVDeck's own files | 160 | 157 | 160 | 159 |
| What is *not* in a file, KVDeck's own files, still running | 48 | 46 | 47 | 48 |

So: clearly better at quoting after a change, equal at comparing files, and perhaps one or two in a hundred worse at everyday questions. That small gap is neither proven nor ruled out. The new rule stands here without [Studio's repair](how-a-perfect-law-fell.md#when-a-file-leaves).

**On a whole project full of twins it beat the new rule.** Isaac Lab, robot settings, 104,576 tokens, files swapped in from RAM and edited, the same 120 questions in two runs: echo chain 226 of 240, new rule 211, normal reading 228. Against the new rule it was right 18 times where that was wrong, and wrong 3 times where that was right (sign test p = 0.001). [Details](real-codebases.md#the-stress-test-projects-full-of-look-alikes). This is one project. Ordinary projects are next.

An earlier form was tied on 477 questions: echo chain 475, new rule 477, normal reading 476.

**The values in the echo do not matter.** We put wrong values into the echoed lines and kept the true file names. The score stayed at 167 of 168. Our reading of it: the brick learns that others have this kind of line too, and that seems to be enough.

**An old value in the echo did no harm so far.** After two edits, the other bricks had still been compiled behind the old lines. The answers were right 162 of 162 times with files that differ, and 36 of 36 times with look-alikes (only 2 sets).

**What it saves, and what it costs.** Suppose one line changes in a workspace of 24 KVDeck files, 13,004 tokens each. If every brick that saw this line is compiled again, the new rule reads about 156,000 tokens. An earlier form of the echo chain read 7,000 to 13,000.

The first compile is dearer. The bricks of the new rule share the text in front of them, and echo bricks cannot. For eight files of 2,048 tokens the new rule read 16,392 tokens, the echo chain about 25,000, and it held half as many pages again. With many files that grows: by our count 50% extra for 24 KVDeck files, 141% for 40 library files. **So the echo chain can only pay off where files are edited or swapped.** A mix of both is being tried.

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

**Files that are equal but for one line.** The answers are right, but the model thinks long about them: 5,418 tokens on average, normal reading 298. Two bricks hold the same passage, and neither has read it under the other's name.

## Open

- Questions about what is *not* in a file.
- Old values in the echo of look-alike files, with more sets.
- Can a brick be carried into another project, with other neighbours?
- Text without clear lines: prose, tables, minified code.
- More whole projects, other models, thinking off.

One trap we fell into: marking the left-out lines with "..." made the model call the *real* files truncated. A blank line works better.
