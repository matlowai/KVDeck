# The echo chain: how little must a brick know?

**A brick does not have to read its neighbours in full. So far it is enough to show it the title of each earlier file, and the lines that look like its own.**

| | |
|---|---|
| Date | Interim results of December 22, 2026, 13:44 EST. **Work in progress, not in KVDeck yet** |
| Model | Qwen4-35B-A3B, thinking on |
| Engine | Our Flare fork |
| Sizes | Mostly sets of 7 files. KVDeck's own files at 2,048 tokens each |
| Runs | One run over several sets. Where a count is small, the number of sets is given |

[Back to the short story](README.md)

**This page shows work while it happens.** It works on our test engine so far, and it may still hit a wall. If it does, we will write that here.

## The problem with the new rule

Today KVDeck compiles each new file behind *all* files that are already loaded. That gives right answers, [also on whole projects](real-codebases.md). But the last brick has read everything in front of it, so it depends on everything in front of it.

Bricks that know nothing of each other would be ideal. We tried hard, and [facts came back](what-did-not-work.md#still-running-made-up-files-that-are-taken-away). Two things did not: exact quotes, and questions that go through all files, like "which one has the largest value?". With 13 look-alike settings files, bricks behind made-up neighbours got 30 of 35 and 37 of 55. Normal reading and the new rule got 42 of 42.

**To go from file to file, a line must have read the same kind of line in its real neighbours.** At least, that is what our tests say so far.

## The recipe

In front of a new brick we put, for every earlier file:

1. its title,
2. the lines that look like one of the new file's own lines,
3. nothing else, unless the file is a close look-alike. Then it comes whole, but only the last three of those.

After compiling, this front is thrown away.

## What we have

Only questions that all three got, word for word the same, about the same files in the same order. We test two forms: one echoes every earlier file, the other shows only the last three look-alikes whole.

| Test | Questions | Echo chain | New rule | Normal reading |
|---|---|---|---|---|
| Compare files (largest, how many), all echoes | 36 | 36 | 36 | 36 |
| Compare files, last three look-alikes | 100 | 100 | 100 | 100 |
| Facts and quotes, all echoes | 201 | 200 | 201 | 201 |
| Everyday questions, all echoes | 128 | 125 | 127 | 128 |
| Everyday questions, last three look-alikes | 126 | 123 | 126 | 126 |
| Mostly quotes after files in front were taken out, with the repair below. The new rule here is still without Studio's repair | 78 | **76** | **39** | 74 |

These are raw scores. "Everyday questions" are things like: which files import this module, what is the first function in each file, who defines this class. Some misses there are mistakes in our own answer key, others are real, see below.

**The values in the echo do not matter.** We put wrong values into the echoed lines and kept the true file names. The score stayed at 167 of 168. Our reading of it: the brick learns that others have this kind of line too, and that seems to be enough.

**An old value in the echo did no harm so far.** After two edits, the other bricks had still been compiled behind the old lines. The answers were right 162 of 162 times with files that differ, and 36 of 36 times with look-alikes (only 2 sets).

**What it would save.** One line changes in a workspace of 24 KVDeck files, 13,004 tokens each. If every brick that saw this line is compiled again, the new rule reads about 156,000 tokens, the echo chain about 7,000 to 13,000. For near-identical files it saves nothing.

## Quotes can come back

The new rule had a fault: take out the files in front, and a look-alike behind them cannot be quoted word for word. The cure may be small. **Compile one of the remaining look-alikes again, with no look-alike in front of it.** With half of the files taken out:

| Files | Before | After | Normal reading |
|---|---|---|---|
| Near-identical settings files from Transformers | 6 of 11 | 31 of 32 | 29 of 32 |
| Look-alike rule sheets | 0 of 16 | 16 of 16 | 16 of 16 |

This was measured with the echo chain. KVDeck Studio has [a repair of its own](how-a-perfect-law-fell.md#when-a-file-leaves) since the same day. It compiles every brick again that shared wording with the file that left. Whether one brick is enough there too is being tested.

Why one is enough: the bricks behind it seem to hold shared wording only as "same as before". If one loaded brick has the full wording, the model can look it up there.

## The soft spot

Nearly all misses among the everyday questions are of one kind: **"which files import this module?"** Once the model also named the one file that does *not* import it. An echo shows a brick the lines that are alike. It says nothing about a line that is missing. Some of the newest misses are not checked by hand yet. A test only for this kind of question comes next.

## Open

- Questions about what is *not* in a file.
- Old values in the echo of look-alike files, with more sets.
- What the first compile costs. The new rule shares its front between bricks, the echo chain cannot.
- Can a brick be carried into another project, with other neighbours?
- Text without clear lines: prose, tables, minified code.
- Whole projects, other models, thinking off.

One trap we fell into: marking the left-out lines with "..." made the model call the *real* files truncated. A blank line works better.
