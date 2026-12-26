# The echo chain: how little must a brick know?

**A brick does not have to read its neighbours in full. So far it is enough to show it the title of each earlier file, and the lines that look like its own.**

| | |
|---|---|
| Date | Interim results of December 22, 2026, 19:52 EST. **Work in progress, not in KVDeck yet** |
| Model | Qwen4-35B-A3B, thinking on |
| Engine | Our Flare fork |
| Sizes | Seven whole projects of 60,000 to 200,000 tokens, 24,000 loaded at a time. Smaller sets of mostly 7 files |
| Runs | One run over several sets. Where a count is small, the number of sets is given |

*Added on December 23:* With seven or more files loaded, the runs also mixed the files' recurrent states in another way than Studio's ordinary chat does: [what that means](real-codebases.md).

[Back to the short story](README.md)

**The code is public too:** [`experiments/echo_chain/`](https://github.com/matlowai/KVDeck/tree/main/experiments/echo_chain), a single Python file with its tests. KVDeck does not use it yet.

**In short, so far:** on files that it had never seen, the echo chain got 95.2%, normal reading 96.3%. A simpler way did better: our present rule with *exact repairs*, 96.1%. On our own sets the echo chain had looked much better than it is. [The test](#on-files-it-had-never-seen).

**This page shows work while it happens.** It runs on our test engine only, and it may still hit a wall. If it does, we will write that here.

## The problem with the new rule

Today KVDeck compiles each new file behind *all* files that are already loaded, and [since December 26](how-a-perfect-law-fell.md#one-new-file-and-everything-was-read-again) also behind some that have left. That gives right answers, [also on whole projects](real-codebases.md). But the last brick has read everything in front of it, so it depends on everything in front of it.

Bricks that know nothing of each other would be ideal. We tried hard, and [facts came back](what-did-not-work.md#still-running-made-up-files-that-are-taken-away). Two things did not: exact quotes, and questions that go through all files, like "which one has the largest value?". With 13 look-alike settings files, bricks behind made-up neighbours got 30 of 35 and 37 of 55. Normal reading and the new rule got 42 of 42.

**To go from file to file, a line must have read the same kind of line in its real neighbours.** At least, that is what our tests say so far.

## The recipe

In front of a new brick we put, for every file that was compiled before it, loaded or not:

1. its title,
2. the lines that look like one of the new file's own lines,
3. common lines that most earlier files have and this one lacks.

A passage of three or more equal lines stays out, so that the brick keeps the wording itself. After compiling, this front is thrown away.

**Near twins are the exception.** When seven of ten lines are equal, up to three such files stand in front whole. If one of them leaves later, one brick is compiled again.

We changed the recipe several times on December 22. The public code is version 10. The whole projects ran with version 4, which does not have the exception yet. In those seven projects no two files are that much alike.

## On files it had never seen

We changed the recipe ten times on December 22, mostly after looking at its misses on our own test sets. So version 10 had to take a test it could not have learned for: 24 sets from projects that no version was tuned on, among them ComfyUI, LMCache, OpenShell, C headers, system settings and Rust packages. The 422 questions, the right answers and what would prove us wrong were written down before the first answer. Thinking on, one run, points out of 482:

| | Points | Echo chain, version 10 | New rule, exact repairs | New rule | Normal reading |
|---|---|---|---|---|---|
| Facts, what is not there, one value of every file | 220 | 220 | 220 | 220 | 219 |
| Which files hold this line | 48 | 41 | 42 | 44 | 43 |
| Copies, all files loaded | 72 | 70 | 70 | 71 | 70 |
| Copies, half of the files taken out | 48 | 45 | 45 | 43 | 45 |
| Copies after an edit | 94 | 82 | 83 | 81 | 89 |
| **All** | **482** | **458 (95.0%)** | **460 (95.4%)** | **459 (95.2%)** | **466 (96.7%)** |

That was the registered run. Then we asked everything twice more with other random seeds:

| Points of 482 | Run 1 | Run 2 | Run 3 | Together |
|---|---|---|---|---|
| Normal reading | 466 | 463 | 463 | 96.3% |
| **New rule, exact repairs** | 460 | 465 | 464 | **96.1%** |
| Echo chain, version 10 | 458 | 456 | 462 | 95.2% |
| New rule, as KVDeck had it that afternoon | 459 | 452 | 450 | 94.1% |

*Exact repairs* means: read a file again only when something it holds as "the same as in that file" is no longer true. Question by question it was better than normal reading 29 times and worse 32 times (sign test p = 0.80). The rule of that afternoon was better 24 times and worse 39 times (p = 0.08). It lost mainly with four versions of one file loaded, 447 against 473 of 492. There exact repairs got 473 as well. With files that are not alike, exact repairs got 375 of 393, the rule of that afternoon 380 and normal reading 382.

In the first run alone: against normal reading the echo chain was better 11 times and worse 19 times (sign test p = 0.20). Against the new rule it was 15 to 16.

**What we had claimed before does not carry over.** Our own sets were mostly near twins and rule sheets, where the new rule breaks. In ordinary files it breaks rarely. The tables below are right, but they show the hard cases, not the usual ones.

**One of our own conditions failed.** We had written that two or more questions lost to normal reading, on copies after half of the files were taken out, would refute "the repairs are enough". It lost three. It also won three.

**A weak spot of every brick recipe here:** quoting a file that was just edited, when other files still have the old wording. Right were 37 of 48 with the echo chain, 39 and 40 with the new rule, 45 with normal reading. Over all three runs the gap was smaller: 119 of 144 with the echo chain, 116 with the new rule, 124 with exact repairs, 128 with normal reading. Our own edit tests had missed it, because they changed words into words that do not exist. *Later the same day:* part of this may come from the test. Its edits put real words where they made no sense, and in a first trial with real commits the old wording did not come back. A larger test is running.

*Later the same evening:* on [33 new sets with edits](how-a-perfect-law-fell.md#when-a-file-leaves), exact repairs and the repair that KVDeck has by now were a draw (23 to 20). So KVDeck keeps the simpler rule.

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

**The present version, once more on all seven.** Its fronts differ from version 4 in about 1 of 100 lines. One run each, the same questions, all seven projects together, of 840: present version 774, version 4 779, new rule 771, normal reading 779. Question by question it was right 8 times where normal reading was wrong, and wrong 13 times where that was right. That is within chance (sign test p = 0.38), but it is not a gain either.

(Flask with the new rule is the repeat on our newest engine. The first run had 104, that is why [the page on real codebases](real-codebases.md) says 439.)

## On near twins

From here on: our own, hard sets. Files that are the same but for a few lines. Only questions that all three got. The new rule stands here without [Studio's repair](how-a-perfect-law-fell.md#when-a-file-leaves).

| Near twins | Questions | Echo chain | New rule | Normal reading |
|---|---|---|---|---|
| Copy 6 lines, half of the files taken out | 16 | 14 | **0** | 15 |
| Copy 6 lines, first file taken out | 24 | 23 | 11 | 21 |
| Copy 6 lines, all files loaded | 32 | 28 | 29 | 30 |
| Facts from 4 versions of one library file | 168 | 166 | 166 | 166 |
| **All** | **240** | **231** | **206** | **232** |

With half of the files taken out, the new rule also got lost in thought: 11,594 tokens on average. The echo chain needed 411, normal reading 305.

**When a twin is edited**, the other one has to know. Version 7 missed that, version 8 repairs it by compiling one brick again. Copy six lines around each changed place, out of all versions:

| Versions of one file | Questions | Version 8 | Version 7 without a repair | New rule | Normal reading |
|---|---|---|---|---|---|
| Two, the first edited | 45 | 45 | 27 | 28 | 45 |
| Three, the second edited | 48 | 47 | 35 | 35 | 47 |
| Three, the second taken out | 36 | 35 | 26 | 27 | 35 |

The wrong copies had the line as it stands in the other version. Whether Studio's repair catches all of this is being checked.

## Other tests, with earlier versions

| Test | Questions | Echo chain | New rule | Normal reading |
|---|---|---|---|---|
| Largest, smallest, how many, after a larger file was added. Nearly identical settings files | 84 | 84 | 84 | 83 |
| Everyday questions, KVDeck's own files | 160 | 157 | 160 | 159 |

These run again with the present version, and so do questions about what is *not* in a file.

**The values in the echo do not matter.** We put wrong values into the echoed lines and kept the true file names. The score stayed at 167 of 168. Our reading of it: the brick learns that others have this kind of line too, and that seems to be enough.

**An old value in the echo did no harm so far.** After two edits, the other bricks had still been compiled behind the old lines. The answers were right 162 of 162 times with files that differ, and 36 of 36 times with look-alikes (only 2 sets).

**What it saves, and what it costs.** Suppose one line changes in a workspace of 24 KVDeck files, 13,004 tokens each. If every brick that saw this line is compiled again, the new rule reads about 156,000 tokens. An earlier form of the echo chain read 7,000 to 13,000.

The first compile can be dearer. The bricks of the new rule share the text in front of them, and echo bricks cannot. When eight files of 2,048 tokens are all loaded at once, the new rule read 16,392 tokens, an earlier echo chain about 25,000. In the whole projects above, where files come and go, the echo chain read less.

## Quotes can come back

The new rule had a fault: take out the files in front, and a look-alike behind them cannot be quoted word for word. The bricks hold shared wording only as "same as before". If one loaded brick has the full wording, the model can look it up there.

The echo chain now goes around this: wording that two files share is not shown to the new file, so its brick keeps it in full. Only near twins need a brick compiled again. Copy six lines, half of the files taken out, the same questions for all:

| Files | Questions | Echo chain | New rule | Normal reading |
|---|---|---|---|---|
| Rule sheets, made up, look-alike | 16 | 16 | 0 | 16 |
| Settings files from Transformers | 32 | 30 | 24 | 31 |
| Near twins of a library file | 16 | 14 | 0 | 15 |

(An earlier table here compared before and after on a different number of questions. This one replaces it.)

## The soft spots

**What is missing.** An earlier form credited files with an import that they do not have. An echo shows a brick the lines that are alike, and says nothing about a line that is missing. That is why common lines are now shown too.

**Files that are gone.** Their titles still stand in the fronts of the others. Twice in 16 answers the model then looked for such a file for a long time, up to 12,919 tokens, before it gave the right answer.

**Near twins.** They need the exception above, and with it a repair when one of them leaves. That is simple in a program like Studio, less so elsewhere.

## Open

- Questions about what is *not* in a file, with the present version.
- Old values in the echo of look-alike files, with more sets.
- Can a brick be carried into another project, with other neighbours?
- Other models. Thinking off.

One trap we fell into: marking the left-out lines with "..." made the model call the *real* files truncated. A blank line works better.
