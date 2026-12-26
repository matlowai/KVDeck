# Lines instead of whole files: quick to swap, a little worse after edits

**In front of each file we put only similar lines of the project's other files, not the loaded files themselves. After swapping look-alike files, under load, the first word comes two to five times sooner on average, and the answers are as right as today. After an edit it loses 2 to 3 answers in 100. So KVDeck keeps its present rule.**

| | |
|---|---|
| Date | December 23, 2026 |
| State | **Tested, not built in** |
| Model | Qwen4-35B-A3B, thinking on. One model, one way of thinking |
| Engine | Our Flare fork |
| Sizes | Whole projects of 65,000 to 202,000 tokens, up to 24,000 loaded at a time (3 to 37 files), every file a brick of its own |
| Runs | One run unless a table says otherwise. The same question can come out differently when asked twice |

[Back to the short story](README.md) · Before this: [the echo chain](echo-chain.md)

## The idea

KVDeck compiles a file behind the full text of the files that are loaded at that moment. (Since December 26 [some that have left](how-a-perfect-law-fell.md#one-new-file-and-everything-was-read-again) may stand there too. The tests on this page are older.) That gives right answers. But each brick depends on its company. Swap the company, and bricks have to be compiled again.

[The echo chain](echo-chain.md) showed that a few similar lines of the other files can be enough. Here we made it fit for real use, where every file is a brick of its own:

1. Files that are loaded in one go form small groups.
2. Each group gets one text in front, with similar lines from the whole project, loaded or not. It is chosen once and stays. The model server reads it once for all files of the group.
3. Behind it stand lines of the file's closest neighbours.

So a brick stays valid whatever is loaded beside it.

## What it can do: swap files

Before every question some files go and others come; now and then one is edited. Eight sessions at once on one project, 120 questions, up to 24,000 tokens loaded per session.

**With many look-alike files the first word came after 1.5 and 3.8 seconds in the middle case, with KVDeck today after 17 and 21. The worst waits were 24 and 30 seconds against 34 and 41. The answers were equally right.**

| Project | Right: lines, KVDeck today | First word: median, mean, worst (lines) | The same, KVDeck today | Bricks compiled per question | Tokens read per question |
|---|---:|---:|---:|---:|---:|
| Transformers, model settings | 114, 114 of 120 | 1.5, 3.7, 24 s | 17.0, 17.2, 34 s | 1.9 against 10.5 | 10,500 against 39,000 |
| Isaac Lab, robot settings | 112, 112 of 120 | 3.8, 6.3, 30 s | 20.8, 20.0, 41 s | 3.7 against 16.1 | 15,100 against 43,100 |
| Django, ordinary code | 106, 104 of 120 | 0.2, 2.0, 24 s | 0.2, 3.4, 24 s | 1.0 against 0.7 | 7,900 against 10,000 |

In ordinary code there is little to win: files seldom look alike, so KVDeck today seldom has to compile again.

**These are seconds under heavy load:** eight sessions, and the card's memory full. With one session alone, 15 questions in each of the three look-alike projects, the first word came after 0.3 seconds in the middle case, 0.7 on average and 8.1 at worst. KVDeck today: 2.4, 2.6 and 5.1.

"KVDeck today" means here: as its coding agent asks. All bricks are ready before the question. The ordinary chat sends what is not ready as plain text. We did not time that.

**A fourth project, Space Station 14, stands apart,** because it ran before we made room in memory in time. The engine refused bricks there with both ways, and one session of KVDeck today broke off. Of the 108 questions both have, lines got 99 right, KVDeck today 101. Lines had the better middle case, 0.4 against 19.3 seconds, but the worse worst case, 65 against 47.

The slowest answers with lines are mostly those after an edit. A changed line can stand in front of many files, and they are compiled one after the other.

## What it cannot do: edits

A file is changed in three places. Then we ask for the new values, for copies around the changed lines, and which files still hold the old line. 49 edits in 13 projects. The second row are projects that nothing was tuned on. Its questions and its limit were written down before the first answer: at most 7 of 432 fewer right than KVDeck today.

| Right answers | Questions | Lines | KVDeck today | Normal reading |
|---|---:|---:|---:|---:|
| 25 edits, seven projects | 225 | 199 | 202 | 202 |
| 24 edits, six new projects, two runs | 432 | 361 | 374 | 371 |
| **Together** | **657** | **560** | **576** | **573** |

It lost 13, so it failed. The range that chance allows goes from 27 fewer to none. "Worse" is likely then, not proven. An older test with real commits points the same way: an earlier form of lines got 298 of 316, the best way with whole files 306.

**The loss sits in the edited file.** Questions about it: 188 right against 200 of 219. Questions about files that nobody touched: 184 against 184. Typical mistakes: the new line is left out of the copy, one line too many, or the model "corrects" the odd new word.

**The front of the edited file is not the reason.** In an older test we had two ways that compiled the edited file behind the very same text. Only its neighbours differed: one way behind lines, the other behind whole files. The loss was there all the same. So our guess is that the neighbours help. When they have once read a file in full, even its old version, the model reads that file better.

## How long an edit takes

39 real commits in Flask, Django and pytest, one person alone, both ways in turn. Seconds until the first word:

| | Mean | Median | Worst | Over 1 second | Quiet work after the answer |
|---|---:|---:|---:|---:|---:|
| KVDeck today | 0.39 | 0.24 | 1.23 | 5 of 39 | 1.18 s |
| Lines | 0.44 | 0.29 | 2.09 | 4 of 39 | 0.67 s |

With one file per commit both are level on average. With two to four files in one commit, lines are slower: 1.14 s against 0.64 s (7 commits).

## A title that has never read another title

This one cost us half a day, and it is the most useful thing we learned here.

In front of the quoted lines stood at first: "From another file of this project, which may not be loaded: `path`". We thought that was more honest than the usual title line `### FILE: path`. On single facts it did well. Then we edited files, and the model began to say things like "this file is on the list of loaded files, but its contents were not given to me". They were.

| 25 edits, 225 questions | Right |
|---|---:|
| Quoted lines under another kind of title | 176 |
| Quoted lines under the usual title, four ways | 197, 199, 198, 201 |
| KVDeck today, normal reading | 202, 202 |

We think the reason is an old friend. [A line belongs to its file only after it has seen the same kind of line in another file](inside-a-brick.md). With our honest sentence in the fronts, the title of a brick had never seen another title. So the titles hid each other, and with them the files.

## Very long thoughts

Now and then the model thinks for thousands of tokens about a simple question. That happened with bricks of every kind, and not once with normal reading:

| Answers over 5,000 tokens | Questions | Lines | KVDeck today | Normal reading |
|---|---:|---:|---:|---:|
| 25 edits | 225 | 3 | 2 | 0 |
| 24 new edits, two runs | 432 | 9 | 5 | 0 |
| Files swapped, four projects | 468 | 5 | 2 | not asked |

Mostly these are questions like "which files hold this line". One answer of KVDeck today never came to an end: 262,144 tokens, the whole allowance, most of it "Hmm." It counts as wrong. We are looking into endless thoughts separately.

## What might rescue it

Not whole files in front of the edited one: as said above, its own front was never the difference. More likely: lines while files are swapped, and after the first edit all loaded files once behind each other, as KVDeck does it today. That is one read through the loaded files, at most 24,000 tokens, in a quiet moment. From then on it *is* KVDeck's present rule. We have not tried it.

## What we do not know

- Whether the loss after edits is real. Question by question lines were better 38 times and worse 54 times; that can still be chance (sign test p = 0.12).
- Whether other models behave alike. This is one model, and always with thinking on.
- Whether the help of the neighbours is the true reason. It is a guess that fits two tests.
- How it does with files over 16,000 tokens, or with much plain text beside the bricks.
- How KVDeck's ordinary chat compares after a swap. We timed the way its agent asks.
- 11 of the 216 new edit questions were answered right by nobody, because our script had read a type or a comment as a value. They count as wrong for all alike.
