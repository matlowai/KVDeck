# Bricks on real codebases

**On four whole projects, with files swapped in and out of ordinary RAM and edited along the way, bricks under the new rule answered 439 of 480 questions. Normal reading answered 441. The old rule answered 351.**

| | |
|---|---|
| Date | December 22, 2026 |
| Model | Qwen4-35B-A3B, thinking on |
| Engine | [Our Flare fork](https://github.com/matlowai/hyperflare-inference), one RTX PRO 6000 Blackwell card, build of December 18. Flask was repeated on the newest code, `main` at [`3cde48d7`](https://github.com/matlowai/hyperflare-inference/commit/3cde48d7): new rule 105, normal reading 106 of 120 |
| Sizes | Projects of 65,000 to 201,000 tokens, of which 24,000 tokens of files were loaded at a time |
| Runs | One run per project: 8 sessions with 15 questions each, 120 questions |

[Back to the short story](README.md)

## Why this test

Our earlier tests used made-up files, or real files that we had picked because they look alike. That finds faults, but it does not say how good bricks are for normal work. So we took projects as they are, and let the "RAM" idea do what it promises: the project is larger than what is loaded, and files come and go.

- Every source file of the project, at one real commit. For pytest the first 50 of 58 files, up to our size limit. For Django the folder `django/core`.
- Every session has two edits. Each edit is the next real commit to that file.
- Two files are removed. Others are swapped out to RAM and come back in another order.
- All three ways of reading get the same files, in the same order, with the same questions. A script picks the files, and works out every right answer from the files as they are at that moment.

## The scores

| Project | Tokens in all | New rule | Normal reading | Old rule |
|---|---|---|---|---|
| Flask | 64,768 | 104 | 106 | 86 |
| [image-to-3dlab](https://github.com/Bingeljell/image-to-3dlab) | 98,176 | 120 | 120 | 90 |
| Django, `django/core` | 133,376 | 106 | 106 | 82 |
| pytest | 201,344 | 109 | 109 | 93 |
| **Of 480** | | **439** | **441** | **351** |

For 34 of the 480 questions the script had not loaded a file that was needed. Nobody could answer those. Of the other 446, the new rule got 439, normal reading 441, the old rule 351. **So choosing the right files now costs more answers than the bricks do.**

## Where the old rule broke

| Kind of question | New rule | Normal reading | Old rule |
|---|---|---|---|
| Compare four files: which has the most functions, how many import this module (96) | 95 | 94 | **32** |
| Something from a file that was swapped out and came back (173) | 171 | 171 | **115** |
| Copy a function word for word (64) | 62 | 63 | 57 |
| After an edit (64) | 64 | 64 | 61 |

The second row counts questions of every kind, so it overlaps with the others.

We had thought that ordinary code would mostly escape the fault of the old rule, because its files are not alike. That was wrong. A question that compares several files mostly fails with the old rule on ordinary code too.

No way of reading ever gave the value from before an edit, or a value from a removed file, as its answer.

## What this does not show

- **It is one run per project.** A difference of two answers means nothing.
- **It is not a speed test.** Normal reading ran without any cache here. For speed, see below.
- **It drove the engine directly**, not the KVDeck Studio page.
- Flask, Django and pytest are well known, so the model may remember some answers. image-to-3dlab is from 2026 and little known.
- It is one model with thinking on. Thinking off is weaker, see [the open questions](kv-cache-as-ram.md#what-we-cannot-say).
- These four projects have few near-identical files. For those, see the stress test below.

## The stress test: projects full of look-alikes

The same kind of sessions, on three sets of about 100,000 tokens in which most files have near twins. 120 questions each, one run.

| Set | New rule | Normal reading | Old rule |
|---|---|---|---|
| Model settings from Transformers | 113 | 113 | 76 |
| Items of the game Space Station 14 | 111 | 112 | not finished |
| Robot settings from Isaac Lab, first run | **107** | **113** | not run |

**The Isaac Lab set is where the new rule slips.** A typical file there shares 76% of its lines with its nearest twin. We asked the same 120 questions again with another random seed, and added [the echo chain](echo-chain.md), our work in progress:

| Isaac Lab | Echo chain | New rule | Normal reading |
|---|---|---|---|
| First run | 112 | 107 | 113 |
| Second run | 114 | 104 | 115 |
| **Of 240** | **226** | **211** | **228** |

The slip is real: in 19 answers only normal reading was right, in 2 only the new rule (sign test p below 0.001). With the new rule the model mixed up twins, missed loaded files and thought three to four times as long. The echo chain did as well as normal reading: 2 answers better, 4 worse. The new rule ran here without the repair for quotes that Studio has since the same day.

In the first runs, copies of a passage were right 72 of 72 times with bricks and 70 of 72 times with normal reading, over all three sets.

## And the speed?

A separate test on the same day. Eight agents each hold eight files out of a shared set of 24, about 315,000 tokens in all. One file is edited, then all eight answer. Mean of 5 runs, thinking on. The wait for the edited file is inside.

| Which file was edited | Read again, bricks | Ordinary cache | All eight done, bricks | Ordinary cache |
|---|---|---|---|---|
| An early one | 14,729 tokens | 409,801 | **10.6 s** | 26.0 s |
| A middle one | 13,011 | 278,965 | **10.5 s** | 21.6 s |
| The last one | 14,993 | 42,948 | 10.0 s | 11.3 s |
| None | 277 | 17 | 9.4 s | **8.6 s** |

The first reading of all files, 14.6 s with bricks, is not in the table. When nothing changes, the ordinary cache is a little faster. Right answers: bricks 318 of 320, ordinary cache 319 of 320. Each question had one clear answer, so this shows speed and not quality.

The raw answers are not in this repository yet.
