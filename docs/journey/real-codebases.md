# Bricks on real codebases

**On real work KVDeck answers as well as a model that reads everything as text.** 78 real commits done again by the coding agent and 380 questions about real projects while real commits came in: 428 of 458 right with KVDeck, 433 with everything as text. After a change the answer is there in 6.6 instead of 11.5 seconds. [The run on real work](#real-work-december-28-2026), December 28, 2026.

**Earlier, on seven whole projects: 996 of 1,080 questions right. Normal reading: 1,008.** That is 1.1 points behind. At most 24,000 tokens of files were loaded, and our test script asked the server directly: this shows how well stored files are read, not how well the whole program finds them. Details in [the run of December 22](#seven-projects-december-22-kvdeck-as-it-was-then).

The numbers on this page come from Studio's way of loading files. The terminal program `kvdeck chat` used the old rule until December 23; [now it loads files as Studio does](#the-terminal-chat). In Pi, KVDeck works with text and joins no stored files.

**With seven or more files loaded, our runs mixed the files' recurrent states in another way than most of KVDeck does.** This model keeps a small running memory for each file, and KVDeck blends them into one. Our test program always used one mix, `decay_blend`, as Studio's agent does. Studio's ordinary chat and `kvdeck chat` switch to another one, `jepa_gdn_ortho_sym_norm`, from eight bricks on: seven files and the opening text. (Since December 25 `auto` goes back to `decay_blend` from 34 bricks on, because the server needs seconds for the other mix there.) All KVDeck versions on these pages were tested with the same mix, so comparing them with each other is fair. On December 23 we asked the same questions with both mixes, on the same stored files:

| Files loaded | `decay_blend`, as in our runs | The other mix |
|---|---|---|
| 8 | 393 of 560 | 374 of 560 |
| 16 | 385 of 560 | 389 of 560 |
| **Together** | **778 of 1,120** | **763 of 1,120** |

That is 1.3 points, with a 95% range from -0.5 to +3.3, so we cannot say for certain that one is better. Many of these questions had more than one valid answer, so the scores only serve to compare the two.

**The first run, earlier the same day:** on four whole projects, with files swapped in and out of ordinary RAM and edited along the way, bricks under the new rule answered 439 of 480 questions. Normal reading answered 441. The old rule answered 351.

| | |
|---|---|
| Date | December 22, 2026 |
| Model | Qwen4-35B-A3B, thinking on |
| Engine | [Our Flare fork](https://github.com/matlowai/hyperflare-inference), one RTX PRO 6000 Blackwell card, build of December 18. Flask was repeated on the newest code, `main` at [`3cde48d7`](https://github.com/matlowai/hyperflare-inference/commit/3cde48d7): new rule 105, normal reading 106 of 120 |
| Sizes | Projects of 65,000 to 201,000 tokens, of which 24,000 tokens of files were loaded at a time |
| Runs | One run per project: 8 sessions with 15 questions each, 120 questions |

[Back to the short story](README.md)

## Real work, December 28, 2026

Everything here comes from real projects. Nothing was planted, and no file was made up. All of it goes through KVDeck itself, version [`647698d`](https://github.com/matlowai/KVDeck/commit/647698d), as a person would use it.

- **Changes.** 78 commits from 27 open Python projects, at most four from one, all made since December 4, 2026, the day the model came out. The coding agent gets the title of the commit, the names of the failing tests and the line that runs them. It counts as solved if these tests pass afterwards and no other in the same files breaks.
- **Questions.** 380 in 40 conversations over 38 projects: who calls this function, where is it defined, what is the default, what did this commit change, why does this test fail. Meanwhile 96 real commits come in, and files leave and are loaded. A program wrote the questions and read the right answers out of the files. No model judged.
- **The other side** is KVDeck's own older way: all loaded files as text in front, with a prompt cache that finds them again. Same files, same questions, same seeds.

What counts as "as good" was written down before the first answer: the whole 95% range above -5 points for both parts together, above -15 for the changes and above -6 for the questions.

| Right | KVDeck | Everything as text | Difference, points (95%) | |
|---|---|---|---|---|
| Changes | 70 of 78 | 72 of 78 | -2.6 (-8.5 to +3.7) | as good |
| Questions | 358 of 380 | 361 of 380 | -0.8 (-2.7 to +1.0) | as good |
| **Together** | **428 of 458** | **433 of 458** | **-1.1 (-2.8 to +0.6)** | **as good** |

| Seconds, middle values, ten tasks at once | KVDeck | Everything as text |
|---|---|---|
| First word, files just changed or swapped | **4.1** | 7.0 |
| Whole answer, files just changed or swapped | **6.6** | 11.5 |
| First word, the first question | **1.4** | 8.6 |
| Loading the files before that | 12.5 | **0.1** |
| First word, nothing has changed | 1.1 | **0.3** |
| Whole answer, nothing has changed | **2.6** | 3.8 |
| A whole run of the agent, mean | 234 | **216** |

**What we read in the lost cases, and what a second try showed.** None of the eight changes that KVDeck did not solve could be traced to the stored files. We first put three of them down to a note of KVDeck that sent the agent to an end, one to a command that it had only written as text, and four to KVDeck's limit of 15 minutes. Then we asked again: 20 of the tasks, twice each, with the same version and with one in which all this is repaired.

| Solved | Same version again | Repaired, without a limit |
|---|---|---|
| 10 tasks in which we had found something, twice each | 10 of 20 | 12 of 20 |
| 10 tasks that had been solved, twice each | 20 of 20 | 20 of 20 |

Two of the three tasks with the note, and the one with the written command, were solved by the old version too. So that was mostly chance, and we had been too quick to name a cause. The limit cost one task of the five that kept failing. The other four are too hard for this model, even with more than an hour. The repairs come all the same, because the limit had no reason and the note was wrong. They are in KVDeck since December 28.

**The same repairs on 127 changes that nobody had seen before.** Because the second try had few tasks, we ran a larger one: 127 other commits from 16 projects, 27 of them large ones chosen for that. KVDeck at `878439c`, before the repairs, against [`903692f`](https://github.com/matlowai/KVDeck/commit/903692f), after them, each task once. What counts as better was fixed beforehand, and that there would be one round only.

| Solved | Before the repairs | After | Difference, points (95%) |
|---|---|---|---|
| **All 127** | **111** | **116** | **+3.9 (+0.8 to +7.8)** |
| Changes under 40 lines, 83 | 79 | 80 | +1.2 (-2.7 to +5.1) |
| Changes of 40 lines or more, 44 | 32 | 36 | +9.1 (+2.2 to +19.0) |

- **By our own bar this is "no worse", not "better".** 9 tasks were solved only after the repairs and 4 only before. If both versions were equal, chance alone would give at least that many wins in 13 of 100 runs. We had asked for 5 of 100.
- **What it won, it won with time.** In the 89 pairs in which neither version worked for longer than 12 minutes it is 87 against 86. The version before stops at 15 minutes; 18 of the 26 runs that went on for longer were solved.
- **That time is the price.** A run takes 163 seconds instead of 132 in the middle and 489 instead of 290 on average. Two runs were still at work after 45 minutes, when our test ended them. In KVDeck you end such a run with Stop.
- **Two of the four lost tasks were a fault of KVDeck.** The model wrote its first command as text, in a form that KVDeck could not read, and the run ended there with nothing done. KVDeck now asks the model whether it meant to run it. In 2,064 kept final replies of the agent it would have asked 7 times, each time rightly. These numbers are from before that repair.

**Does it matter that somebody loads the right files first?** We gave the same work once more with nothing loaded, so that the model had to find its files with KVDeck's search.

| | Nothing loaded | Files loaded first | Everything as text |
|---|---|---|---|
| Questions right, of 261 | 247 | 248 | 251 |
| Changes solved, of 78 | 69 | 70 | 72 |
| Whole answer, middle value | 6.0 s | 4.0 s | 8.8 s |
| All answers of a conversation, with the loading, mean | 70 s | 65 s | 84 s |

It finds them about as well as a person picks them. Loading first saves some time, not mistakes. Nearly every question here names a function or a test, though, and that is the easy case for a search. The times are only roughly comparable, because this run had the server to itself.

**What to know about the numbers**

- Two of the six changes that the other side lost were finished, but the agent had left them in `git stash`. Counted as solved it is 70 against 74, -5.1 points (-10.8 to 0.0). That is still inside the bar, but nearer to a loss.
- With 78 changes only a large difference shows, of about 15 points. The 5 points of the headline rest mostly on the questions.
- The agent's runs are longer with KVDeck because it ran larger tests and waited for its turn in our test box. KVDeck itself takes 0.2 seconds a step. The difference may be chance.
- KVDeck puts the text of a file that you ask about beside your question. That did not raise the number of right answers here: 392 with it, 395 without, of 419.
- One model, Qwen4-35B-A3B, one card, Python only. Whether an explanation is good was not tested.

## Seven projects, December 22: KVDeck as it was then

Seven projects, 120 questions each, and Isaac Lab three times with other random seeds. All rows got the same files, swaps, edits and questions. "Now" is KVDeck at [`be839c5`](https://github.com/matlowai/KVDeck/commit/be839c5), with all repairs of December 22. "Before" is the new rule without them.

| Project | KVDeck now | Before | Echo chain | Normal reading |
|---|---|---|---|---|
| Flask | 105 | 106 | 105 | 106 |
| Django, `django/core` | 107 | 108 | 107 | 107 |
| pytest | 108 | 109 | 108 | 111 |
| image-to-3dlab | 120 | 120 | 120 | 120 |
| Space Station 14 | 110 | 111 | 110 | 111 |
| Transformers settings | 112 | 114 | 113 | 113 |
| Isaac Lab, of 360 | **334** | **322** | 339 | 340 |
| **All, of 1,080** | **996** | **990** | **1,002** | **1,008** |

- **The repairs help where they were meant to.** In Isaac Lab KVDeck now was better than before on 18 questions and worse on 6 (sign test p = 0.023). In the other six projects it was better on 2 and worse on 8. That is too few to say more, but it is not a gain.
- **It is still a little behind normal reading.** Only normal reading was right on 18 questions, only KVDeck on 6 (p = 0.023).
- **Most of the gap is copied passages.** Of 120, KVDeck now copied 111 without a mistake, normal reading 118. Mostly one line was missing, or there were one or two too many. Seven of the nine mistakes came from files that nobody had edited, but that had been read again behind a file that looks much like them. On all other questions it is 885 against 890 of 960.
- KVDeck now also thinks less than before: 322 tokens per answer on average, against 651. Normal reading needs 301.

*Tested since:* files that see only the similar lines of the earlier files, and not the whole files. After swaps the answers were as right and the first word came sooner. After edits it was probably a little worse, so KVDeck keeps its rule. [Lines instead of whole files](lines-instead-of-files.md).

## The terminal chat

On December 23 we found that `kvdeck chat` still compiled every file on its own, the old rule. We repaired it and asked the same questions through the chat's own code, before and after, on the same server. The files were loaded with `/mount`, and the question came in a later turn, so no file text stood in the question. The goal was written down first: at least 90 of the 96, and at most 3 behind normal reading on the real files.

| Right | Old chat | New chat | Normal reading |
|---|---|---|---|
| Made-up sets: four similar Python files that set the same name, thinking off, of 96 | 21 | **95** | 96 |
| Real settings files from Transformers, thinking on, of 60 | 25 | **59** | 58 |

- One run, one model (Qwen4-35B-A3B), one card. An earlier run of the made-up sets gave 18, 95 and 91.
- The made-up sets are the hardest case, not the usual one.
- On the real files the old chat also brooded: 2,562 tokens per answer on average, against 382 now and 384 with normal reading.
- Loading eight files took 1.73 seconds instead of 1.57. With eight chats loading at the same moment it took 12.8 seconds instead of 7.3.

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

For 34 of the 480 questions the script had not loaded a file that was needed. Nobody could answer those. Of the other 446, the new rule got 439, normal reading 441, the old rule 351.

**Correction, December 24, 2026:** here stood that choosing the right files now costs more answers than the bricks do. That was a limit of our own test. The script chose the files, not KVDeck, and let in at most 24,000 tokens. Counted again from the plans, without asking the model: with the same ranking and 48,000 tokens a needed file is missing for 6 of 840 questions, not for 46. How well KVDeck itself finds files in whole projects is being measured now.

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

- **It is one run per project**, except for Isaac Lab. A difference of two answers in one project means nothing.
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

**The Isaac Lab set is where the new rule slips.** A typical file there shares 76% of its lines with its nearest twin. We asked the same 120 questions two more times with other random seeds, and added [the echo chain](echo-chain.md), our work in progress:

| Isaac Lab | Echo chain | New rule | Normal reading |
|---|---|---|---|
| Three runs of the same 120 questions, of 360 | **338** | **317** | **339** |

The slip is real: in 26 answers only normal reading was right, in 4 only the new rule. With the new rule the model mixed up twins, missed loaded files and thought almost four times as long. The echo chain did as well as normal reading. [All seven projects](echo-chain.md#on-whole-projects). The new rule ran here without the repair for quotes that Studio has since the same day.

In the first runs, copies of a passage were right 72 of 72 times with bricks and 70 of 72 times with normal reading, over all three sets.

## Prepared files, through the whole program

*December 26, 2026. KVDeck as published (`7e69e0f`), Qwen4-35B-A3B on our Flare fork, thinking on, one RTX PRO 6000 Max-Q (300 W), one seed. A ballpark, not an exact measurement. [The same test a day earlier](#the-same-test-a-day-earlier) stands below.*

Six public repositories that we had not used before: gson, jekyll, libevent, rayon, Newtonsoft.Json and nats.go. The files are loaded, nothing changes, and somebody asks. Three ways of doing it: reading all files anew, a prompt cache that has read exactly these files before, and KVDeck with the files stored. 540 questions, 180 for each way, all answered. They went through KVDeck's own program, only the browser was left out.

Seconds to the first word you see, the middle question, with the fastest and the slowest repository behind it:

| Loaded | Read anew | Prompt cache | KVDeck |
|---|---:|---:|---:|
| 5,000 tokens | 0.29 (0.27 to 0.35) | 0.10 (0.08 to 0.15) | 0.23 (0.18 to 0.43) |
| 60,000 | 2.62 (2.50 to 2.75) | 0.15 (0.09 to 0.27) | 0.35 (0.27 to 0.59) |
| 150,000 | 6.74 (6.59 to 6.95) | 0.17 (0.14 to 0.32) | 0.50 (0.43 to 0.65) |
| 5,000, eight at once | 2.09 (1.69 to 2.15) | 0.34 (0.28 to 0.57) | 0.86 (0.63 to 1.17) |
| 60,000, eight at once | 20.7 (20.2 to 21.1) | 0.54 (0.46 to 0.65) | 0.84 (0.62 to 1.23) |
| 150,000, eight at once | 52.6 (51.9 to 53.0) | 0.77 (0.53 to 0.94) | 1.25 (0.96 to 1.78) |

One at a time there are 12 questions behind each number, eight at once 48.

Seconds to the end of the answer:

| Loaded | Read anew | Prompt cache | KVDeck |
|---|---:|---:|---:|
| 5,000 tokens | 0.40 | 0.21 | 0.46 |
| 60,000 | 2.76 | 0.31 | 0.63 |
| 150,000 | 6.90 | 0.35 | 0.74 |
| 150,000, eight at once | 53.0 | 1.04 | 1.81 |

**Right answers:** 177, 176 and 178 of 180. No difference to be seen.

**Preparing**, not in these seconds: KVDeck stored 60,000 tokens in 4.3 seconds and 150,000 in 11.5. Against reading anew that pays after two questions. Against a prompt cache it never pays while the files stay as they are. With 5,000 tokens it pays after five questions, and to the end of the answer KVDeck was not faster than reading anew.

**So:** if the same files stay unchanged and in the same order, use an ordinary prompt cache. This test says nothing about files that come, go and change. For those see [eight agents](#eight-agents-through-the-whole-program), also through the whole program, and [everyday work](#everyday-work-timed-fairly), without the rest of it. The raw answers are not in this repository yet.

### The same test a day earlier

On December 25 KVDeck (`ab607b0`) was slower in the same questions, repositories and order. The other two ways were as fast as now. First word you see, KVDeck only:

| Loaded | December 25 | December 26 |
|---|---:|---:|
| 5,000 tokens | 0.18 | 0.23 |
| 60,000 | 0.53 | 0.35 |
| 150,000 | 0.71 | 0.50 |
| 5,000, eight at once | 0.82 | 0.86 |
| 60,000, eight at once | 1.72 | 0.84 |
| 150,000, eight at once | 2.97 | 1.25 |

What changed is how much the server reads for a question about files that did not change. Until then it read KVDeck's own list of the files again for every question, 5,058 tokens in the middle with 150,000 loaded. Now only the first question reads it (2,180 to 5,679 tokens), each later one 59 to 96. A list below about 900 tokens is still read every time, so with 5,000 tokens loaded nothing changed (600 and 596), and the seconds did not get better. The slowest repository had needed 6.3 seconds with 150,000 tokens on December 25; now it was 0.65.

## Eight agents, through the whole program

*December 26, 2026, evening. KVDeck as published (`f2de489`), Qwen4-35B-A3B on our Flare fork (`1e61ea8d`), thinking on, one RTX PRO 6000 Max-Q (300 W), one seed for each question. The bars were written down before the first number.*

Eight agents ask one open KVDeck through `kvdeck mcp`. They share a public project of about 60,000 or 150,000 tokens, six of each size. One file is changed as in a real commit, or none, then they ask. The clock starts when the file is saved.

The prompt cache plays in two ways. *Nobody waits:* each agent asks when it wants to, so several read the changed part side by side. *One first:* one agent asks, and the others wait for its first word. That is the best case for a prompt cache, and few programs do it by themselves. All ways have the same short message in front of the files.

Seconds until all eight have begun to answer / until all are done, mean of six projects:

| Loaded, what happened | KVDeck | Prompt cache, one first | Prompt cache, nobody waits |
|---|---:|---:|---:|
| 60,000, file near the front edited | **2.7 / 7.1** | 5.0 / 9.0 | 21.8 / 25.4 |
| 60,000, the same, agents come over ten seconds | **0.9 / 4.9** | 2.6 / 7.3 | 5.1 / 9.8 |
| 60,000, file in the middle edited | **2.8** / 7.2 | 3.4 / 7.2 | not asked |
| 60,000, last file edited | 2.3 / 7.5 | **1.7 / 5.2** | not asked |
| 60,000, nothing changed | 0.8 / 5.7 | **0.5** / 5.1 | as one first |
| 60,000, asked again | 1.8 / 6.3 | **1.1 / 5.0** | as one first |
| 150,000, file near the front edited | **3.3 / 10.0** | 8.8 / 13.5 | 52.1 / 57.1 |
| 150,000, the same, agents come over ten seconds | **1.4 / 6.8** | 7.4 / 12.4 | 36.5 / 40.8 |
| 150,000, file in the middle edited | **3.1** / 8.9 | 5.5 / 9.7 | not asked |
| 150,000, last file edited | 2.8 / 11.7 | **1.9 / 8.3** | not asked |
| 150,000, nothing changed | 1.2 / 6.7 | **0.6** / 6.7 | as one first |
| 150,000, asked again | 2.0 / 7.6 | **1.3 / 6.4** | as one first |

Bold: sooner by our bars than every other way in the row. If "begun" or "done" is bold in no column of a row, no difference is shown. "Over ten seconds": another early file is edited, one agent asks at once and seven more at drawn moments. There the seconds count from each agent's own question, and the longest of the eight waits stands in the table.

- **Right answers are level:** 559 of 576 with KVDeck, 552 with the cache when one asks first, by our counting program. Read one by one it is 568 and 567. Nobody gave an old value for a new one.
- **Why the place of the edit matters:** the cache has to read everything behind the edited file again. With 150,000 tokens and an early edit that is 155,000 tokens when one asks first and 1.1 million when nobody waits. KVDeck stores the edited file again and read 33,000 in all.
- **Where the cache is sooner** there is little to read again, and KVDeck reads more: 22,000 tokens against 10,000 after an edit of the last file, with 150,000 loaded. Its lists of files and links are part of that. The model also thinks a little longer with KVDeck, 174 tokens in the middle against 125.
- **The afternoon of the same day** KVDeck `ac3524e` needed 6.7 and 15.1 seconds for the early edit with 150,000 tokens, the cache 8.9 and 13.7 or 51.8 and 56.3. Between the two runs three things changed: the message in front of the files, the lists that are now [read once for all](../CHANGES.md), and the engine. This test cannot say which of them did what.
- **Two very long answers,** one with KVDeck and one with the cache, stand behind the last file with 150,000 tokens. In the middle of the six projects it is 2.8 / 9.1 and 1.9 / 6.1.
- **The computer was not idle.** 8 of 24 rounds began with a load average above 10 (of 128 threads). The others alone give the same picture (3.4 / 10.5 against 8.9 / 13.4 and 52.3 / 57.3 for the early edit with 150,000 tokens).

Agents that use tools were not measured, nor a KVDeck that has had a quiet moment since the edit. For the round over ten seconds five of the twelve decks (six projects, two sizes) had no fitting next commit for a second early file; there we took a commit back instead. The raw answers are not in this repository yet.

## Large projects and large files

*December 24, 2026. Qwen4-35B-A3B on our Flare fork, asked at the model server itself, not through KVDeck.*

**Stored files are read as well as plain text, up to 767,000 tokens.** The same files, order, questions and seeds both ways, 60 questions at each size, one answer each way. Short questions with an answer that a program can check:

| Loaded | Right with stored files, of 60 | Right with plain text, of 60 |
|---|---:|---:|
| 102,000 tokens | 58 | 59 |
| 304,000 | 60 | 60 |
| 617,000 | 55 | 56 |
| 767,000 | 53 | 52 |
| **Together, of 240** | **226** | **227** |

What gets lost at great depth is lost by the model, not by storing. The model's first token came after 0.1 seconds at every size with stored files, and after 0.2 to 0.6 with the same text in the server's prompt cache. Storing 793,000 tokens took 69 seconds. A loss of less than about 4 points would not have been seen, and nothing was edited here.

**Large files, stored whole:** 38 files of 24,000 to 141,000 tokens from 12 projects, with four other files beside each. 404 of 421 answers were right with stored files, 402 with plain text. With the files above 85,000 tokens it was 76 of 79, and 93 of 98 with plain text.

## Everyday work, timed fairly

*December 24, 2026. Qwen4-35B-A3B on Flare, RTX PRO 6000 Max-Q (300 W) next to a second busy card, one run in each of two server modes, one seed.*

**In everyday work a whole answer takes about as long with KVDeck as with normal reading and a prompt cache that works.** KVDeck is ahead when files come and go, and behind right after an edit.

One earlier table ([seconds in whole sessions](how-a-perfect-law-fell.md)) gave normal reading less help than it can have. The server can only go on from the end of a message or from a place it was told to remember, and there our program had named no such place. This time it named one after every file, and before each part of normal reading we emptied the card, so that nothing of KVDeck's was in the way.

One to three people work on four real projects (Flask, pytest, Django, image-to-3dlab), about 17,000 tokens a question. Seconds from the change of files to the first word, mean. The first word here is the model's first token, which belongs to its thinking. The first word of the answer itself comes later:

| What happened before the question | Questions | KVDeck | Normal, working cache | Normal, no cache |
|---|---:|---:|---:|---:|
| Nothing | 53 | 0.06 / 0.07 | 0.08 / 0.06 | 1.52 / 1.64 |
| A file came in or went | 19 | **0.21 / 0.23** | 0.83 / 0.87 | 1.50 / 1.66 |
| A file was edited | 8 | 0.95 / 1.09 | **0.50 / 0.39** | 1.60 / 1.69 |
| All together | 80 | 0.18 / 0.21 | 0.30 / 0.29 | 1.53 / 1.65 |
| All together, to the end of the answer | 80 | 0.78 / 0.85 | 0.76 / 0.74 | 2.05 / 2.18 |

**What is not in these seconds** (added December 24, 2026): the work KVDeck does itself before it sends a question. The script did that part beforehand. With one person it should change little. With eight people at one KVDeck it may use up the lead in ordinary work that is told below. For files that do not change we have now measured [the whole program](#prepared-files-through-the-whole-program).

The first number is the server mode that KVDeck starts (`throughput`), the second the server's own default (`balanced`). For "all together" the difference could be chance in both modes.

**What KVDeck needs beforehand:** it had read every project once, 8 to 38 seconds each. That is not in the table.

**After an edit** KVDeck reads the file again, behind the files in front of it, and today it starts only when the question comes. There is now a setting that starts when the file is saved (`compile_on_save`, off by default). In a first test with one person, one second after a save or later, the first word came after 0.15 s instead of 0.30 s, and with three long answers running beside it after 0.21 s instead of 0.79 s (15 questions each, one seed). A question in the very second of the save gains nothing. Before we switch it on for everyone we want a larger test.

Since December 26 the files stored behind the edited one go along as plain text in that moment, if KVDeck expects that to take a second at most. The seconds in the table are from before that. [What it brings and costs](how-a-perfect-law-fell.md#right-after-a-commit).

**Eight people at once:** in ordinary work 0.43 / 0.39 s with KVDeck and 0.69 / 0.80 s with the cache, which could be chance too (56 questions). In projects full of look-alikes, with half the files changed before every question, KVDeck is clearly slower: 17.5 / 19.5 s against 8.6 / 10.1 s (27 questions). This is the case we do worst.

**Right answers:** in the run these sessions come from, KVDeck had 802 of 862 right and normal reading 801, over many projects and some stories. On the four projects named above alone it was 256 and 258 of 266. In all of them the needed file was loaded. When we read the misses after an edit, half of them were faults of our own test: right answers refused for their wording, or questions without a sensible answer. Counted again without those it is 808 and 811 of 845.

## One weakness at a time

*December 24, 2026.* Whole projects show how often things go wrong. They do not show why. So we built small questions that each press on one spot, with a dial to press harder: more copies beside the right file, fewer changed lines, more files. The material comes from projects and texts that we had not used before. 665 questions, each asked in three ways: with ordinary reading, with every file stored behind the files before it (KVDeck's way), and with every file stored alone.

Right answers of 100:

| What we pressed on | Questions | Ordinary reading | KVDeck's way | Stored alone |
|---|---:|---:|---:|---:|
| A file beside copies in which one thing is changed | 96 | 98 | 97 | **19** |
| Two to four real versions of one file | 80 | 99 | 99 | **52** |
| How many files are loaded, and which | 88 | 98 | 97 | **5** |
| A value in one file, its name in another | 48 | 96 | 92 | **71** |
| Ordinary questions | 64 | 97 | 95 | 83 |
| A file that is missing beside one like it | 48 | 100 | 98 | 90 |
| The new value after an edit | 32 | 91 | 100 | 97 |
| Start, middle or end, in short and long files | 81 | 98 | 96 | 98 |

**KVDeck's way keeps up with ordinary reading everywhere.** The differences between the two are small enough to be chance.

**A file that is stored alone keeps its text and loses its name.** Where a line stands and how long the file is makes no difference. But put two copies next to the file, and most answers come from a copy: 73 of the 78 wrong answers in the first row are the value of the file next door. With four or eight such copies not one of 32 answers was right. And asked for the list of files, the model leaves most of them out.

What this does not show: it is one model (Qwen4-35B-A3B, thinking on) and one answer a question. The rows have 32 to 96 questions, and the real versions come from only five projects. In the rows with copies we made the changes ourselves. We stored the files one behind the other here. When KVDeck opens a big project it also decides which files stand in front of which, and that choice was not part of this test. One answer with files stored alone never came to an end and counts as wrong.

## And the speed?

*A newer test asks through KVDeck itself and gives the prompt cache its best case: [eight agents](#eight-agents-through-the-whole-program).*

A separate test on the same day. Eight agents each hold eight files out of a shared set of 24, about 315,000 tokens in all. One file is edited, then all eight answer. Mean of 5 runs, thinking on. The wait for the edited file is inside. This first table is from December 22 on a 450 W card (RTX PRO 6000):

| Which file was edited | Read again, bricks | Ordinary cache | All eight done, bricks | Ordinary cache |
|---|---|---|---|---|
| An early one | 14,729 tokens | 409,801 | **10.6 s** | 26.0 s |
| A middle one | 13,011 | 278,965 | **10.5 s** | 21.6 s |
| The last one | 14,993 | 42,948 | 10.0 s | 11.3 s |
| None | 277 | 17 | 9.4 s | **8.6 s** |

The first reading of all files, 14.6 s with bricks, is not in the table. When nothing changes, the ordinary cache is a little faster. Right answers: bricks 318 of 320, ordinary cache 319 of 320. Each question had one clear answer, so this shows speed and not quality.

The same test again on December 23, this time on a 300 W card (RTX PRO 6000 Max-Q), with one more setting changed: the model's lookup table was fully in memory. So compare bricks with the ordinary cache inside each table, not the two days with each other.

| Which file was edited | All eight done, bricks | Ordinary cache |
|---|---|---|
| An early one | **7.4 s** | 28.1 s |
| A middle one | **7.6 s** | 21.2 s |
| The last one | 8.3 s | 9.4 s |
| None | 7.1 s | 8.4 s |

The last row is no win for bricks: one slow run of the ordinary cache (17.9 s) makes its mean. By the median the ordinary cache stays ahead when nothing changes, 6.2 s against 7.3 s. First reading of all files: 17.7 s with bricks, 47.1 s without. Right answers: bricks 320 of 320, ordinary cache 318.

The raw answers are not in this repository yet.
