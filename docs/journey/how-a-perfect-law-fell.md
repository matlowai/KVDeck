# How a perfect law fell

*"KVDeck" in the tables of this page means KVDeck Studio. `kvdeck chat` used the old rule until December 23; [now it follows the new one](real-codebases.md#the-terminal-chat). With seven or more files loaded, the runs also mixed the files' recurrent states in another way than Studio's ordinary chat does: [what that means](real-codebases.md).*

**Law 10 told us to compile every brick behind the same opening text, and it passed 12 checks out of 12. Harder questions showed that the same opening is not enough: a brick that has not seen other files of its kind can be hidden by them.**

| | |
|---|---|
| Date | December 5, 8 and 22, 2026 |
| Model | Qwen4-35B-A3B |
| Engine | Flare, our GPU server |
| Sizes | 384 to 6,528 tokens per file, given with each result |
| Runs | One run per table, over several sets of files. The number of sets is given each time |

[Back to the short story](README.md) · [The state of all ten laws](../ENGINE_LAWS_STATUS.md)

## Words we use

- **Brick:** a file that the model has read once, stored as pieces of its working memory.
- **Compile:** read a file and store the brick.
- **In front:** the text the model has already read when it compiles the brick.
- **Old law:** every brick is compiled right behind the same opening text, and knows no other file.
- **New rule:** every new brick is compiled behind the files that are already loaded.
- **Normal reading:** the model reads the whole text in one go, no bricks. This is what we compare with.

## December 5: the warning we wrote ourselves

Our [first README](https://github.com/matlowai/KVDeck/blob/3962776/README.md) already held the clue. With eight overlapping Python files, joined files gave 22 of 24 values right, but named the right file only 16 of 24 times. We advised a different mode for such code. Three days later we wrote a law that did not mention it.

## December 8: a perfect score

We were about to film a demo. After one edit, a loaded file turned invisible: it was in memory, and the model said it was not. An evening of tests found a pattern. When the text in front of every brick was the same, and listed the files of the workspace, the demo worked. 12 checks out of 12. We called it Law 10.

## December 22: the wrong suspect

We rebuilt the demos and asked about files that look alike. Files went invisible again. We suspected the move: a brick that is compiled in one place and used in another. We announced it.

Then we tested the suspect alone. Eight sets of files each:

| Brick | All answers right |
|---|---|
| Moved, another file in front when compiled | 8 of 8 sets |
| Never moved, no file in front when compiled | 1 of 8 sets |

Moving was innocent. We took the announcement back. The difference was what the brick had seen before it.

## The clue in our own notes

The December notes already had a brick that failed without moving. And the 12 out of 12 was three scenes, run once each, in which every value had a name of its own. We ran the same three scenes eight times. All values were right in 19 of 24. Normal reading got 24 of 24.

A perfect score from one run is a hint, not a law.

## How bad it is

Four files that share a setting name, 8 sets of files, thinking off:

| Tokens per file | Old law | New rule | Normal reading |
|---|---|---|---|
| 1,600 | 8 of 32 | 32 of 32 | 32 of 32 |
| 6,528 | 7 of 32 | 32 of 32 | 31 of 32 |

We made a mistake here too. An early version of this table gave the total size of the test as the size of each file. It is corrected.

A larger test shuffled eight small files of about 330 tokens each. Eight sets, 256 questions, thinking on, one run, asked straight at the model server:

| Old law | New rule | Normal reading |
|---|---|---|
| 179 of 256 | 241 of 256 | 256 of 256 |

So the new rule is much better, and at this point it still lost 15 answers. That led to the next find.

## The second fault: our own map

The misses had something in common. They were about files that were compiled late and then moved forward. The model said that such a file was only listed, not loaded.

Through KVDeck Studio, our web page, the same questions went right. So we took both prompts apart and swapped the parts one by one. The culprit was the first page. Our test put an **index sheet** there: a list of the files with a few lines copied from each, and the sentence that every file listed is loaded in full.

New rule, five sets of eight files (about 330 tokens each), 81 questions about files that had moved forward, each asked three times, thinking on:

| First page | Right |
|---|---|
| Our index sheet | 200 of 243 |
| Index sheet, without the lines copied from the files | 205 of 243 |
| Index sheet, without the sentence that all files are loaded | 194 of 243 |
| Index sheet, files listed in the order of compiling | 226 of 243 |
| File names only | 239 of 243 |
| **A page that says nothing about files** | **243 of 243** |
| Studio's own first page | 243 of 243 |

In all 43 misses of the first row, the model said that it could not see a file it needed. No single line of the sheet is to blame. *Why* the sheet does this is **open**.

One more surprise: adding "Answer only from the files that are mounted right now. If they do not hold the answer, reply exactly: NOT MOUNTED." to the old prompt made it worse, 165 of 243. A well-meant rule can teach a model to doubt what it has.

These are two different faults. A neutral first page does not save the old law: in two later tests of 32 questions (PyTorch, 8 files of 384 tokens, thinking on) it still got only 10 and 16 right.

## What we do now

KVDeck Studio compiles each new file behind the files that are already loaded. Since December 26 [some that have left](#one-new-file-and-everything-was-read-again) may stand there too. After an edit, that file is compiled again at once. Those stored behind it go along as text or wait for a quiet moment ([right after a commit](#right-after-a-commit)). Since December 27 they are then stored behind the other files as those are stored ([the setting](../STUDIO.md#settings-worth-knowing)). The price:

- A brick belongs to its workspace. It cannot simply be reused in another project.
- Files are compiled one after another. Since December 22 the files in front are read once, and not again for every brick: 45,820 tokens instead of 232,929 for eight real files.
- A brick carries traces of the files that stood in front of it, also of some that had left before it was compiled. When you ask Studio to forget a file, it compiles the bricks behind that file again.
- **"Forget" does not reach the history yet.** For its "what changed since then" view, Studio keeps a full copy of every file that was loaded when you asked a question. The copy lies in a database on your own disk and stays after "forget". In a git project, a copy also goes into the project's own `.git` folder, outside any commit. Undo keeps the text from before an edit on your disk too, also after KVDeck is closed, until you forget the file ([what stays where](../STUDIO.md#what-stays-on-your-disk)). If a password was in a file, change the password.

On [four whole projects](real-codebases.md) the new rule answered 439 of 480 questions, normal reading 441, the old law 351. The next idea is [a much shorter front](echo-chain.md).

The terminal program and the file watcher followed on December 23. The `kvdeckd` daemon for Pi works with text.

## When a file leaves

A brick stores wording that also stood in front of it as "the same as before". Take the file in front away, and the wording often cannot be quoted exactly any more, above all where files look alike. Facts are not hit.

Since the afternoon of December 22, Studio looks for this. When a file leaves, or an edit removes the wording, every brick that shared at least 16 words in a row with it is compiled again. Until December 24 a question waited two seconds for that, and what was not ready went along as plain text. Now it waits only for a compile that is already running. The rest goes along as text and is compiled after the answer. After five questions without a pause, the next one waits up to two seconds, as before. If the file comes back, the old version of the brick is still there.

Copies of 6 lines or a paragraph after the first half of the files was taken out, asked through Studio, thinking on, one run:

| Files | Before | Now | As plain text |
|---|---|---|---|
| Settings files from Transformers, nearly identical, 8 sets | 19 of 32 | 28 of 32 | 29 of 32 |
| Look-alike rule sheets | 0 of 8 (4 sets) | 12 of 12 (6 sets) | 8 of 8 (4 sets) |
| Ordinary library files | 15 of 16 | 16 of 16 | 15 of 16 |

Facts, a new order of the files, and questions over all files were as good as before. In 11 of the 32 answers in the first row, some files went along as text.

**A fault in the first version, repaired the same day.** A brick could go back to an older version of itself that did not know one of the files loaded now. The two files then hid each other, and the model gave the value of the wrong one. It took a rare order of steps: load a file, swap it for another, add a third, bring the first one back in front, take the third one out. In our random tests 1 of 120 orders did it. We then played that order of steps on 8 sets of nearly identical settings files. It did harm in 5 of them: 22 of 51 answers were right before the repair, 51 of 51 after it, and 51 of 51 with plain text. If you use a version from the afternoon of December 22, please update.

**Licence headers** were left out at first, because almost every file shares them. Now they are compared as well: when the last loaded file that a brick had read the header in is taken out, that brick is compiled again. Copies of licence lines from files that share only the licence, half of them taken out (4 sets): 6 of 16 before, 15 of 16 now, 15 of 16 as plain text. Taking out one of 20 files sends back 1.6 bricks on average with files from Transformers, and 0.6 with the Python library. One row looked weaker, licence lines after an *edit*: 23 of 27 with the change, 26 of 27 without it and as plain text (9 questions, 3 samples each). We looked into the requests: both versions had joined the same bricks, 143 of 143, so the change cannot be the cause.

That stored text goes stale after an edit was described before us, for example in [Contiguity, Not Importance](https://arxiv.org/abs/2609.17983). What follows is a case that we did not find there.

**One edited line** could slip through when a project holds several versions of a file that differ every few lines. The edited file was then quoted with its *old* line, because a later brick still said "that file has this line too". After an edit, a later file that still has the old line is now read again, when the two files have at least a fifth of their lines in common.

| Copies of six lines, December 22 | Before | With this repair | Files as plain text |
|---|---|---|---|
| Out of the edited file, versions that differ every 4 lines | 16 of 24 | 24 of 24 | 23 of 24 |
| Out of the edited file, an import line was edited | 5 of 10 | 9 of 10 | 9 of 10 |
| Out of the other files, first kind | 43 of 48 | 43 of 48 | 47 of 48 |
| Out of the other files, second kind | 18 of 20 | 19 of 20 | 17 of 20 |
| Versions that differ every 40 lines, edited file and others | 34 of 36 | 34 of 36 | 33 of 36 |
| Eight look-alike settings files, edited file | 55 of 56 | 54 of 56 | 56 of 56 |
| Eight look-alike settings files, the others | 20 of 20 | 20 of 20 | 20 of 20 |

Qwen4 in Studio, thinking on, one run. The old line came back where plain text had it right 11 times before, and once with this repair. In that one case every brick was up to date. The other files rightly have the usual line, and it won over the edited one. We asked that question six more times: right 6 of 6 with the repair, 5 of 6 before.

**That second cause may be our own doing.** The edits in this test were made by a script and often made no sense, like the import above. A model can take such a line for a mistake and "correct" it.

**First trial with real edits.** We took commits that changed the same line in five or more files, and gave only one or two of the files their edit, as in the middle of a refactoring. Eight sets, 58 questions, one run: 42 right with the rule before this repair, 51 with it, 53 with normal reading. The old wording of an edited line did not come back at all. The rule before had a worse fault: 7 times it quoted the *new* wording out of a file that nobody had edited. With this repair that did not happen. It was a trial on sets that we had looked at.

**The larger test**, on 33 new sets with 259 questions, asked twice, with the rules for judging it written down first:

| Right | Real commits, of 308 | Edits made by a script, of 202 |
|---|---|---|
| Normal reading | 298 | 191 |
| **KVDeck with this repair** | **290** | **192** |
| A stricter rule, *exact repairs* | 299 | 186 |

Eight of the 518 answers per row were still missing. A close version of this repair was better than the rule before it on 37 questions and worse on 14 (sign test p = 0.0018). The stricter rule and this repair are a draw, 23 to 20, so KVDeck keeps the simpler one. What is left of the gap on real commits seems to sit in one place: the *first* file, when it is the one that was edited. It has no other file in front. We saw that only after looking at the answers, so it got a test of its own.

**The first file, a fresh test** with 21 new sets of real commits, asked twice. In front of the edited file we put a short note: which later files still hold the old line, and that line. It costs about 420 tokens per edit, and no other brick is read again.

| Right | Which files hold the old or the new line, of 168 | Copies, of 336 | All, of 504 |
|---|---|---|---|
| Normal reading | 164 | 315 | 479 |
| **KVDeck with the note** | **163** | **313** | **476** |
| KVDeck now | 136 | 314 | 450 |

On the lists the note was better in 11 of the 21 sets and worse in 1 (sign test p = 0.006). Over all questions it was better in 12 and worse in 4 (p = 0.08). It is rarely needed: among 420 ordinary commits it would apply in 11. It matters when one change runs through many files, such as a renamed import.

**Then we built it into KVDeck, and there it was not enough.** Same sets plus six control sets, 562 answers through KVDeck itself: 530 right without the note, 544 with it, 555 with plain text. Counted by set of files it was better in 9 and worse in 4 (p = 0.27), and the gain could be anywhere from -0.4 to +6.2 points. On 619 other questions, where it should change nothing, it had 592 right against 596. A change has to be better with nothing worse, so **the note stayed out** as a default. Since December 26 it can be chosen in the settings.

For files that share less, only longer shared passages count. In our tests the old line did not come back there, but between a fifth and a third the evidence is thin. In a folder of 40 look-alike settings files one edit can send up to 23 bricks back. The next question takes them along as text, and they are compiled after its answer.

**What it does not cover:** import lines after a removal, and reworded text.

### Right after a commit

*December 26, 2026.* Another way needs no note: until the quiet moment in which KVDeck stores them again, the files behind the changed one go along as plain text. We asked right after real commits that change the same line in several files, with only one or two of the eight loaded files changed yet: 18 sets from 10 projects, ten of them also inside a deck of 120,000 tokens. The bars were written down first. Qwen4, thinking on.

| Right | As stored | As plain text |
|---|---:|---:|
| Which files hold the old or the new line, about 10,000 tokens loaded | 232 of 284 | 278 of 284 |
| The same, about 120,000 tokens loaded | 119 of 156 | 151 of 156 |
| Copies of lines, both sizes | 275 of 284 | 274 of 284 |

On the lists that is 17.9 points more (95% range 8.7 to 28.2, whole projects drawn again). On copies the range is -3.8 to +3.8, so a small loss is possible. **So this is now what KVDeck does** ("Questions right after a change"). For decks where the files are too many, a part was added [on the same day](#when-old-lines-do-harm).

What it costs and where it ends:

- **One second at most, as KVDeck reckons it.** Asked alone, the first visible word came 0.3 seconds later in the middle of seven decks and 1.4 in the worst. With eight questions at once the first word came 2.5 to 3.2 seconds later in the middle: the second is reckoned for the reading of one question, and the server reads the text for each of them. In a short run with ten files and longer texts (13,568 tokens) the first word came after 6.0 seconds in the middle when all eight had the text, and after 1.6 without it. We tried to share the second among all questions. Then the first word came after 1.7 seconds, but only 3 of 24 questions got the text, so most of the gain in the table would have been lost for many at once. We left it out.
- **Above that second they went along as they are stored,** and the answer could still mix up old and new lines ([for how long](#in-which-order)). Now those with a removed line go as text [there too](#when-old-lines-do-harm). In a deck of 120,000 tokens this is so for 83% of the places at which the changed file can stand (reckoned). In the table the eight files were loaded last, which is the good case.
- **The files were cut** at about 2,000 tokens each. Longer ones reach the limit sooner.
- **One set got worse:** near twins, where the old and the new line differ in one capital letter. Right 12 of 12 as stored and 7 of 12 as text: the new spelling was read into files that nobody had changed. It is one set, so it may be chance.
- Only lists and copies were asked. The coding agent, several edits in a row and other models were not.

### When old lines do harm

*December 26, 2026, looked at afterwards and in short tests, so not settled.* The table above is the middle of a rename: one or two files have the new line, the others still have the old one. Is an ordinary commit as bad? We applied 15 other commits to every file they touch, in decks of 120,000 tokens, and asked with the files as stored.

| Right | As stored | Everything as plain text |
|---|---:|---:|
| Which files hold the old or the new line | 54 of 60 | 53 of 60 |

The changed file was named for its old line in 0 of 30 answers, though 109 stored files still remembered that line. So here nothing had to be repaired.

**What makes the difference is only half known.** We asked seven of the decks that had gone wrong again. The changed file was named for its old line in 29 of 56 answers, so today's KVDeck has the fault too. In these decks the new line was nearly the old one, as with a renamed path. With the new line taken out of the file it was 1 of 28. But such a line is not enough: put by hand into the 15 commits above, it brought the fault in 0 of 30 answers. How the deck is built did not remove it either (13 of 28). What else those commits have in common we do not know yet.

In the two runs behind the default, plain text brought 19.3 points more (11.6 to 27.1) where the lines were alike, and 2.7 (0.0 to 5.9) elsewhere. All these commits were caught halfway, by hand or by a coding agent that is not through yet. Among 457 ordinary finished commits from 20 projects, 49 left another loaded file with a removed line. The default stays: it costs a second at most and helps when it is needed.

**So we asked fresh commits halfway through a rename.** 20 commits from 12 projects, none used before, that rename a thing or move a path in four files or more. Decks of 120,000 tokens, whole files, loaded in the order of the file tree. The change had reached the first file, or the first two. In such decks the files behind the changed one are too many for the one second. The new rule then sends only those that still have a removed line themselves, about 7,000 tokens in the middle.

| Right | Before | With the new rule | Everything as plain text |
|---|---:|---:|---:|
| Which files hold the old or the new line | 122 of 160 | 144 of 160 | 145 of 160 |

That is 13.8 points more than before (95% range 3.9 to 25.7, whole projects drawn again) and 0.6 fewer than plain text (6.5 fewer to 5.0 more). On 168 other questions, among them copies of lines and lists that have nothing to do with the change, it was 3.6 points better (-2.1 to +9.0). **So this is now the default** (`some`).

- **Seconds:** the first word came 0.4 seconds later when one question was asked alone (four decks, once each way), and 1.8 with eight at once (the middle of seven decks, -0.6 to +4.8). For the eight, the changed files had been stored beforehand and the reading speed was fixed.
- **A nearly full card:** with eight such projects at once the server turned 4 of the 16 questions with this text away for a while, 21 times in all, and none without it. One of them was then answered without nine of its files, and without the text.
- **Only decks where the rule acts were asked.** Of 370 renames caught halfway it does something in 116, of 627 ordinary commits in 46. In 88 of the renames even the files with a removed line are too long together, and nothing changes there.
- **Two projects bring much of the gain.** Without them it is 6.6 points (0.7 to 13.4).
- **Unchanged files that are left out of a list are not cured:** 12 answers before, 8 with the rule, 5 with plain text, so within chance.
- The gate before this run asked for a certain kind of mistake, the changed file named for its old line, in half of the wrong lists. It was 8 of 19, and we went on all the same, because the gap to plain text was there. The mistakes are of more kinds than we thought.

What the decks that went wrong have in common beyond this is still open.

### In which order

*December 26, 2026.* Above that second, a question uses the stored files with their old lines until KVDeck has stored them again. So the order counts. Until now KVDeck began with another kind: files that shared a longer passage with the changed one and have lost it. They matter too, but a question gets them as plain text anyway. They cost seconds, not right answers.

In a first look at a real server, 20 seconds after a commit in a deck of 72 files, KVDeck had stored 34 files again, and none of the 28 that still remembered the old line.

Now this comes first, whenever those files are too many to go along as text:

1. **the files that have a changed line themselves.** One change often runs through several files, and all our questions so far were about such files. For the others we do not know whether they do any harm.
2. **then the fewest that bring the rest under the second,** the largest ones, but in the order of the deck. Simply taking the largest first reads nearly three times as much, because each file is read behind the ones in front of it.

Reckoned with KVDeck's own rules on real commits, in the middle of 8 decks each, about 120,000 tokens, seconds after an answer until no question uses a stored file with an old line any more:

| The eight files of the commit | Before | Now | Of these, the ones that have the line themselves: before | now |
|---|---:|---:|---:|---:|
| loaded together | 40 | 24 | 9 | 4 |
| scattered over the deck | 101 | 73 | 95 | 10 |

Then on a real server, a deck of 72 files and about 100,000 tokens, three commits made outside KVDeck, one run each. "Later" is a second question, 20 seconds after the answer to the first:

| Stored files with an old line that a question used | First question | Later |
|---|---:|---:|
| Commit 1, order as before (an earlier run) | 28 | 28, read from its record of what was stored |
| Commit 1 | 28 | 18 |
| Commit 2 | 50 | 39 |
| Commit 3 | 30 | 0 |

The first question gains nothing: KVDeck hears of such a commit only when somebody asks. And it has a price. More files go along as text in between, so an answer can begin one or two seconds later, and in this deck the server read about a third more in all.

**Not measured:** whether more answers are right. We counted what was sent, not how good the answers were. Decks above 100,000 tokens were not tried with a real model.

### Before you ask

*December 26, 2026.* The other way is to begin at the save and not at the question. The setting "Get saved files ready at once" has a third choice for it, `all`. KVDeck hears from the system that a loaded file was saved, or that Git is through, and stores the files behind it again while nobody asks. The order is the one above.

The same deck and the same commits on the real server, question 20 seconds after the commit:

| Commit | Stored files with an old line that the question used: off | all | First word: off | all |
|---|---:|---:|---:|---:|
| 1 | 28 | 0 | 3.3 s | 3.6 s |
| 2 | 50 | 0 | 1.6 s | 2.2 s |
| 3 | 30 | 0 | 2.5 s | 1.8 s |

The first word came about as late as without it: files that were not ready yet went along as text, up to 49 of them. In decks of about 12,000 tokens everything was ready after 4 seconds, and the first word came after 0.2 to 0.3 seconds instead of 0.7 to 1.1 (three pairs of questions).

**Why it is off.** If you save often and ask seldom, it reads for nobody. For 3,860 saves of our own coding agents, with one question at the end of each session, we reckoned six to nine times as many tokens. In time that is little, 0.2 to 1.3% of those hours. KVDeck holds back while others use the server, and gives work that nobody used at most a tenth of the time.

**Not measured:** whether more answers are right, a person's way of saving, decks of more than 100,000 tokens with a real model. It runs on Linux only, and only for changes made on the same computer.

## Files that never met

*Found and repaired on December 22, 2026.* Joining pieces that were stored at different times is normal in other systems, such as [Cache-Craft](https://arxiv.org/abs/2502.15734). The closest work we know shows it for [judges that pick among candidate answers](https://arxiv.org/abs/2601.08343): their choice drifts when the stored candidates have not read each other. We did not find a test with files that look alike.

Load some files, take them out, load others, then bring the first ones back. Now two files can be loaded together although neither has ever read the other. With questions about real settings of ordinary files we saw no harm: 20 of 700 answers took another file's value, and 20 with plain text (December 30, 41 sets of files from 13 projects). When we planted a line of the same name in every file there was some: 48 of 1,392, and 5 with plain text. KVDeck sends the text of the file that you name along, and then it was 11 of 1,709 against 4. In one project of look-alike settings files there was a lot:

| Right, questions between two files that never met | Before | With the repair | Compiled in one go | Files as plain text |
|---|---|---|---|---|
| **Isaac Lab settings** | **30 of 56** | **52 of 56** | 53 of 56 | 51 of 56 |
| Transformers configs | 49 of 52 | 51 of 52 | 51 of 52 | 49 of 52 |
| Space Station 14 | 54 of 58 | 56 of 58 | 56 of 58 | 56 of 58 |
| All three, only 3 to 15% of their lines in common | 73 of 80 | 75 of 80 | 76 of 80 | 77 of 80 |

Real, unedited files, Qwen4 in Studio, thinking on, every question asked with two seeds. In the first three rows the files have at least 15% of their lines in common. In Isaac Lab the model gave the other file's value, or said that a loaded file was not there. The small differences in the other projects may be chance. We do not know why Isaac Lab is hit so hard. Its files are mostly the same names with other values.

**The repair:** when two loaded files have at least a twentieth of their lines in common and neither has read the other, the later one is read again behind the earlier one. That limit is a cautious choice. The evidence below 15% is thin. On December 30 we tried to repair all files that never met, alike or not. On the 41 new sets it did not help (27 mix-ups against 31, of 2,409 answers), so KVDeck does not do it.

**What all repairs together cost** when the files change before *every* question, with 5 to 7 bricks loaded, where small files share a brick (counted without a model): in Flask, pytest and Django fewer than one brick in two questions is compiled again. In image-to-3dlab it is about 2 per question, in Space Station 3, in Transformers and Isaac Lab 4.

What that means in seconds, in whole sessions with real files, 30 questions per project, about 22,000 tokens loaded, one question at a time. It is the time from the change of files to the first word, with all repairs inside. *Measured* on December 22 and again on December 23 with the same sessions, both times on a 300 W card (RTX PRO 6000 Max-Q) next to a second busy card:

| Files change before every question | KVDeck now, Dec 22 / Dec 23 | Normal reading, prefix cache on, Dec 22 / Dec 23 | *In progress:* echo chain for all files, Dec 22 |
|---|---|---|---|
| Flask | 0.19 / 0.15 s | 1.32 / 0.93 s | 0.08 s |
| pytest | 0.24 / 0.22 s | 1.25 / 0.91 s | 0.09 s |
| Django | 0.52 / 0.42 s | 1.36 / 0.96 s | 0.12 s |
| image-to-3dlab | 1.75 / 1.46 s | 1.24 / 1.04 s | 0.17 s |
| Space Station 14 | 1.87 / 1.42 s | 1.29 / 1.00 s | 0.11 s |
| Transformers | 2.14 / 1.75 s | 1.29 / 1.02 s | 0.12 s |
| Isaac Lab | 2.24 / 1.72 s | 1.30 / 0.97 s | 0.10 s |

**Correction, December 23:** the prefix cache was switched on, but it did not help normal reading here. Our program sent the files and the question as one message, and the server can only go on from the end of a message or from a place it was told to remember. So normal reading read all files again every time. In the same sessions on December 22 we had also measured it with such a place after every file: 1.16 to 1.26 seconds in place of 1.24 to 1.36. No project changes sides. When most files stay the same between two questions, a working cache helps much more, and this table does not show that. The fair test of that everyday case came on December 24: [everyday work, timed fairly](real-codebases.md#everyday-work-timed-fairly).

**Why the second time is faster:** heat. This card slows itself down when it is hot, and its reading speed follows its clock almost exactly. After hours of load it read about 17,000 to 20,000 tokens a second, less hot about 24,000. On December 22 we did not record the clock, so for that day heat is our explanation and not a measurement. The second time the model's lookup table was also fully in memory; on the still hot card that alone changed little (normal reading 1.25, 1.24 and 1.16 s in the first three rows). Both ways of reading gain, and no project changes sides.

In these sessions small files share a brick. KVDeck itself keeps every file as a brick of its own. There the echo chain needs another way to limit its fronts. That is being tested, and these seconds do not cover it.

Right answers in these sessions, of 210: 195, 196 and 195 on December 22, and 196 and 194 for the first two on December 23. An estimate that stood here before was too high for KVDeck in the lower four projects, and too low for normal reading.

**So if you swap files before every question, normal reading is faster in the lower four projects.** Three of them are full of look-alikes. Studio's chat does not wait that long: it sends what is not ready as plain text. With a fixed set of files and a few edits the cost stays small. The [echo chain](echo-chain.md) needs hardly any repairs, because a file keeps the similar lines of *all* earlier files. It is not in KVDeck yet: in projects of hundreds of files its fronts need a limit, and on files it had never seen it was 1.1 points behind normal reading. Both are being worked on.

**What this last repair adds:** a few more files are read again after a swap, in ordinary projects almost none. In Space Station the first word right after a swap came after 2.3 seconds in place of 0.9 (December 22, on the hot card), and what was not ready went along as text. With files that were taken out and put back, 200 of 204 answers were right with the repair, 193 before and 198 with plain text (one run).

## One new file, and everything was read again

*Found on December 25, repaired on December 26, 2026.* The new rule had a price that small decks did not show. With 440,000 tokens loaded, one small new file took 20 to 25 seconds to store.

**How it was found.** KVDeck answered 20 questions about the code of a game, in a trial version that also puts files aside which a question does not need. Storing files took 1,661 seconds in all. Many a new file cost as much as reading the whole deck once, and the server's own counter said the same: for a file of 1,472 tokens it had read 443,328 tokens in front of it. KVDeck put the loaded files in front of a new one in the order of the deck. When one of them had left, or a new one stood further forward, the text was a different one from there on. The server can only go on where the text is the same, so it read the rest again. Of several new files, more than one often paid for that.

**What we tried:**

- **New files last.** The same loaded files in front, but the newest at the end. The 20 questions then took 794 seconds of storing. We had asked for a third of the time, so we dropped it. A file that came back still wanted its old text in front, and the server no longer had it.
- **Behind the stored pieces themselves,** without any text. In our trial version of the model server, with 440,000 tokens loaded, six files stored one at a time took 0.09 to 0.77 seconds each. Nothing in front was read again. In the ordinary way they took about 20 seconds. Behind text that the server had read last it was 0.2 seconds for three of the six and 20 for the other three, because the full card had dropped that text. Since December 27 KVDeck does this after an edit, with our newest Flare ([the setting](../STUDIO.md#settings-worth-knowing)). A new file still goes behind the text that was read last. [What we know of the answers](#behind-the-pieces-the-answers).
- **Behind the text that the server read last.** 292 and 281 seconds in two runs. In KVDeck as it is released, where files stay loaded, 150 seconds in place of 395 (19 questions, one run each). This is what KVDeck does now.

**How it works.** KVDeck knows what the server read last, and puts the new file behind it, even if some of those files have left since. It cuts that text before the first file that has changed, that you have hidden or forgotten, or that has left and has wording in common with the new file. Loaded files that are missing in it are put behind it. Text of files that have left may be about a third as long as that of the loaded files. Above that the text is cut too, and the rest is read once more.

**What it gives.** In 14 real projects five files left and three new ones came, four times in a row. The bars were written down first. Qwen4, thinking on.

| | Before | Now |
|---|---:|---:|
| Storing three new files, about 400,000 tokens loaded | 34.9 s | **1.6 s** |
| The same, about 150,000 tokens loaded | 11.3 s | **1.1 s** |
| Exact facts right (965 facts, each asked twice each way: 1,930 answers) | 97.0% | 96.9% |

The seconds are the middle of 28 rounds each. In one session through Studio with another project of that size, the first new file after two had left took 1.0 second instead of 20. A real loss of more than 1.3 points in 100 is unlikely (95%), and more than 2.8 in the smaller decks.

**What it costs, and what we do not know:**

- **Now and then everything is still read once.** In 3 of the 56 rounds a new file had wording in common with one that had left, and storing took 9 to 31 seconds. The server may also drop that text when it needs the room, and KVDeck does not hear of it. Storing behind the pieces themselves would not depend on that text.
- **The limit of a third came after the test,** because above it we had tested next to nothing. Reckoned on the same rounds it would have cut three times, all with 150,000 tokens loaded, at about five seconds each.
- **The weakest place** were new files in the smaller decks after 20 files had left: 6 points fewer right than before. With so few questions that can be chance. It is also the place nearest to the limit.
- **Only facts asked by name were counted.** In the 20 questions about the game, free answers held 1.4 false side statements each, before 1.05. That can be chance too, and we did not ask again.
- **Right answers were not counted** with several people at once, with a changed file in front, with files that come back, or in long conversations. That the program does the right thing there is tested without a model, and in a few short sessions with one.
- **A new file can remember something of files that had left before it came.** Hide or forget such a file, and all that was read behind it is stored again with the next question. In that session the question waited 26 seconds for it.
- **`kvdeck chat` in the terminal does the same,** by the same code, since later that day. In one session with 400,000 tokens loaded, the first new file after two had left took 1.6 seconds instead of 19.5. Two things are stricter there: the text of a file that has left stands in front of a new one only while the file on your disk still has every line of it, and a file taken out of the project leaves no text behind for the next new one. Right answers were not counted there again.

### Behind the pieces: the answers

*December 25, 2026. Asked at the trial server directly, not through KVDeck. Small decks of about 9,000 tokens, Qwen4, thinking on, two seeds.*

| Right | Plain text | Stored as KVDeck did then | Behind the pieces |
|---|---:|---:|---:|
| A name that another loaded file sets too | 182 of 200 | 173 | 178 |
| A value from a file that has left (right: "not loaded") | 120 of 120 | 120 | 120 |
| Which files hold the old or the new line, after a commit | 157 of 168 | 158 | 153 |

The first two rows met the bars that we had set before. Behind the text read last, as KVDeck does it now, they had 181 and 119 right. The last one is open: 2.4 points behind plain text, and the range goes from 8.7 fewer to 5.6 more. The seconds above come from a large deck and these answers from small ones, so we tested right answers in large decks next.

**Large decks, tested on December 27, 2026.** 384 questions about eight large projects, asked twice at the engine, after 1, 5, 10 and 20 commits: 689 of 768 right behind the pieces, 696 behind the text, 689 with everything as plain text. That may be chance or a small real loss. One of five points would have been seen in most cases. The first of the two runs was made with a build of the engine that had one more change, the second with the public one.

## After a branch switch: a way that we put back

*December 26, 2026. Tried, and not taken in.* When Git changes many loaded files at once, each of them is stored behind the text it had in front before, though that text now holds old lines of the others. In one long session four questions waited 168 seconds in all after such a change. The server had dropped those texts and read them again, and the quiet time then stored the same files a second time.

**What we tried.** A changed file goes behind the files that stay as they are, if a line is gone from the text it had in front. Reckoned, the four questions would have cost 44 seconds of storing instead of 285, or 42 instead of 75 if the server had still held everything.

**What came out.** Four Python projects of 150,000 to 233,000 tokens, a real `git checkout` that changes 11 to 24 of the loaded files, the same questions both ways, Qwen4 with thinking. The bars were written down first.

| | As it is | The new way |
|---|---:|---:|
| First word after the switch, mean of four | 9.1 s | 8.5 s |
| Files stored again in the quiet time, all four | 146 | 74 |
| Tokens the server read, first question after the switch and quiet time, all four | 2.43 million | 2.49 million |
| Facts right (688 each way) | 94.8% | 93.8% |
| Of these, lists of which files hold a line (118 each way) | 80.5% | 73.7% |

It was to read less, and did not. So it is not in KVDeck, as agreed before. The lists may be chance (-13.6 to 0 points, 90%), but they are what one would fear when a file has read fewer of the others.

**Why half as many files cost as much.** The server had dropped much of the text in front by then and read it again, and most of that was KVDeck's own doing. After each file that it stored anew in the quiet time it had the server join the whole deck once more. No question ever used that copy, but it needed room on the card, and the server made room by dropping the text that the next files are stored behind. In this test there were 220 such copies. They are gone now. Tried again with two of the projects, the server read 224,000 tokens of text in front in the quiet time instead of 618,000. The first word after an ordinary edit came after 1.0 seconds instead of 3.6 (mean of six edits), and the slowest after 1.5 instead of 7.9.

**What we do not know.** The card was nearly alone in these tests. Whether the new way is worth more now that the copies are gone was not measured.

**Later that day: why the server dropped just that text.** Its rule takes the middle of a chain for free to drop, because in an ordinary conversation nobody goes on from there. But every stored file is such a middle: the next one is stored behind it. So on a full card this text left before old questions that nobody asked again. Our fork of the server now gives it a price (commit `1e61ea8d`). In a day's work with two projects on a full card, 13 edits a run, the server read 0.12 million tokens of text in front again instead of 0.66 and 0.75, and the first word after an edit came after 1.3 seconds (one run) instead of 2.4 and 2.5 (two runs). Before that we had tried it with eight projects at once and asked for half as much reading. It was 38% less, so that trial missed its bar.

## What we took from it

Ask questions that more than one file could answer. Repeat. Suspect your own helpful additions. The long version is [How to test memory bricks](how-to-test-memory-bricks.md).
