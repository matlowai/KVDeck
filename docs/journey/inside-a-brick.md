# Inside a brick

**A brick keeps its content, but its lines lose the name of their file. The model seems to tie a line to a file only after it has seen the same kind of line in a file with another name.**

| | |
|---|---|
| Date | December 22, 2026 |
| Model | Qwen4-35B-A3B |
| Engine | PyTorch, not our fast server |
| Sizes | 3 or 4 files of 320 or 384 tokens. The question "how many files?" used 8 files |
| Runs | One run per result, over 4 to 32 sets of files |
| Scoring | First answer word only, thinking off |

These are first results on small files, and the explanation is our best guess so far. [Back to the short story](README.md)

## It is the model, not the server

We built the same bricks in plain PyTorch. The fault was there too, so a bug in our server is not the cause. 32 sets of files of each kind:

| Files | Old way | Read in one go |
|---|---|---|
| Code that shares a setting name | 45 of 128 | 128 of 128 |
| Code with names of its own | 119 of 128 | 128 of 128 |
| House rules, nearly the same text | 109 of 350 | 350 of 350 |
| JSON settings | 93 of 364 | 364 of 364 |
| Code where one line differs | 28 of 120 | 120 of 120 |

"Old way" means that each brick was compiled behind the same opening text and saw no other file.

In the first row, all 83 misses were values from *another* loaded file. The model had not forgotten the values. It handed them out under the wrong name.

## "How many files are there?"

Four workspaces with eight files each. We asked how many files were loaded.

| Setup | Answers |
|---|---|
| Old way | 1, 1, 1, 1 |
| Compiled behind five made-up files, which were then taken away | 7, 7, 7, 7 |
| Normal reading | 8, 8, 8, 8 |

With the old way, the model also denied 10 of the 32 files that were loaded. It never claimed a file that was not there.

A brick that is read alone seems to carry the idea "I am the only file". Join eight of them, and you have eight files that each think so.

## Where the label sits

A stored memory has two parts for every token: a **key**, which decides who finds it, and a **value**, which says what is found. We took bricks made the old way and put back pieces from a normal reading. 24 sets, 96 questions:

| Put back | Right |
|---|---|
| Nothing | 32 |
| Keys only | 26 |
| Values only | 56 |
| Title line of each file | 35 |
| Only the line we ask about | 82 |
| **Title line and the line we ask about** | **96** |

About 18 of each file's 320 tokens are enough. Keys and values must come together. It also works in reverse: put that one line from an old brick into a good memory, and only 15 of 96 answers are right.

The damage is not in one spot of the model. Repairing layers 15 to 31 gave 93 of 96, and no single layer was enough.

## What a brick must have seen

We put different files in front of a brick while it was compiled, and took them away again. JSON files, 16 sets, 174 questions:

| In front while compiling | Right |
|---|---|
| Nothing (old way) | 46 |
| A copy of the file itself | 31 |
| Same name, other values | 20 |
| Other name, same values | 85 |
| **Other name and other values** | **163** |
| Three files with other names and other values | 174 |

Both have to differ. In another round, three unrelated code modules in front hardly helped the JSON files: 85 of 271, against 69 with nothing and 250 with one similar file.

That gives our working explanation. To learn "this line belongs to *this* file", the model needs a contrast: the same kind of line, in a file with another name. Read alone, there is nothing to tell apart, so the label is never written down. That "who has what" lives in the stored states was shown before us by [CarryKV](https://arxiv.org/abs/2612.12618) and [Models Take Notes](https://arxiv.org/abs/2606.17107). Ours agrees.

**Where it does not fit yet.** For code files that differ in a single line, one such file in front did almost nothing (14 of 62, against 13), and three gave only 23. For house rules, three gave 145 of 174. Our automatic way of making the contrast files may be to blame, because it also renamed things that should stay. In one check with the shared name kept, 61 of 64 were right, up from 42. We have not settled it.

## Could a small correction fix it?

We tried, and it made things worse. See [What did not work](what-did-not-work.md#correcting-the-stored-values).
