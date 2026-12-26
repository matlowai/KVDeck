# Engine laws: what still stands

December 22, 2026. The laws in the [record of December](EARLY_DECEMBER.md#architecture--empirical-engine-laws) came from small tests in early December, most of them on one model, Qwen4-35B-A3B. One of them has failed a harder test. Until each law is checked again on each model, read them as working rules, not as guarantees.

## Law 10 is wrong for Qwen4-35B-A3B

### How a law with a perfect score fell

The law, as we wrote it in December:

> **Immutable `T0` Anchor == Extraction Primer (Law #10):** Compile every independent brick behind the exact immutable Slot-0 workspace anchor (`primer == T0`), guaranteeing zero cascading drift on mid-bus edits, evictions, and variable-length whole-file swaps across `llama.cpp`, Flare/Helios, and PyTorch/`transformers`.

**December 8.** We are about to film a demo. One edit, and a loaded file turns invisible: it is in memory, and the model swears it is not there. A quick evening of tests clears the engine and finds a pattern. When the text in front of every brick is the same, and lists the workspace files, the demo works: 12 checks out of 12. We call it Law 10 and film the demo.

**December 22.** We rebuild the demos for the new Studio and ask harder questions, about files that look alike. Bricks go invisible again. First suspect: moving a brick. We even announced it. Then a moved brick scored 8 of 8, and a brick that had never moved scored 1 of 8.

**The clue was in our own logs.** The December notes already had a brick that failed without moving. And the 12 out of 12 was three scenes, run once each, in which every value had a name of its own. We ran the same test again: the first answer came back with the same length, 516 tokens. Then we ran every scene eight times, and got 19 of 24.

**The twist.** Law 10 told us to give every brick the same start. The same start is what makes them hide each other. Let each file see the ones before it, and they stop.

What we took from it: one perfect run is a hint, not a law. And ask questions that more than one file could answer.

### The numbers

**The old law in short:** compile every file behind the same fixed opening text, and bricks stay right after edits, removals and swaps.

**What happens:** bricks compiled behind the same text can hide each other. The model then says a loaded file is missing, or gives another file's value. It is worst when files look alike.

Four files that all use the same setting name, 32 values, Qwen4-35B-A3B on Flare, thinking off. (Corrected the same day: an earlier version gave the test's total sizes, 8k and 32k, as tokens per file.)

| Tokens per file | Old law | Each file behind the files before it | Normal reading |
|---|---|---|---|
| 1,600 | 8 / 32 | 32 / 32 | 32 / 32 |
| 6,528 | 7 / 32 | 32 / 32 | 31 / 32 |

Reorder test, 8 files, about 2k tokens in all, 24 questions, two runs: old law 19 and 17, new rule 24 and 24, normal reading 24 and 24.

**A larger reorder test:** eight new sets of 8 files, 256 questions, thinking on, one run. We asked it in two ways:

| Asked | Old law | New rule | Normal reading |
|---|---|---|---|
| Straight at the model server, small files (about 330 tokens) | 179 / 256 | 241 / 256 | 256 / 256 |
| Through KVDeck Studio, same small files, forced to be bricks | not run | 256 / 256 | 256 / 256 |
| Through KVDeck Studio, files of about 1,800 characters | not run | 256 / 256 | 256 / 256 |

The misses at the server are mostly files that were compiled late and then moved far forward: the model says they are not loaded. Through Studio the same files in the same order were all right. (On its own, Studio sends files under 900 characters as text, not as bricks.) The reason is the first page of the prompt: the raw test puts an index sheet there, with a few lines of every file, and the model takes some files for entries in that list. With Studio's first page, or one that says nothing about files, 243 of 243 answers about files that had moved forward were right, against 200 of 243 with the index sheet. [More in the journey pages](journey/how-a-perfect-law-fell.md#the-second-fault-our-own-map). If you join bricks with your own prompt, test a new order first.

**Why we missed it:** the December test ran each scene once, and every value had a name of its own. Repeated eight times per scene, it gives 19 of 24, against 24 of 24 for normal reading.

**It is not only Qwen4.** Inkling 2 Mini, which has no recurrent layers, and Muse Glimmer 1.5 30B show the same fault. Four files of 2,048 tokens that share a setting name, thinking off, values right for the files that are loaded:

| Model | Joined | Old law | New rule | Normal reading |
|---|---|---|---|---|
| Inkling, 24 sets | Same order | 30 / 96 | 96 / 96 | 96 / 96 |
| | New order | 34 / 96 | 96 / 96 | 96 / 96 |
| | Edited, one file removed, new order | 33 / 72 | 72 / 72 | 72 / 72 |
| Muse, 8 sets | Same order | 6 / 32 | 32 / 32 | 32 / 32 |
| | New order | 3 / 32 | 32 / 32 | 32 / 32 |
| | Edited, one file removed, new order | 6 / 24 | 24 / 24 | 24 / 24 |

Muse ran in our own PyTorch test engine with its 4-bit weights, not in KVDeck. One run per model.

**Also without recurrent layers, on real files** (December 25, 2026). Eight real files, three of them compiled behind the opening text only, as law 10 wants it. 64 questions for a name that another loaded file sets to another value, thinking on. Right answers, first and second run:

| Model | Normal reading | Three files under the old law | The three compiled again behind the others |
|---|---|---|---|
| Qwen3-8B, attention only | 55, 55 | 31, 27 | 55, 56 |
| Inkling 2 Mini, no recurrent layers | 60, 59 | 28, 36 | 60, 60 |
| Qwen3.5-4B, 24 of 32 layers recurrent, one run | 57 | 21 | 55 |

Names that only one file sets lose less (33 questions, same order of columns): Qwen3-8B 32, 31 / 31, 29 / 32, 32; Inkling 33, 33 / 30, 32 / 33, 33; Qwen3.5-4B 33 / 25 / 32. In all 64 questions the file with the other value stood in front of the asked one; the other order is not tested. Not tested either: Muse and Gemma 4 with these files, and how often this happens in use. The two Qwen models ran in our own PyTorch test engine. [The whole story, with a wrong guess of ours](journey/other-models.md#december-25-real-files-and-a-wrong-guess).

**Still wrong on Muse:** the file order. After a new order, bricks under the new rule got the first and last file right in 2 of 8 cases, normal reading in 8 of 8. In all 6 cases with a wrong first file, Muse named the file that was compiled first.

With setting names of their own, Inkling's bricks under the old law got 83 of 96. Questions like that hide most of the fault.

**What is not to blame:** moving a brick. The position shift was exact wherever we compared it.

**What goes wrong, first look inside Qwen4:** a brick keeps its content, but the model loses track of which file each line belongs to. The loss sits in the stored keys and values together. Putting back the good ones for only the file's title line and the line that is asked about brought 32 of 96 right answers up to 96 of 96. (Four files of 320 tokens with the same setting name, first answer token only, PyTorch.)

**The new rule:** compile a new file behind the files that are already loaded. Since December 26 KVDeck Studio takes the text that the server read last, which may also hold some files that have left since. [Why](journey/how-a-perfect-law-fell.md#one-new-file-and-everything-was-read-again). Later the file can be moved, taken out and put back without compiling it again. After an edit, only that file is compiled. What this costs:
- A brick belongs to its workspace. It cannot simply be reused in another project.
- When a file in front is taken out, a look-alike file behind it can no longer be quoted word for word. KVDeck Studio now compiles such bricks again. [Before and after](journey/how-a-perfect-law-fell.md#when-a-file-leaves).
- Files are compiled one after another. In a large project one new file could make the server read all loaded text again, 20 to 25 seconds. Since December 26 that happens only now and then.
- A brick carries traces of the files that were in front of it, also of some that had left before it was compiled. KVDeck Studio therefore never puts a hidden file in front, and "forget" compiles every loaded brick again that was compiled behind the forgotten file. The recorded history on your own disk still keeps copies of files that were loaded when a question was asked.

**On whole projects** (Flask, `django/core`, pytest, image-to-3dlab, files swapped in from RAM, thinking on, one run each): new rule 439 of 480, normal reading 441, old rule 351. [Details](journey/real-codebases.md).

**Since December 23** the terminal program and the watcher (`kvlink/os_core/`) use the new rule too. The `kvdeckd` daemon for Pi works with text and compiles no files. Before that, only Studio did. [Before and after](journey/real-codebases.md#the-terminal-chat). While `kvdeck chat` waits for your next line, it also compiles files again by Studio's rule: when a deleted line stands in their front, or when two look-alikes never read each other. A question typed before that is done is answered with the files as they are. The first watcher rule and the first loaded file still share the same opening text.

## To check, law by law and model by model

"Open" means not tested again since this finding. Earlier results stay in their receipts, but most used questions that only one file could answer, so they could not show this fault.

| Law | Qwen4-35B-A3B | Muse Glimmer 30B | Inkling 2 Mini | Gemma 4 | Qwen2.5-14B, Llama 3 |
|---|---|---|---|---|---|
| 1 Warm start of 512 tokens | Open. 768 tokens did not cure the fault above | Open | Open | Open | Open |
| 2 Whole files, 4k to 8k | Open | Open | Open | Open | Open |
| 3 Link table before the question | Open. Helps with file order, does not cure the fault | Open | Open | Open | Open |
| 4 Tool descriptions at the end | Open | Open | Open | Open | Open |
| 5 Small files as text | Open | Open | Open | Open | Open |
| 6 Patchable map | Open | Open | Open | Open | Open |
| 7 Nothing extra for one file | Open | Open | Open | Open | Open |
| 8 Most relevant file last | Open | Open | Open | Open | Open |
| 9 Only name what is loaded | Open | Open | Open | Open | Open |
| 10 Same text in front of every brick | **Wrong** | **Wrong**, small run | **Wrong** | Possibly wrong, open | Possibly wrong, open |

Law 10 is also **wrong** for Qwen3-8B and Qwen3.5-4B (December 25, above). The other nine have not been tried on them.

Order: Muse and Inkling first, then Gemma 4. Qwen2.5 and Llama 3 come last. On Muse only law 10 has been tried so far.

Each check needs files that share names, several runs, edits, removals and a new order, and normal reading of the same text beside it.
