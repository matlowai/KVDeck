# Our journey so far: the memory bricks

**We built a way to give a language model its files in separate bricks, as others have before us, and it was fast. Then our best rule for using them turned out to be wrong.** This is the short story, about five minutes. Each chapter links to a page that goes deeper.

*Written on December 22, 2026, last added to on December 27. Work on this is still going on, and we mark what is open.*

## 1. The idea

Before a language model can answer a question about your files, it has to read them. What it has read sits in its working memory, the **KV cache**. Normally that memory is one long strip. Change a file near the start, and everything behind it has to be read again.

We wanted something more like a shelf. Read each file once, store the result as a **brick**, and join the bricks when a question comes. Swap one file, and only that file is read again.

It worked, and it was quick. In early December, on 12 code projects of about 30,000 tokens each (a token is a word or a piece of one), the wait for the first token fell from 3.84 to 0.17 seconds. That was Qwen4-35B-A3B on our llama.cpp server, one run per project. Reading the files beforehand is not in that time, and we did not compare with an ordinary prefix cache. With one answer for each bug, and the files chosen for it beforehand, the model fixed 9 of 12 bugs either way, although our setup was the best of three tried.

We wrote down ten rules for good bricks and called them laws. Our mascot, the penguin archmage, looked very pleased.

→ [The early December record](../KVLINK_ENGINEERING_JOURNEY.md) · [All scores](../SCOREBOARD.md)

## 2. A perfect law

Law 10 said: compile every brick behind exactly the same opening text, and you can edit, remove and swap files without trouble. Its demo passed 12 checks out of 12.

On December 22 we asked harder questions, about files that look alike. Loaded files went invisible. The model said they were not there, or gave us a value from the file next door.

We blamed the wrong thing first. We thought moving a brick broke it, and we said so. Then a moved brick scored 8 of 8, and a brick that had never moved scored 1 of 8. We took it back.

The real cause was the law itself. **Bricks that all start from the same text can hide each other.** With four look-alike files of 1,600 tokens, law 10 got 8 of 32 values right. Normal reading got 32 of 32. (Qwen4-35B-A3B, thinking off, one run over 8 sets of files.)

→ [How a perfect law fell](how-a-perfect-law-fell.md)

## 3. Why our tests were happy

The old scores were real. The tests just could not see this fault. Every value had a name of its own, so one file was enough to answer. Each scene ran once. And we never ran a setup that we knew was bad, to check that the test could fail at all.

How often do files look alike in real projects? Less than our tests suggest, and it depends on the project. In our own code and in NumPy, a typical file shares 9% of its lines with its closest neighbour, if you ignore the values. In the model files of the Transformers library it is about 69%. So some projects rarely meet the look-alike fault, and others meet it all the time. We have looked at four.

But a second face of the fault does not need look-alikes. Files that share almost nothing can still be called "not loaded", because each brick thinks it is alone. Old bricks of such files, nearly all real library code, got 210 of 236 answers right (Qwen4-35B-A3B, thinking on).

So we wrote 15 rules for testing memory bricks. If you build something like this, start with that page. It may be the most useful thing we have.

Then we took four whole projects as they are: Flask, Django's core, pytest and a small 3D tool. Files were edited, removed, and swapped in and out of ordinary RAM. **The new rule, which you will meet in chapter 5, answered 439 of 480 questions, normal reading 441, and the old law 351.** (Qwen4-35B-A3B, thinking on, one run per project.) The old law failed on ordinary code too, most of all when a question compared several files. Later that day we ran seven projects with KVDeck as it is now: 996 of 1,080 right, normal reading 1,008.

→ [How to test memory bricks](how-to-test-memory-bricks.md) · [Bricks on real codebases](real-codebases.md)

## 4. A look inside

Next we opened a brick. The content was all there. What was missing was the label: **the lines had lost track of which file they belong to.**

We asked the model how many files were loaded. There were eight. With law 10 bricks it said one, in all four workspaces we tried. Each brick had been read alone, so each one seems to carry the idea that it is the only file.

Our best explanation so far: the model ties a line to its file only after it has seen the same kind of line in a file with *another* name. A brick that is read alone never gets that chance.

→ [Inside a brick](inside-a-brick.md) · [One weakness at a time](real-codebases.md#one-weakness-at-a-time): 665 questions that show the same thing

## 5. Not only one model

Muse Glimmer 1.5 30B and Inkling 2 Mini show the same fault. The same repair brings their values back: **compile each new file behind the files that are already loaded.** Muse still mixes up the order of the files after a shuffle, and its test was small.

On December 25 we had to correct a guess of ours. Qwen4 keeps a running summary next to the KV cache, and we had come to suspect that this summary was to blame. It is not needed. Qwen3-8B, an ordinary model with attention only, got 31 and 27 of 64 right when three of eight files had been compiled alone. Normal reading got 55 and 55, and compiling the three again behind their neighbours 55 and 56. (64 questions, two runs, thinking on. They ask for a name that two loaded files set differently.)

→ [Other models](other-models.md)

**The rule had a price that small tests did not show.** In a large project, as soon as one file had left, the server read all loaded text again for the next new file, 20 to 25 seconds, and often once more for another one. Since December 26 KVDeck stores a new file behind the text that was read last: 1.6 seconds for three new files instead of 34.9. Since December 27 KVDeck no longer needs that text after an edit: with our newest Flare it stores the files behind the others as those are stored. That took 2 to 3 seconds instead of about 70 in a project of 200,000 tokens. The price: answers may be right a little less often, 689 of 768 in our test, 696 the way before ([the setting](../STUDIO.md#settings-worth-knowing)). → [One new file, and everything was read again](how-a-perfect-law-fell.md#one-new-file-and-everything-was-read-again)

**And the order?** We feared that a stored file would have to keep its place. On December 25 we put the same eight files in a new order and read nothing again: 92.1% right with stored files, 92.1% with the plain text. With three of the files stored alone, as law 10 wants it, it was 60.4%. (Qwen4-35B-A3B, 120 questions about a name that two loaded files set differently, 36 projects, two runs; the range for the first difference is −2.2 to +2.5 points.) That fits our idea that files must have met once, and that their later place does not matter to this model, but it does not prove it. The small Qwen3-8B still loses with a new order, and we do not know why. Large projects are not tested with a new order yet. In the order of storing, stored files answered [as well as plain text up to 767,000 tokens](real-codebases.md#large-projects-and-large-files).

There is a limit that we have to state plainly. Suppose a file that stood in front is taken out later. Can the bricks behind it still quote wording that they shared with it? **Often not, if the files look alike.** Of 12 paragraphs from look-alike sheets, none came back word for word, and normal reading got all 14 of its own. Real library files did not suffer: 24 of 24. Real files that are nearly identical did: 23 of 32, against 29 of 32. **Since the afternoon of December 22, KVDeck Studio repairs this by itself:** when a file leaves, it compiles only those bricks again that shared wording with it. On the nearly identical files that brought copies from 19 of 32 to 28 of 32 through Studio. The same files as plain text got 29. All of these files were nearly identical ones that we had picked. In a later test on fresh files the loss did not show clearly: 129 of 144 copies right, 135 with plain text.

## 6. The helpful sheet that did not help

The repair had a leak. After a shuffle, the model still said "not loaded" about some files. The culprit was an index sheet that we put in front ourselves, with a list of all the files. With it, 200 of 243 answers were right. With a sheet that says nothing about files, all 243 were. (Qwen4-35B-A3B, thinking on, 81 questions asked three times, about files that had moved forward.)

We had been handing the model a table of contents, and it took some files for entries in the list.

→ [The second fault, in our own map](how-a-perfect-law-fell.md#the-second-fault-our-own-map)

## 7. What did not work

Quite a lot. One tiny made-up file in front of each brick. A mathematical correction of the stored values. A gate that points the model to the right file: perfect in the first tests with thinking off, but only 15 of 32 in each of two later tests with thinking on. One recipe made the model think for more than 200,000 tokens about a sheet of house rules.

The most promising idea compiles a brick behind made-up files and then takes them away. Facts come back nearly perfect. But the newest result says that the model then cannot *quote* wording that also stood in the files we took away. And with several alike files it stumbles over questions that go through all of them.

What replaced it is simpler. Show a new brick only the *title* of each earlier file, and the lines that look like its own. We call it the echo chain. In the first tests it does about as well as the full new rule, with much less text in front. On four ordinary projects all three ways were equal (439, 440 and 441 of 480). On three projects full of look-alikes it did better than the new rule: 565 of 600 answers, the new rule 541, normal reading 564. But on 24 sets of files that it had never seen, asked three times, it got 95.2% and normal reading 96.3%. The new rule with exact repairs got 96.1%. After edits it was no better than the simpler repair that KVDeck has now. **It is work in progress and not in KVDeck yet.**

→ [The echo chain](echo-chain.md)

On December 23 we gave whole projects bricks that stand only behind similar *lines* of other files. When look-alike files are swapped in and out, the answers were as right as with the new rule (325 against 327 of 348) and the first word came much sooner. But after edits they probably lose 2 to 3 answers in 100 (560 against 576 of 657). So KVDeck keeps the new rule.

→ [Lines instead of whole files](lines-instead-of-files.md)

→ [Our bricks and LMCache's CacheBlend](cacheblend.md)

→ [What did not work](what-did-not-work.md)

## 8. What it means

**We were not the first to see this.** Other groups described the mix-up of similar texts, and repairs close to ours, before we did. [Who did what](kv-cache-as-ram.md#earlier-work-by-others).

A KV cache can work a little like RAM: load a piece, move it, take it out. But loading is not enough. When programmers build a program from parts, a *linker* makes sure that every part knows where the others are. Bricks need one too. **We had built a loader and called it a linker.**

Today the repair costs us something. A brick belongs to its workspace, and you cannot simply carry it to another project. We wanted bricks that know nothing of each other. By now we think that they must know a little, and we are finding out how little.

→ [KV cache as RAM: what is open, and earlier work by others](kv-cache-as-ram.md)

The penguin has put the hat back on and gone back to the workbench.

---

**What you can check yourself.** The December results are in [`experiments/results/`](https://github.com/matlowai/KVDeck/tree/main/experiments/results). The raw answers behind the December 22 numbers are not in this repository yet, so for now you have our word and our counts. The state of each law is in [Engine laws: what still stands](../ENGINE_LAWS_STATUS.md).
