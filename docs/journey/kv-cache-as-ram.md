# KV cache as RAM: what it means and what is open

**A KV cache can be loaded, moved and emptied in pieces, a little like RAM. But pieces that were read alone do not know each other, so they need a linker and not only a loader.**

| | |
|---|---|
| Date | December 22, 2026 |
| Models | Mostly Qwen4-35B-A3B. Inkling 2 Mini and Muse Glimmer 1.5 30B in one test each |
| Engines | Flare, and PyTorch for the looks inside |
| Sizes | Up to 6,528 tokens per file for the new rule. Larger ones since: [December 24](real-codebases.md#large-projects-and-large-files) |
| Runs | See the page behind each link |

[Back to the short story](README.md)

## Loader and linker

A programmer compiles each source file once and then joins the parts. Two different tools do that work:

- A **loader** puts a part in memory at the right address.
- A **linker** goes through the parts and connects the names in one part with the things in another.

We had the first. We could put a brick anywhere in a few thousandths of a second, and shift its positions exactly. What we did not have was the second. The lines in a brick point to "this file", and in a brick that was read alone, "this file" means nothing in particular. [Inside a brick](inside-a-brick.md) shows how that looks.

Compiling each file behind other files of the project, the loaded ones above all, is a simple form of linking. It happens early, while the brick is made. That is why it works, and why the brick then belongs to its workspace.

## What we can say today

- **On four whole projects, with files swapped in from ordinary RAM, edited and removed, bricks answered 439 of 480 questions and normal reading 441.** Questions that compare several files, like "which of these four has the most functions?", are among them. One run per project, thinking on. [The scores](real-codebases.md)
- The conditions: each file is compiled behind the ones before it (since December 26 [some that have left](how-a-perfect-law-fell.md#one-new-file-and-everything-was-read-again) may be among them), and the first page [says nothing misleading about the files](how-a-perfect-law-fell.md#the-second-fault-our-own-map).
- After an edit, the changed file is compiled at once. Since December 26 those behind it [go along as text or wait](how-a-perfect-law-fell.md#right-after-a-commit).
- Law 10, "the same text in front of every brick", is wrong on [all five models](other-models.md) that we asked hard questions.

## What we cannot say

| Question | State |
|---|---|
| Can a brick be compiled alone and used with any neighbours? | **Probably not fully.** Our best try gets facts nearly perfect, but [fails at quoting](what-did-not-work.md#still-running-made-up-files-that-are-taken-away) and at questions through all files. A little knowledge of the neighbours [may be enough](echo-chain.md). The danger is a name that another loaded file sets too: there, files stored alone lost 34 points, with names of their own 1 (81 questions each, December 25). A [trained add-on](what-did-not-work.md#a-trained-add-on-good-in-small-sets-not-yet-in-large-ones) closes the gap in small sets, not yet in large ones |
| Does a workspace larger than what is loaded work, with bricks swapped in from ordinary RAM? | **Yes, in a first test.** 171 of 173 answers were right when a needed file had been swapped out and came back, the same as normal reading. [Details](real-codebases.md). Through KVDeck itself, on December 23: 58 of 60 right with room for about ten of 16 files, 59 when nothing had to move. Every question named another file, so files moved all the time, and a question took 15.9 seconds in the middle instead of 4.7 |
| What happens with larger files? | **As good as normal reading,** since December 24: 404 against 402 of 421 with files of 24,000 to 141,000 tokens, each stored whole. [Details](real-codebases.md#large-projects-and-large-files) |
| What happens when the *first* file of a workspace is removed? | **A fault that Studio now repairs.** Values were right after removals. But where files look alike, a brick often could not quote wording that it shared with the removed file. Studio now compiles such bricks again, or sends them as text while it does. [Before and after](how-a-perfect-law-fell.md#when-a-file-leaves) |
| How good are bricks on ordinary codebases, taken as they are? | **As good as normal reading in a first test** of [four projects](real-codebases.md), one run each |
| And without thinking? | **Weaker.** "Which file has the largest value?", after the largest was taken out: 35 of 83, normal reading 49 of 83 |
| Other models? | **The same fault in all five that got hard questions, Qwen4 among them,** also in Qwen3-8B, which has attention only. [The numbers](other-models.md). **Open** for Gemma 4, Qwen2.5 and Llama 3. Muse still mixes up file order |
| The other nine laws? | **Open.** [None has been tested again](../ENGINE_LAWS_STATUS.md) with look-alike files |

## How fast it is, and what the answers are worth

*Added December 27, 2026. Qwen4-35B-A3B on our Flare, one RTX PRO 6000 (PCIe 5.0 x16). The speeds are from real files of our own project, the answers from real files of a public Python project, with a setting written into each to ask for.*

A stored file is only worth something if the answer is still right. So both stand here side by side.

**The seconds.** 40 files, 172,000 tokens, 4.8 GB with their states; middle of five rounds unless it says otherwise.

| What happens | Before | Since December 27 |
|---|---|---|
| Read as plain text | about 6.5 s, at 26,500 tokens a second (measured with ten files) | the same |
| Join files that lie on the card | 0.007 s | the same |
| Bring them back from ordinary RAM | 3.26 s | **0.39 s**, 440,000 tokens a second |
| Exchange 8 of 30 files with files from RAM | 0.67 s | 0.08 s |
| Bring ten back from the SSD (three rounds) | 1.87 s | 0.87 s |
| Put them away into RAM (ten rounds, since December 28) | 3.28 s | **0.44 s** |
| An answer that runs meanwhile stands still for, while they come back | 3.3 s (one try) | 0.4 s (three tries) |
| The same, while they are put away (three tries each) | 3.27 s | 0.47 s |

On the way back the gain came from one thing: the server copied each file once more in memory before it went to the card. Now it lends the file. Nothing in the bytes changed.

On the way out the server wrote each file in small pieces into fresh memory, which the system first has to clear page by page. Now the card writes into one fixed piece of 32 MB, and several threads carry it on from there. We read the card again after 520 moves out and 520 back: every byte was the same. One thing became a little slower: files that come back right after they left take 0.41 s instead of 0.38 s. We do not know why.

**The answers.**

| Question | Stored files | Compared with |
|---|---|---|
| 40 files brought back from the SSD in a new order, "quote the line in file X that defines F" | 48 of 48 right | |
| 30 files with the same setting and different values, loaded in rounds, mixed, some exchanged | 984 of 984 right | 968 of 984 without the text of the asked file |
| 15 such files: how many, which ones, compare two, ask on | 384 of 384 right | 372 of 384 without it |
| The question names one file, the answer lies one or two files further on | 224 of 264 right | 210 of 264 without it. The range of the difference goes from -0.4 to +11.4 points, so it does no harm, and a gain is not shown |
| Ten questions about ten files behind 160,000 characters of notes | 30 of 30 right, first word after 0.3 to 0.7 s | 29 of 30 without it, 0.3 to 0.6 s |

The last four are with something new. **If your question names a loaded file, KVDeck sends the text of that one file along, right beside the question.** The stored files stay where they are. Files that were loaded at different times and never stood behind each other can be mixed up, and this ends it for the file you ask about.

We also tried to repair it with the order in which the files are joined. After 7 tries the order looked like the cause. After 31 it did not, and joining in the "right" order changed nothing: 970 of 984 against 968.

**What this does not show.** One model and one computer. Questions that name no file get no help from the new part. In the SSD test 24 questions were asked twice, in two ways of storing the state, so it would show a gross fault and not a small loss. Right after a start of the server, with its lookup table on the SSD and not in RAM, the first 40 files took 94 s to store; with the table in RAM 30 files took 6 s.

## Earlier work by others

**Others described the main fault, and most parts of our repair, before we wrote this page.** We searched on December 22, 2026, and read the closest papers. We may have missed some, and we do not claim to be first with anything here.

**We also overlooked it ourselves.** Our first README, from December 5, already showed it. With eight overlapping Python files, joined files gave 22 of 24 values right, but named the right file only 16 of 24 times. We advised a different mode for such code, and then lost sight of it.

*The fault.* Peng and colleagues joined passages that were stored separately. The model often answered from a similar passage instead. ATTUNER found that one stored document usually stays readable, and that trouble grows with several.

*The repair.* Cache-Craft stored pieces behind their real neighbours in 2025. Kamera and AKV keep such pieces after earlier ones are removed, and only shift their positions.

*Company that is thrown away.* EPIC used four dummy tokens, FusionRAG similar passages, and SurroKV one fixed text. SurroKV reached arXiv on December 19, but Peng's paper of November 4 already cites it as a conference submission. So it was very probably readable before our repository opened on December 5.

*What a piece remembers.* In June, "Models Take Notes at Prefill" showed that a stored text keeps conclusions from its old surroundings. On December 2, "Fast but Forgetful" showed that reused caches can make a code check call a real problem "not applicable".

*Two warnings for us.* In the Boxoffice test, a stored piece can remember that it was "the largest so far", even when that is no longer true. One method fell from 0.98 to 0.00. Another study found that joined pieces can start faster but finish later, because the model thinks longer. Our speed numbers are mostly about the first word.

*Our own first look at "the largest".* On real, very similar settings files, with the file holding the largest value taken out, the new rule got 55 of 55 with thinking on. With thinking off it got 20 of 48, and normal reading 35 of 55. We did not yet turn the roles around on purpose, as Boxoffice does.

*What our CacheBlend comparison does not show.* In early December we [compared KVDeck with CacheBlend and EPIC](../STAGE35A_PRIOR_ART_AND_SCALING.md). We used our own rebuilds, not the released code, and questions about unique names, without look-alike files. That is no proof that KVDeck is better. On December 22 we [ran the released code](cacheblend.md).

| What we saw | Described before? | First public | Ours |
|---|---|---|---|
| Look-alike files get mixed up | Yes: [Peng et al.](https://arxiv.org/abs/2611.06397), [ATTUNER](https://arxiv.org/abs/2609.36722) | Sep 2026 | Dec 5 |
| Compile behind neighbours, then move or remove | Yes, in parts: [Cache-Craft](https://arxiv.org/abs/2502.15734), [Kamera](https://arxiv.org/abs/2606.23581), [AKV](https://arxiv.org/abs/2610.28577) | Feb 2025 | Dec 22 |
| Company in front, then dropped | Yes: [EPIC](https://arxiv.org/abs/2410.15332), [FusionRAG](https://arxiv.org/abs/2601.12904), [SurroKV](https://arxiv.org/abs/2612.32638) | May 2025 | Dec 5 (neutral text), Dec 22 (similar files) |
| Compile and link as a picture | Yes: [EPIC](https://arxiv.org/abs/2410.15332) | Oct 2024 | Dec 5 |
| Easy tests hide the fault | Yes: [Boxoffice](https://arxiv.org/abs/2609.31415), [Fast to Start, Slow to Finish](https://arxiv.org/abs/2611.41720) | Sep 2026 | Dec 22 |
| A stored piece remembers its old surroundings | Yes: [Models Take Notes](https://arxiv.org/abs/2606.17107), [Boxoffice](https://arxiv.org/abs/2609.31415) | Jun 2026 | Dec 22 |
| Something loaded is treated as absent | In a related form: [Fast but Forgetful](https://arxiv.org/abs/2612.03697) | Dec 2026 | Dec 22 |
| An edit leaves what was stored behind it stale | Yes: [Contiguity, Not Importance](https://arxiv.org/abs/2609.17983), [PatchKV](https://arxiv.org/abs/2609.26219), [Leyline](https://arxiv.org/abs/2606.01065) | Jun 2026 | Dec 22 (on Dec 5 we still wrote that only the edited file has to be read again) |
| An *unchanged* file is answered with the new wording of an edited one | We did not find it | | Dec 22 |
| Look-alikes loaded at different times get mixed up, unless one has read the other | Only near: [Cache-Craft](https://arxiv.org/abs/2502.15734) joins such pieces, [Boxoffice](https://arxiv.org/abs/2609.31415) measures it | | Dec 22 |
| "Only one file is loaded" | We did not find it | | Dec 22 |
| Facts return, exact quoting is lost | We did not find it | | Dec 22 |
| A file list makes a loaded file look absent | We did not find it | | Dec 22 |

Two rows are weaker than they were. *An unchanged file with new wording:* 7 of 58 answers on files that we had picked, later none of 104 on real commits and 3 of 58 on edits made by a script. It can happen, above all [right after a commit](how-a-perfect-law-fell.md#right-after-a-commit). *Exact quoting is lost:* it shows on nearly identical files that we had picked. On fresh files we could not show it clearly.

"Ours" is the day it first stood in our public repository in 2026. "We did not find it" does not mean that nobody did it. If you know a paper that belongs here, please [open an issue](https://github.com/matlowai/KVDeck/issues).
