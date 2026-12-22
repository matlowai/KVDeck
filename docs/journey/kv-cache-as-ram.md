# KV cache as RAM: what it means and what is open

**A KV cache can be loaded, moved and emptied in pieces, a little like RAM. But pieces that were read alone do not know each other, so they need a linker and not only a loader.**

| | |
|---|---|
| Date | December 22, 2026 |
| Models | Mostly Qwen4-35B-A3B. Inkling 2 Mini and Muse Glimmer 1.5 30B in one test each |
| Engines | Flare, and PyTorch for the looks inside |
| Sizes | Up to 6,528 tokens per file for the new rule |
| Runs | See the page behind each link |

[Back to the short story](README.md)

## Loader and linker

A programmer compiles each source file once and then joins the parts. Two different tools do that work:

- A **loader** puts a part in memory at the right address.
- A **linker** goes through the parts and connects the names in one part with the things in another.

We had the first. We could put a brick anywhere in a few thousandths of a second, and shift its positions exactly. What we did not have was the second. The lines in a brick point to "this file", and in a brick that was read alone, "this file" means nothing in particular. [Inside a brick](inside-a-brick.md) shows how that looks.

Compiling each file behind the files already loaded is a simple form of linking. It happens early, while the brick is made. That is why it works, and why the brick then belongs to its workspace.

## What we can say today

- Joining stored files can answer as well as normal reading in our tests, if each file was compiled behind the ones before it and the first page [says nothing misleading about the files](how-a-perfect-law-fell.md#the-second-fault-our-own-map).
- After an edit, only the changed file is compiled.
- Law 10, "the same text in front of every brick", is wrong on three models.

## What we cannot say

| Question | State |
|---|---|
| Can a brick be compiled alone and used with any neighbours? | **Open.** Our best try gets facts nearly perfect and [fails at quoting](what-did-not-work.md#still-running-made-up-files-that-are-taken-away) |
| Does a workspace larger than the card work, with bricks swapped in from ordinary RAM, and are the answers still right? | **Open.** The test is planned and not run |
| What happens with larger files? | **Open.** The new rule was tried up to 6,528 tokens per file, most other tests used 1,024 or fewer |
| What happens when the *first* file of a workspace is removed? | **A known fault.** Values were right after removals. But a brick cannot quote wording that it shared with the removed file: 0 of 12 paragraphs on look-alike sheets of 256 tokens, 24 of 24 passages on real library files of 1,024 tokens (Qwen4, thinking on). A repair is in work |
| How good are bricks on ordinary codebases, taken as they are? | **Open.** Most tests so far used made-up or [targeted files](how-to-test-memory-bricks.md#how-often-does-this-happen-in-real-projects) |
| Other models? | **Open** for Gemma 4, Qwen2.5 and Llama 3. [Muse still mixes up file order](other-models.md) |
| The other nine laws? | **Open.** [None has been tested again](../ENGINE_LAWS_STATUS.md) with look-alike files |

## Earlier work by others

> **To do: this section is not finished.** We have not yet checked whether other people have already described this fault or this repair. We do not claim to be first with either.

Joining stored pieces of a KV cache is not our idea alone. These papers were already known to us, and we name them elsewhere in this repository:

- Yang et al., *KVLink: Accelerating Large Language Models via Efficient KV Cache Reuse*, [arXiv:2502.16002](https://arxiv.org/abs/2502.16002). They train the model for it. We [compared with it](../SCOREBOARD.md) in December.
- EPIC, [arXiv:2410.15332](https://arxiv.org/abs/2410.15332), and CacheBlend (EuroSys '25). Both read part of the text again when they join pieces. [Our comparison](../STAGE35A_PRIOR_ART_AND_SCALING.md) used our own versions of them, and their authors have not checked those.

Still to be read with this question in mind: do they describe pieces that lose track of their document? Do they compile a piece behind its neighbours? If you know a paper that belongs here, please [open an issue](https://github.com/matlowai/KVDeck/issues).
