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

- Joining stored files answered as well as normal reading in most of our tests of facts (comparison questions such as "which file has the largest value?" are not tested yet), if each file was compiled behind the ones before it and the first page [says nothing misleading about the files](how-a-perfect-law-fell.md#the-second-fault-our-own-map).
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

**Others described the main fault, and the main idea of our repair, before we wrote this page.** We searched on December 22, 2026 and read the papers below. We may have missed some, and we do not claim to be first with anything here.

*The fault.* Peng and colleagues joined passages that were stored separately. The model often gave an answer from a similar passage, and usually lost more when the other passages were of the same kind. ATTUNER found that one stored document stays readable, and that trouble starts when the model must work with several.

*The repair.* Storing a piece with its neighbours in front is known as "warm" reuse. Cache-Craft did it in 2025. Kamera and AKV also keep such pieces after earlier ones are removed, and only shift their positions.

*Company that is thrown away.* EPIC used four dummy tokens, FusionRAG similar passages, and SurroKV one fixed text. Peng and colleagues also tried text of the same kind. It helped, sometimes only a little, and mostly fell well short of normal reading.

*A warning for us.* In the Boxoffice test, a stored piece can remember that it was "the largest so far". With other neighbours that is wrong, and one method fell from 0.98 to 0.00. These pages report no test of such comparison questions.

| What we saw | Described before? |
|---|---|
| Look-alike files get mixed up | Yes: [Peng et al.](https://arxiv.org/abs/2611.06397), [ATTUNER](https://arxiv.org/abs/2609.36722) |
| "Only one file is loaded" | We did not find it |
| Compile behind neighbours, then move or remove | Yes, in parts: [Cache-Craft](https://arxiv.org/abs/2502.15734), [Kamera](https://arxiv.org/abs/2606.23581), [AKV](https://arxiv.org/abs/2610.28577) |
| Company in front, then dropped | Yes: [EPIC](https://arxiv.org/abs/2410.15332), [FusionRAG](https://arxiv.org/abs/2601.12904), [SurroKV](https://arxiv.org/abs/2612.32638) |
| Facts return, exact quoting is lost | We did not find it |
| A file list makes a loaded file look absent | We did not find it |
| Easy tests hide the fault | Yes, in related forms: [Boxoffice](https://arxiv.org/abs/2609.31415), [Kamera](https://arxiv.org/abs/2606.23581) |

"We did not find it" does not mean that nobody did it. The picture of compiling and linking is not ours either: EPIC uses it too. If you know a paper that belongs here, please [open an issue](https://github.com/matlowai/KVDeck/issues).
