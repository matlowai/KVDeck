# Our bricks and LMCache's CacheBlend

**On the same model and the same engine, bricks answered 508 of 560 questions. LMCache's public CacheBlend, set up as its documentation shows, answered 413. Normal reading answered 529. But with a repair of ours to its attention mask, CacheBlend answers 508 as well. So the gap comes from how the public code masks the text that it reads again. Others reported that problem before us. It says nothing against the idea of CacheBlend.**

| | |
|---|---|
| Date | December 22 and 23, 2026 |
| Model | Qwen3-8B, thinking off, always the most likely token |
| Engine | vLLM 0.11.0 with LMCache 0.3.10 for all rows, one RTX PRO 6000 Blackwell card |
| Files | 20 sets: 12 with 8 ordinary files each (10,560 to 16,640 tokens), 8 with 7 look-alike settings files (4,480 to 7,104 tokens) |
| Questions | 620 per row, 8 at a time: facts, which file, exact copies, how many files, the largest value. Asked in the stored order, in a new order, and with one file taken out |
| Runs | One |

[Back to the short story](README.md) · [The short version, beside a third way: Read Once, Ask Often](https://huggingface.co/datasets/MATLOWAI/read-once-ask-often)

## What was compared

[CacheBlend](https://arxiv.org/abs/2405.16444) stores what the model computed for each text, joins the pieces, and reads a small share of the tokens again for every question. LMCache is its public software. We used its example: all files stored in one read, 15% read again.

Our bricks were carried by the same software, with nothing read again. Both rows therefore use **the same stored files**. The only difference is the 15%.

## Right answers

We had decided before the test to count "which value is the largest" apart, because this model fails there with normal reading too.

| | Ordinary files, of 336 | Look-alikes, of 224 | All, of 560 | Longest answer, tokens |
|---|---|---|---|---|
| Normal reading | 319 | 210 | **529** | 409 |
| Our bricks | 307 | 201 | **508** | 4,288 |
| CacheBlend, as documented | 239 | 174 | **413** | 36,399 |
| CacheBlend, its "sparse" option as released | 238 | 174 | **412** | 35,631 |
| CacheBlend, sparse, *with our repair* | 307 | 201 | **508** | 409 |

"Largest", of 60: normal 35, bricks 31, CacheBlend 34, sparse 31, repaired 30.

Bricks against CacheBlend as documented: better on 102 questions, worse on 7, ahead in all 20 sets. Against the repaired version: better on 13, worse on 13.

## Files stored one by one

*Added on December 23. The rule for judging it was written down before the first answer.*

In the test above, all files were stored in one read. CacheBlend's paper is about a harder case: every file is stored alone, and the pieces meet only later. So we ran the same 560 questions that way, with our repaired mask.

| | Right, of 560 | Share, with the range over the 20 sets |
|---|---|---|
| Normal reading | 529 | 94.5% (92.0 to 96.8) |
| Our bricks, each stored behind the files before it | 508 | 90.7% (87.9 to 93.8) |
| Stored alone, 15% read again, *with our repair* | **263** | 47.0% (36.2 to 57.5) |
| Stored alone, nothing read again | **29** | 5.2% (3.2 to 7.1) |

**The idea of CacheBlend works:** reading 15% again was better in all 20 sets. **On these files it is not enough:** it stayed about 44 points behind bricks that had read their neighbours. On look-alike settings files it got 47 of 224, on ordinary files 216 of 336.

Storing files alone keeps one real advantage: each file is stored once, and it does not matter which others come with it. Our bricks are stored in an order, and need repairs when a file that they have read leaves or changes. A new order alone cost 12 points on this model ([below](#what-this-does-not-show)) and nothing on Qwen4-35B-A3B ([120 questions](README.md#5-not-only-one-model)). We tested only 15%, on one small model, with thinking off, in one run.

## What goes wrong, and who found it first

A token that is read again should see only the text before it. In LMCache 0.3.10 the tokens that are read again are lined up with the *end* of the text, so early ones can also see what comes after them.

**This was known, and we did not find it first.** We learned that only after our test:

- A user asked about this mask in the authors' research code in February 2025 ([CacheBlend #21](https://github.com/YaoJiayi/CacheBlend/issues/21)).
- In LMCache it came up in July 2025 ([#1152](https://github.com/LMCache/LMCache/issues/1152)). A reply there passes on what CacheBlend's first author had said: the simple mask costs some accuracy, acceptable with few pieces of text, and an exact one needs other attention code. In August 2026 a comment in the same thread measured the error.
- In October 2026 it was reported again, with measurements and a proposed repair ([#5596](https://github.com/LMCache/LMCache/issues/5596)). That report was open when we looked on December 23.

**What we can add** is what it costs on our questions, 95 of 560 answers, and one detail. LMCache has a "sparse" option that is meant to use a better mask. In `lmcache/v1/compute/attention/metadata.py` the line that would switch that mask on for NVIDIA cards is commented out (line 53), so it is planned and never used. We found no reason for it, and nobody who mentions it in the issues of both repositories (December 23). Switching the line on may not be enough: that mask works in blocks of 32 tokens. Our repair uses the exact place of every token.

A second fault in the same file changes the list of chosen tokens in place (line 74). That one was [repaired in November 2026](https://github.com/LMCache/LMCache_inprocess/pull/7), in the new home of this code. *Corrected on December 23: this page used to give May 2026, did not name the earlier reports, and for an hour took a reply in #1152 for the author's own.*

We checked our repair by reading *all* tokens again. That must give the same as normal reading. On one set of 20 questions the repaired version got 17, like normal reading. The released sparse option got 0 of 16, and the last four did not finish in time.

## What this does not show

- **It is no win for our way of storing.** With the mask repaired, both are equal when they use the same stored files. Reading 15% again then neither helped nor hurt. It is storing files behind each other that makes the difference, and [others did that before us](kv-cache-as-ram.md).
- **Both have the same weak spot.** With the files in a new order, bricks got 149 of 180, the repaired CacheBlend 148, normal reading 171. In the stored order and after a file was taken out, all three were level.
- One small model with thinking off, one run, one release of LMCache. The authors' own research code was not tested. From reading it, it uses the same simple mask.
- The separator from the documentation breaks on Qwen3's tokenizer, so we used another one.

## Time

Same engine, 4 sets of ordinary files, about 15,700 tokens, 40 questions per row, middle value. The files came in a new order each time, and vLLM's own prefix cache was off for all rows, as in LMCache's example. In the stored order an ordinary prefix cache would make normal reading fast too.

| | First word, one at a time | Answer done | First word, 8 at a time | Answer done |
|---|---|---|---|---|
| Normal reading | 1.33 s | 1.81 s | 5.4 s | 12.3 s |
| CacheBlend, as documented | 0.32 s | 0.79 s | 2.4 s | 3.9 s |
| Our bricks | 0.15 s | 0.59 s | 1.0 s | 2.1 s |

Storing a set once took 1.3 to 1.4 seconds for both. We have not timed the repaired version. It reads the same 15% again, so we do not expect it to be faster than the documented one.
