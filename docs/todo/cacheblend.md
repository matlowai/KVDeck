# Come back to CacheBlend

**A reminder for us. Look closer before writing anything to the LMCache project.** Background: [our comparison](../journey/cacheblend.md).

**What they have** (read December 24, 2026)
- The mask fault is still there: a token that is read again can also see text that comes after it. Reported in February 2025, July 2025 and October 2026 (`LMCache issue 5596`, open).
- Two users there agreed on an exact repair: treat each chosen token as its own sequence that ends at its own place. One has had a draft since November 11 and waits for a maintainer's word.
- The "sparse" option still has the line for the right mask commented out (`metadata.py`, line 61, in `LMCache_inprocess`).
- Their newer multi-process version: the server half is public. The half that runs inside vLLM and reads tokens again is not, so we cannot judge its mask. Its page says it reads again at the borders of the chunks.

**What we have**
- 560 questions, Qwen3-8B, one run: as documented 413 right, with our repair 508, our bricks 508, normal reading 529.
- Every file stored alone, with our repair: 263. So the fault explains the first gap, not this one.
- Our repair uses the exact place of every token. It exists only in our test setup.

**To do before we open anything there**
- [ ] Run again on a second model and a second seed
- [ ] Time our repair, and compare it with the exact repair proposed there
- [ ] Run it on their current code, not only on 0.3.10
- [ ] Check the block mask of the AMD path
- [ ] See whether the draft was sent or merged meanwhile
- [ ] Then decide: a comment with numbers, a patch, or nothing

[Back to the list](../TODO.md)
