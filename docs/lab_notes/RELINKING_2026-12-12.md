# Can a running coding agent keep its work when an earlier file changes?

December 12, 2026 · KVDeck lab notes · experimental development

**Latest entry.** [Recall and marker reversal measurements](../../experiments/relink/RECALL.md) · [literature and design decisions](REVISION_RESEARCH_2026-12-12.md)

**Earlier synthesis.** [Matched sampling, revision recovery and design decisions](#what-can-survive-an-edit) · [H9 results and limits](../../experiments/relink/CONTINUITY.md)

**Transfer check.** The single corrected example passed all 23 positions. Across three additional signed calculations, only 33 of 72 requests returned both the right answer and the earlier label. A follow-up with letters scored 57 of 72. Late unchanged controls still failed. [Read the full breakdown and limitations](../../experiments/relink/TRANSFER.md).

## What inspired the question

Dylan connected three observations from building and using Studio.

1. Linking prepared blocks can take milliseconds while the whole coding task takes longer. In [50 repairs](../../experiments/memory_research/release/FIFTY.md), ordinary pi already had a warm prefix cache. Selected evidence often reduced file reads but changed the amount of generation. The first output and a verified repair measure different things.
2. A coding agent often needs only one declaration. In the frozen-prefix coding runner, a narrow read can still make a whole file a candidate for publication at a [checkpoint](../STUDIO_CACHE_CHECKPOINTS.md). A later edit can put a plausible but unrelated function at the same line numbers.
3. A model that writes an edit has already processed much of the replacement during generation. Why pay to process it again? The generated tokens have a known origin, but their computed state also depends on the surrounding conversation. The last sampled token may still be pending.

This led to a specific question. Can one accepted edit change the source on disk, update the corresponding logical slot in memory and preserve the useful work generated after the original link?

## What the early evidence supports

[Qwen swap receipts](../../experiments/results/exp_helios_live_hotswap_qwen4_v6_clean_receipt.json) report a 41,472-token view, 3.46 ms first composition, 1.39 ms repeat composition, and 236.72 ms to extract a replacement. Two silent live swaps each took about 20 ms. One result executed correctly but missed a citation requirement. Neither passed the strict grader. Rewind plus a notice passed both. Silent MeanGen 36,092, MaxGen 65,536, Cutoffs 1. Rewind MeanGen 2,390, MaxGen 2,476, Cutoffs 0.

The [Inkling run](../../experiments/results/exp_helios_live_hotswap_inkling2_v3_clean_receipt.json) scored two of two on silent replacement as well as rewind. Those small samples changed the model, page geometry, notice and continuation point. They cannot explain the effect of retaining a tail. The [synthetic recurrent-state experiment](../../experiments/results/exp2_deltanet_results.json) also found residual errors in deeper layers after restoring its first layer. Both observations motivate measuring how far an edit propagates.

## Three questions to keep separate

- **Can we update source reliably?** Validate the authorized parent and the exact span, stage new bytes, publish a new revision, and either supply a matching cache or record a miss. Keep the old root pinned for readers using that revision. A disk commit and GPU publication have distinct failure modes.
- **Can we reuse a computation?** Compare the same token tape on a fresh contiguous reconstruction, fresh modular link, patched root with replay and patched live state. Compare physical page identities and logical positions, recurrent and partial-page state, and next-token distributions. A successful swap acknowledgement is only an intermediate event.
- **Can we retain useful work?** A chronological writer can remember seeing v1 and writing v2. A new reader should see v2 without inheriting the writer's conversation. Compare that baseline with migration. Require both the new behavior and a previously settled independent requirement to survive.

## First discriminating example

Use an old width of 16 in one history and 32 in another. Both finish at 24. At x = −49 the old section and local offset are (−4, 15) and (−2, 15). The new result is (−3, 23). Freeze a second, unrelated export-order decision. A stale solution will follow the old width. Starting over without the earlier decision can get the arithmetic right and the exported order wrong.

First confirm that a no-op returns through the next token before comparing real edits. Then force identical intervening tokens across histories and independently vary their distance and dependence on the edited fact. Include a separate obsolete sentence in a second condition. Perfectly replaying an obsolete sentence can still produce a bad decision.

## First implementation

The offline [source view](../../kvlink/studio/source_views.py) re-resolves qualified Python declarations against the current full source digest. It includes exact byte and line bounds and rechecks access at lookup. The [tests](../../tests/test_selective_context.py) exercise shifted lines, stale parents, duplicate declarations, changed permissions, different line endings and converging file revisions.

In the Helios fork a CPU worker fixture reproduced an acknowledgement followed by failure when a partial live checkpoint was treated as a block-aligned manifest root. An experimental change retains the exact consumed cursor and uses direct checkpoint restore at unaligned endpoints. CPU tests use simulated frame completions. No claim about GPU state or improved task quality follows from them.

## Decision rule

Test an append-only revision receipt, compact verified handoff and bounded replay before training a correction model. Charge initial preparation, every repair, generated tokens, verification and the next reader. A learned intervention needs held-out benefit over simple controls, including unchanged and shuffled inputs. Never publish a speculative approximation as canonical source state.

## First live GPU result · December 12, 2026

[Check the measurements or rerun the synthetic probes](../../experiments/relink/README.md). The two builds are pinned to the [cursor correction](https://github.com/matlowai/hyperflare-inference/commit/7fe96c633b67901f09d700e29ce56ea2f6002a33) and [in-flight sample correction](https://github.com/matlowai/hyperflare-inference/commit/c9843dc131679617e68a05d2d409a68b56631190).

The first CPU control found that the synthetic history lookup requires a 64-token boundary. A live snapshot can stop partway through a block. The experimental fork restores such a checkpoint at the exact consumed position without attempting a block-aligned prefix lookup.

A second defect only became apparent during live generation. Forcing the same characters did not guarantee the same token IDs. We therefore fixed the 188 intervening token IDs and let the model choose one decimal digit in a signed coordinate calculation. Both pasts changed to width 24. At x = −49 the magnitude of the new floor quotient is 3. A late no-op also produced the wrong answer. Even with an identical visible tape, the swapped requests counted 191 generated tokens versus 190 without a swap.

A CPU regression scheduled the command between dispatch and frame completion. The scheduler retained a sampled token while the worker skipped its publication. The expected sequence [2, 3, 4, 5] arrived as [2, 4, 5]. The preserving-swap path now drains that event through the grammar and output exactly once. After this correction the same client, inputs and observed swap cursors produced the following on a separate Blackwell GPU running WARMIND Qwen4 35B A3B DUO, adapter scale 0.35, MTP disabled.

| Test | Cursor fix alone | With in-flight token fix |
|---|---:|---:|
| Fresh references | 5/5 | 5/5 |
| Early changes, 33 generated tokens | 4/4 | 4/4 |
| Early unchanged controls | 4/4 | 4/4 |
| Late changes, 185 generated tokens | 0/4 | 4/4 |
| Late unchanged controls, including both old widths | 0/6 | 6/6 |
| MeanGen / MaxGen / Cutoffs | 190.78 / 191 / 0 | 190 / 190 / 0 |

All eight real changes silently replaced a four-page, 256-token synthetic source with an already resident version. The server reported 1.13–4.44 ms per change, median 3.41 ms. Extracting the target cost another 48.53 ms once. These timings exclude file editing and do not establish a speedup.

On the second build the reported probability of digit 3 was 99.53% for a fresh width-24 reference, 99.38% after a late no-op, 98.29% after a late change from 16, and 98.72% from 32. The choice agreed while scores differed. No update text was injected. These are repetitions of one short constrained problem. They cannot establish equivalence of the state, reliable unconstrained reasoning or automatic source-to-KV synchronization. The file-write fixture and GPU intervention are separate.

The next question after the pilot was how to measure ordinary restart variation and a wider set of dependencies before attributing residual differences to old knowledge. Require uninterrupted controls with identical token counts, keep an unrelated decision that must survive and check a second edit through a fresh reader. Investigate a learned repair only after comparing simpler replay policies.

## What can survive an edit?

We now have two experimental results that belong together. [The sampling study](../../experiments/relink/CONTINUITY.md) separated a change in how an answer was drawn from a change in how the model scored it. The filesystem prototype below tested whether a different reader could trust the committed bytes. The two paths have yet to be joined.

### A choice can change even when its scores stay fixed

At one forced decision the ordinary pause and a pause with a matched predicted random draw had identical scores in all twelve new groups. Four emitted digits differed. Matching the draw brought agreement with uninterrupted generation from eight to eleven groups. Arithmetic accuracy stayed at eight. The observed improvement was in repeatability.

Another comparison held the predicted draw fixed and changed only the prior source. Two histories that both ended at divisor 9 produced different winners for `abs(-30) // 9`. Starting from 4 yielded the correct 3. Starting from 6 yielded the old 5. The result repeated across server starts. The raw scores already favored different answers. An explanation based entirely on sampling cannot account for that pair.

On the follow-up, only 12 of 24 changes passed the reference and unchanged controls. Of those, five passed both calculation and recall, five passed only the calculation and two passed only recall. One earlier identical-page control failed and its cause remains open. See [the full breakdown](../../experiments/relink/CONTINUITY.md) for the separate runs, output counts and control failures. Test recall after forcing the same preceding answer before attributing any difference to forgetting.

### A source revision can be recovered without a warm cache

A local single-file prototype used a typed write with workspace identity, revision, whole-file and span digests, byte interval, operation ID and accepted UTF-8 bytes. Cooperating writers shared a lock. The writer staged privately, recorded intent, rechecked authority and the parent, atomically replaced the file, synced the directories and published a new manifest. An authorized reader could continue on pinned old bytes.

Two runs passed 12 test groups each. Each run included two 11-step edit histories, competing writers, permission revocation and five forced process exits. After an exit before replacement, a fresh process saw the old bytes and matching index. After replacement it saw the new bytes and an explicit index miss. A committed request could be retried without repeating the write. Returning to identical bytes by undo did not revive an old revision's write authority.

The derived item was a line-index digest. No model cache was published. The test covers cooperating processes on one local file. Power failure, malicious or uncoordinated writers during the last check and multi-file transactions remain open. The [earlier source fixture](../../experiments/relink/paired_sources.py) in this repository is a simpler single-writer control.

Two steps in each history, including a byte-identical replacement, produced different IDs if the prefix, replacement and suffix were tokenized separately. Preserve a verified no-op. After an actual change, compare the joined tokenization against a canonical reconstruction before reusing a boundary.

## Research synthesis · two readers of one revision

**Keep the writer's real history. Give the next reader a clean view of accepted source.** This is the working design for file-backed inference memory within Recomposable Inference Memory (RIM). KVDeck is the implementation under study and KVBricks are reusable computed units. A new subsystem name can wait.

Suppose a writer has established that a format exports the local coordinate first. The section width changes from 16 to 24. The export order is still supported by the interface. At coordinate −49, the section and local offset change from (−4, 15) to (−3, 23). Record which facts rely on the width and rerun their checks. Preserve the valid interface decision and the original event history. Even a perfect replay of an obsolete sentence can preserve the wrong conclusion.

| Proposed design choice | Test that could rule it out |
|---|---|
| Keep stable definitions before a small writable unit at the end of its own compilation context. | Compare a freshly assembled view with whole-file and contiguous controls. Check imports, shadowed names, displaced callers, packing cost and over-fragmentation. |
| Use a second lane to compile accepted source under its canonical prefix while the writer continues. | Compare first-read compilation, blocking rebuild, prefix prefetch and chunked overlap. Count abandoned edits, extra work, contention and time until a second reader verifies the change. |
| Retain a pair of states for the same accepted tokens, one from generation and one from canonical compilation. | Start with an identical-prefix append and verified final-token consumption. Then vary writer history. Test the next reader, a second edit, undo, cold recovery and isolation from synthetic private canaries. |
| Preserve conclusions with revision-bound evidence and a cheap independent check. | Compare a compact verified handoff and replay against retained state. Require correct adoption and an independently earned decision whose original examples are no longer visible. |

One way to make the comparison fair is to track **two costs**. Measure time to the next verified action and total device work per successful sequence. A second pass can finish before a reader asks for it and still consume resources. Include revisions with zero readers. Delay background work when it would be thrown away.

A usable file view only needs committed bytes, a trustworthy revision and a way to rebuild missing state. Direct reuse of generated KV is a separate optimization. Test it against canonical reconstruction and deterministic replay. Investigate learned correction only if a repeatable residual remains on unseen problems and the data is authorized. Shared roots with private reader histories still require isolation and accounting for actual unique pages and recurrent copies.

## Independent recall draws and reversed marker roles

The reanalysis found that all 14 recall errors in the earlier full H9 task panel advanced one symbol. We set up a new test on the gap calculation. After a forced calculation, changing only the predicted recall draw within a comparison produced 1, 2 and 15 misses out of 48 at low, middle and high draws respectively. The ten raw recall scores were identical across all three draws in each of 48 triples. One label 4 yielded 3, 4 and 5. This explains why a high draw can simulate a forward error. The adjacent alternatives' scores and the occasional wrong raw winner still need investigation.

The magnitude reversal produced a small advantage for marking the old answer over the old parameter. The neutral digit matched or exceeded both. That neutral condition also shifted substantially from the preceding experiment. Vary prior request order independently of source and transcript history. [Both runs, controls and denominators](../../experiments/relink/RECALL.md) include the first late cursor and separate repeat. MeanGen 154, MaxGen 154 and Cutoffs 0 for each process.

The [next research decisions](REVISION_RESEARCH_2026-12-12.md) treat canonical compilation as an independent reference and a candidate privacy boundary. Compare writer decode, writer replay, clean sequential consumption and clean batched prefill before moving any state between contexts. Keep verified claims and their evidence independent of the writer's opaque computation.
