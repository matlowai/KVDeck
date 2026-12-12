# Can a running coding agent keep its work when an earlier file changes?

December 12, 2026 · KVDeck lab notes · experimental development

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

Next, measure ordinary restart variation and a wider set of dependencies before attributing residual differences to old knowledge. Require uninterrupted controls with identical token counts, keep an unrelated decision that must survive and check a second edit through a fresh reader. Investigate a learned repair only after comparing simpler replay policies.
