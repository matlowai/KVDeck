# What a new file revision should preserve

December 12, 2026 · KVDeck research decisions · [lab journal](RELINKING_2026-12-12.md) · [new recall and interference probes](../../experiments/relink/RECALL.md) · [direct-edit plan](../../experiments/memory_research/direct_edits/PLAN.md)

**A useful writer can keep its actual history while a new reader starts from verified source.** The question is how much prior work survives a change of evidence, how to verify that work independently, and whether doing so costs less than reconstructing it. Direct transfer of generated KV is one candidate optimization. A separate canonical compiler could make a revision usable even if no generated KV transfers safely.

These are proposed comparisons based on local evidence and a focused reading of prior work. The cited studies tested different models and workloads. We have not replicated their reported effects or established priority for this design.

## Three histories to vary independently

| History | Matched test | Failure signal |
|---|---|---|
| Source revisions | Compare 4 → 9 and 6 → 9 with the same target and exact token positions. Add 8 → 9, where the correct quotient stays 3. | An obsolete answer or operand still predicts behavior. |
| Writer computation | Hold source constant. Change the preceding marker or prior conclusion, then force identical continuation IDs. Compare fresh replay and live retention. | The same current evidence supports different scores even with the same predicted draw. |
| Serving process | Hold the complete request fixed. Vary the preceding request sequence, process start, cache population and allocation order in balanced blocks. | An unchanged probe varies with its predecessors even when no edit occurred. |

[Request Order Matters](https://arxiv.org/abs/2610.05833) found 69.0% versus 26.1% answer variation in a rolling document workload at a 5% repair budget. Its [reset control and contiguity ablation](https://arxiv.org/pdf/2610.05833#page=6) motivate both warm sequences and fresh-process comparisons. This gives us a way to investigate the intermittent H9 null failure. It does not identify its cause.

**A discriminating control.** In two fresh workers, present the same target after opposite predecessor orders. Then swap the orders across workers. Include repeated identical predecessors and a different, unrelated predecessor with the same geometry. Record actual prefix hits, restored cursor, pending sample, slot generation, page mapping, sampler state and rank before scoring the answer. A reset between every row can erase the effect under test. Keep the reset arm as a separate reference.

## F2 · a clean compiler is also an isolation boundary

[KV-Repurpose, Appendix A.2](https://arxiv.org/pdf/2610.13060#page=9) tested names that appeared before a retained document segment. For 35 of 100 names at least one of three attempts recovered the name. The control compiled without that prefix had no observed disclosure. This motivates a specific isolation test in KVDeck. The study gives no leakage rate for KVDeck itself.

| State class | Construction and permitted use in the proposed protocol |
|---|---|
| Canonical | A declared, authorized source prefix, verified bytes, seams and complete computation identity. A fresh reader may open the matching revision after access and readiness checks. |
| Private | The writer's conversation, notes, proposals and generation history. Keep it within the authorized writer session. |
| Experimental | A transplant, approximate replay or learned candidate. Isolate it from shared roots. A correct first answer cannot promote it to canonical. |

Place a fresh synthetic canary in a private prefix and a different decoy in a control prefix. Keep the accepted source identical. Compare clean compilation, private state retained as a positive control and isolated transfer candidates. Check direct recall, forced-choice margins, unrelated readers, rollback and cold reopen. Predeclare probes and attempts, report both per-probe and per-canary outcomes and verify the positive control. Any disclosure blocks sharing. Zero observed disclosures on a finite test cannot certify privacy. Never use actual user secrets.

### Four references for one accepted span

| Prefix | Execution | What the comparison can isolate |
|---|---|---|
| Writer | Original decode | Actual proposal state after consuming the last accepted ID |
| Writer | Teacher-forced replay | Execution-path drift under the same chronology |
| Canonical | Sequential consumption | Effect of changing the prefix at a comparable step size |
| Canonical | Batched prefill | Practical reconstruction reference and batching drift |

Compare sequential writer and canonical paths only where positions, masks and framing are matched or explicitly varied. Record exact accepted IDs after tool decoding and both tokenization seams. An unconsumed final sample is outside the reusable span. Compare the same reference on both devices before splitting jobs between them, then exchange assignments. Otherwise model execution and card identity are confounded. The earlier two-GPU pilot ran sequentially with different draft settings.

[RelayCaching](https://proceedings.mlr.press/v306/geng26a.html) motivates selective recomputation for decode-to-prefill transfer across agents. It does not establish portability of arbitrary writer state. [HYPIC](https://arxiv.org/abs/2607.01299) and [LinearKV](https://arxiv.org/abs/2608.11231) motivate comparing a segment transition against a single cached recurrent initializer under fixed attention repair. Test attention and recurrent state separately where instrumentation permits. The [delta-rule revision study](https://arxiv.org/abs/2612.13272) motivates an undo stress test with an untouched dependent fact. Use A → B → A to test three distinct outcomes. The old writer must still conflict, a reauthorized reader may reuse compatible artifacts, and a surviving conclusion must still be independently correct.

## F3 · locate the first retained dependency

The H9 replacement supplied an entire prepared 256-token source block. The first token of the retained continuation is the earliest possible stale **retained token**. Also check the carried recurrent state at the boundary. Separately test a replacement containing a stale internal suffix before generalizing to byte-level repair.

[Contiguity, Not Importance](https://arxiv.org/pdf/2609.17983#page=7) motivates moving dependent evidence away from an edit. [Where Should a KV-Cache Repair Budget Go?](https://arxiv.org/abs/2611.06397) found seven settings where recomputing a target within the reused neighborhood outperformed transplanting clean target KV. [Budgeted KV-Cache Repair](https://arxiv.org/pdf/2610.17338#page=2) conditions selection on the next query. Credit a method with that information only when a reader has actually supplied the query.

Compare the first 32 retained tokens, a marker-centered window, the last 32 tokens, a dependent unit, random contiguous and scattered selections, plus full verified replay. Keep the same number of selected positions in one comparison and the same measured work in another. Include every recurrent step needed to reach a selected window. Report overlap between windows. The original marker sits at index 7, so a 32-token marker window can coincide with the boundary window. Move the marker into the interior before drawing location conclusions. Independently vary marker position, distance to the calculation and total tail length. Hold the exact edited root constant.

If the raw winner follows the history even with draws controlled, compare patched-root replay with fresh modular and contiguous reconstruction. If only an obsolete visible statement survives, revise the decision record. [Context or Knowledge](https://arxiv.org/abs/2610.32109) motivates using identical visible question and answer tokens when testing attribution. It does not explain the local marker effect. Before any learned repair, test wrong-document statistics, constant and unconditional adapters, equal-time replay and a verified handoff. [What Learned KV-Cache Compensation Actually Repairs](https://arxiv.org/abs/2612.11620) shows why the input-independent controls matter in a related compression setting.

## H10 · three graphs and a deliberately missing edge

| Graph | Example after a change from width 16 to 24 | Independent check |
|---|---|---|
| Source | Declaration, import, caller and serialized layout | Resolve the exact revision and exercise the affected consumer. |
| Computation | Ordered tokens, attention, recurrent state and compilation dependencies | Rebuild from a proven boundary and compare with a fresh reader. |
| Decision | Export order, signed-coordinate conclusions, tests and promises | Revalidate each claim against the evidence it actually requires. |

A stale derived coordinate can invalidate a persistence test while the export order remains valid. A correct action can also survive a large score change. Keep observed, inferred and unknown edges distinct. The proposed Orithra integration should nominate dependencies and verifiers. KVDeck can then compare the cost of repairing computation with the cost of reconstructing a small verified record.

[StateGraph](https://arxiv.org/abs/2611.02912) motivates testing whether a conclusion survives removal of a prerequisite. [PACMI](https://arxiv.org/abs/2610.05732) motivates retaining old evidence with explicit validity. [When Facts Change, Which Decisions Break?](https://arxiv.org/pdf/2611.19859#page=8) highlights omissions in extracted dependencies. Hide one genuine edge and add one false edge. Compare automatic propagation, targeted checks and a full review. Score the whole plan, unnecessary reconsideration, missed consequences and the original cost of extracting support. Require an independently verified decision learned from examples before removing them from the active view.

## F2s · schedule for expected demand

In two archived coding sessions, 347 successful explicit file writes or edits produced 216 next mutations, 106 explicit reads first, and 25 paths with no later observed event in their session. Five of the 216 next mutations came from recorded command effects. Restricting follow-up events to explicit file tools alone gives 211, 110 and 26. Of the 106 reads, 77 began in the same turn, a median 2.65 seconds after the preceding mutation ended. These are same-path event counts. A path may appear many times. A write need not change the bytes. Implicit model consumption, mounted reads and future demand after session end are unobserved.

[SHADOWPREFILL](https://arxiv.org/abs/2611.13176) uses spare serving capacity to prepare a possible model switch. Our proposed target is a new file revision. Compare lazy, blocking, intent-time prefix prefetch, unconditional chunked compilation and a demand-aware policy. Prefetch a verified stable prefix, coalesce superseded private candidates and finish only when a read is likely or requested. Use a later session for evaluation. An oracle with the next event already known is an upper bound. Never train or score a policy on future events available only in hindsight.

Measure time to the first verified downstream action, total work per durable two-edit success, compilation discarded on supersession, writer slowdown, other readers' tail latency and peak pages. Include zero readers. Check a real access manifest before interpreting the tool timing as available overlap.

## Longer horizon

[SMem](https://arxiv.org/abs/2609.32395) gives an architectural example of independent block encoding at fixed indices. [Cache Engineering for Agents](https://arxiv.org/abs/2610.28577) motivates controlling active cache separately from the chronological trajectory. A future RIM design could combine versioned source, a private ongoing writer and independently verified decisions. First compare a stable prefix plus a writable tail with fresh whole-file and contiguous controls. Observe cross-reader isolation, fragmented-block costs and useful work retained before pursuing a model redesign.
