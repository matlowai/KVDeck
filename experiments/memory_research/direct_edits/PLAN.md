# Direct file edits with synchronized KV state

**December 12 progress.** The local F1 prototype passed two runs of 12 test groups for a single guarded file. [Journal and limits](../../../docs/lab_notes/RELINKING_2026-12-12.md) · [H9 first-choice comparison](../../relink/CONTINUITY.md). The following end-to-end protocol remains a proposal.

**Research question.** Can a model prepare a workspace once, write subsequent changes directly into each file's revisioned KV state, and keep editing without reading the whole file back? The target is a correct sequence of edits at lower total cost. Training is a separate hypothesis. Neither capability is required for the current release.

## Why this is worth testing

The existing [Resident Patch design](../../../docs/ARCHITECTURE.md) restores a checkpoint and recomputes the edited file. Studio also has a working-memory update path. Neither observation establishes that KV produced while generating a patch can serve as the canonical state of a changed file. The [repair pilot](../repairs/PILOT.md) gives a second motivation. Serialized search blocks can fail before an edit is even applied. Changing the edit protocol and changing cache execution need independent controls.

## The proposed write protocol

1. Compile once. Bind each file to its exact bytes, revision digest, tokenizer and model fingerprints, template, position mapping, dependency versions and predecessor state. Record the immutable root for each reader.
2. Address an edit by file identity, expected revision, byte interval, expected old span digest and replacement bytes. Use a typed action channel so source values no longer depend on a model repeating an exact SEARCH string. Reject ambiguity, cross-owner access, stale parents and invalid byte boundaries. Give the model a small conflict result and the current revision.
3. Stage replacement bytes and candidate KV pages privately. Test direct decoding into the file's own prefix state separately from reusing the agent's ordinary generation cache. The latter may include instructions, other files or reasoning that must never enter the file view. For a learned variant, test a predicted state delta against the same reference.
4. Retokenize across the edit boundary. Detect shifted token positions, ties to earlier tokens, recurrent state and downstream file dependencies. Compare a whole-file rebuild, replay from the earliest affected checkpoint and local page replacement. Preserve only independently valid state. If equivalence fails, widen the replay or invalidate and rebuild. Measure every fallback.
5. Compare the expected parent again at commit. Record durable intent before replacement. Publish committed bytes with verified state for that exact revision or an explicit cache miss. Reconcile an interrupted publication against disk before a reader opens the current revision. A missing cache may be rebuilt from bytes. A failed write must never advertise new KV as committed. Retain the old root for pinned readers and test rollback.
6. Return a compact receipt containing the resulting revision and changed ranges. Ask a fresh reader to use the changed value in a second edit without sending the full file. Count all hidden replay and rereads, including after eviction or restart.

## Smallest discriminating experiment

Freeze a three-file workspace. A generator uses a mutable setting, a caller depends on that generator, and a third file is unrelated. Prepare the original once. Change the setting early in the file, read through the caller, make a dependent change, then revert. Give a second reader the previous pinned revision. Require the original reader to see the new value and the pinned reader to retain the old one until explicit adoption. A stale write must fail. An unrelated file must stay byte-identical.

Run the same trace with append, equal-length substitution, insertion, deletion, rename, no-op and a token-boundary edit. Include repeated substrings, a change before a dependent suffix, changes at page boundaries and a deletion leaving a stale canary. Force a publication interruption and an independent external edit. Use the Marsh generator overwrite as a semantic control. Check final terrain, save/load and a subsequent edit. A cache-equivalent wrong program still fails.

| Arm | What changes | Comparison |
|---|---|---|
| A | Ordinary text tools with prefix caching | Conventional reference |
| B | Typed direct edits, full canonical prefill after each change | Isolate edit protocol and provide the correctness oracle |
| C | Same typed edits, rebuild only the changed file and required dependents | Resident Patch baseline |
| D | Replay from the first affected checkpoint | Test incremental recomputation |
| E | Decode changes into the file view or write a validated KV delta | Test native state updates |
| F | Trained edit policy or learned state update, each tested separately | Determine what training adds beyond the same runtime |

Replay identical accepted edits first. Then run autonomous tasks with matched evidence, roles, budget, tool permissions, seeds and both arm orders. Compare untrained and trained policies with identical cache implementations. Lock the verifier and evaluation split before tuning.

## Evidence and decisions

Record the initial compile, every edit, publication, following reader, conflict, fallback, eviction and rebuild. Bind receipts to revision and operation IDs. Measure logical and fresh positions, cache reads, changed tokens, recomputed positions, touched and retained pages, host and device bytes, time to first token, end-to-end time, energy when available, output length, maximum generation, cutoffs and verified outcomes. Report all failed attempts, unknowns, sample sizes and paired differences. Include one, two, four and eight subsequent edits, and zero, one and multiple readers. Charge preparation and deferred work exactly once.

- **Correctness.** Require exact resulting bytes and task behavior. Compare canonical token IDs, positions and per-layer KV or recurrent states where observable. Calibrate tolerances against repeated canonical runs at the same precision before comparing logits or continuation distributions. Mark unobservable dimensions unknown. Reject stale reads, leaked private state, unacknowledged lost edits and silent divergence.
- **Economics.** The primary outcome is total elapsed time per verified edit sequence including the next reader. Report fresh work separately. If reuse disappears after paying for invalidated descendants, publication or recovery, reject the corresponding savings claim. Show the crossover curve by edit location and size.
- **Falsifier.** An early edit that changes the correct downstream answer while the proposed local patch leaves it unchanged disproves unrestricted local replacement. Preserve that trace as a permanent regression case. A no-op must require no file rebuild.

## Training study

Collect versioned edit trajectories with legal source provenance, grounded target spans, before and after bytes, observed invalidations, verifier outcomes and rejected alternatives. Include hard negatives for stale targets, conflicting updates, deleted values and changes that require broad replay. Split by repository and time before generating variants. Remove near duplicates across splits. Keep held-out tasks, raw private traces and solution patches out of training inputs. First teach action selection, conflict handling and when to request context. Only then separately test a learned KV writer with canonical state and continuation targets, abstention and exact rebuild fallback. Count training cost and failed actions. Never trust a model to certify its own state update.

## Dependencies and ownership

| Node | Inputs → owned output | Blocked by | Status and gate |
|---|---|---|---|
| F0 | Frozen revisions and traces → byte and tokenizer fixtures | None | Measured locally. Two histories, 11 transitions each, with no-op, stale and seam checks. |
| F1 | F0 plus typed actions → single-file transaction prototype | F0 | Measured locally. Five process-exit points, competing writers, revocation and pinned bytes. Model cache publication remains open. |
| F2 | F1 plus canonical backend → [independent reader checks](../../../docs/lab_notes/RELINKING_2026-12-12.md) | F1, available compute | Partial. A 64-token source reached real mounted readers, including undo and restart. Broader isolation and state equivalence remain open. |
| F2s | F2 and edit timing → scheduling comparison | F2 | Offline chronological replay complete on two related sessions. Lazy won eight equal-price scenarios. Actual compilation economics remain open. |
| H9e | H9 scores → [matched recall](../../relink/RECALL.md) | H9 | Measured on the gap case. All 48 triples had identical recall scores across seeds. Device RNG tracing remains open. |
| H9i | Marker hypotheses → [role reversal](../../relink/RECALL.md) | H9e | Measured on one calculation. Neutral marker did at least as well as either role. No general suppression rule established. |
| H9o | Fixed payload and predecessor schedules → serving-order controls | H9i | Measured in short diagnostic runs. Immediate order was insufficient. Some score changes tracked scheduler refreshes. Direct graph attribution remains open. |
| F3 | Oracle and existing patch path → incremental comparison | F2, H9o | Proposed. Compare C/D/E at the retained boundary, marker and decision under matched executable work. |
| H10 | Verified prior decision → adoption and retention test | H9e | Proposed. Verify a decision the agent derived itself before testing whether it survives. |
| F4 | Validated traces and provenance → training plan | F1, F3 and consent | Deferred. Require repeatable residuals against exact replay and simpler schedules before training. |
| F5 | Trained and untrained variants → direct_edits/evaluation | F4, approved compute | Proposed. Held-out comparison with no correctness regression |

## F2 controls and remaining comparisons

[Methods and prior work](../../../docs/lab_notes/REVISION_RESEARCH_2026-12-12.md) detail four computational references, a writer-private canary and a comparison with demand-aware shadow compilation. Keep private and experimental states separate from a canonical reader. Any observed disclosure fails the sharing gate.

Start with a true append after the same prefix. Verify both token seams and consumption of the last accepted token. Compare a fresh contiguous reconstruction, a fresh assembly using the intended brick layout and replay from the last valid boundary. A second reader should open the committed revision without the writer's history. Require a second edit, rollback, a cold reopen and a miss after changing the predecessor, model, adapter or mask. Keep writer-private synthetic markers out of the clean view.

Report totals for zero, one and many subsequent readers. Charge the original preparation, scheduling delay, abandoned work, evictions and the next verified action. A background pass can hide latency while increasing computation. The research plan schedules no jobs.
