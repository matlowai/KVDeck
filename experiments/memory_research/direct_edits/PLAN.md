# Direct file edits with synchronized KV state

**Independent research track · proposed December 12, 2026.** Can a model prepare a workspace once, write subsequent changes directly into each file's revisioned KV state, and keep editing without reading the whole file back? The target is a correct sequence of edits at lower total cost. Training is a separate hypothesis. Neither capability is required for the current release.

## Why this is worth testing

The existing [Resident Patch design](../../../docs/ARCHITECTURE.md) restores a checkpoint and recomputes the edited file. Studio also has a working-memory update path. Neither observation establishes that KV produced while generating a patch can serve as the canonical state of a changed file. The [repair pilot](../repairs/PILOT.md) gives a second motivation. Serialized search blocks can fail before an edit is even applied. Changing the edit protocol and changing cache execution need independent controls.

## The proposed write protocol

1. Compile once. Bind each file to its exact bytes, revision digest, tokenizer and model fingerprints, template, position mapping, dependency versions and predecessor state. Record the immutable root for each reader.
2. Address an edit by file identity, expected revision, byte interval, expected old span digest and replacement bytes. Use a typed action channel so source values no longer depend on a model repeating an exact SEARCH string. Reject ambiguity, cross-owner access, stale parents and invalid byte boundaries. Give the model a small conflict result and the current revision.
3. Stage replacement bytes and candidate KV pages privately. Test direct decoding into the file's own prefix state separately from reusing the agent's ordinary generation cache. The latter may include instructions, other files or reasoning that must never enter the file view. For a learned variant, test a predicted state delta against the same reference.
4. Retokenize across the edit boundary. Detect shifted token positions, ties to earlier tokens, recurrent state and downstream file dependencies. Compare a whole-file rebuild, replay from the earliest affected checkpoint and local page replacement. Preserve only independently valid state. If equivalence fails, widen the replay or invalidate and rebuild. Measure every fallback.
5. Compare the expected parent again at commit. Publish a new revision manifest only after a successful byte write and KV validation. Use a durable intent record for interrupted commits. Readers see one complete revision or get a retry. A missing cache may be rebuilt from bytes. A failed write must never advertise new KV as committed. Retain the old root for pinned readers and test rollback.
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
| F0 | Frozen revisions and edit trace → direct_edits/fixtures | None | Proposed. Deterministic replay, no-op and stale controls pass |
| F1 | F0 plus typed actions → direct_edits/protocol | F0 | Proposed. Byte-equivalent A/B effects and crash recovery |
| F2 | F1 plus canonical backend → direct_edits/oracle | F1, available compute | Proposed. Establish noise floor and visibility of state |
| F3 | Oracle and existing patch path → direct_edits/incremental | F2 | Proposed. Compare C/D/E including forced invalidation and fallback |
| F4 | Validated traces and provenance → direct_edits/training_plan | F1, F3 | Proposed. Lock splits, baselines and separate training authorization |
| F5 | Trained and untrained variants → direct_edits/evaluation | F4, approved compute | Proposed. Held-out comparison with no correctness regression |

An independent worker may own the fixture and evaluation track when compute is genuinely unreserved and admitted. Keep its endpoint, data directory and write set separate from the release queue. The main controller integrates reviewed results serially. This document does not launch jobs or authorize training.
