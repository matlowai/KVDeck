# Learning from Studio feedback

**Research proposal · 12 December 2026.** Can a small observer identify a useful intervention, and can it improve the next verified edit enough to justify interrupting the programmer? Keep the coding model frozen for the first comparisons. Measure harness changes, memory decisions, guidance and model training separately.

This track extends the [memory OS blueprint](AGENTIC_MEMORY_OS_AND_2026_ARXIV_ROADMAP.md) and [Studio comparison controls](STUDIO_CACHE_CHECKPOINTS.md). The existing A/B inspector already saves turn scores, tags and comments. General annotations, contextual guidance, learning pipelines and collective contribution are proposals. No collection rollout, training, model download, job, new repository or publication is authorized here.

## Local ownership is a design constraint

All transcripts, annotations, source, evaluation results, replay state, derived features, embeddings, training sets and personalized weights stay local. Core Studio must support the entire workflow offline. No contribution client, network queue, background upload, remote analytics, hosted judge or automatic model download in core. A model endpoint configured for ordinary coding does not receive private research data. Context-aware notes require a verified local destination. If locality is unknown, keep them out of the request and explain why.

**Collective contribution requires a separately installed, optional plugin maintained in a different Git repository.** Keep its code, dependencies, credentials, release process and network behavior out of this repository and default distributions. A settings switch alone must never enable contribution. Core exposes at most a versioned local export format. A separately installed plugin may receive only a deliberately selected, reviewed export, without direct access to the transcript store, workspace or checkpoints. Installation grants no upload consent. Require a preview of fields, destination, purpose and retention terms, explicit approval per submission, and a local receipt. Keep participation optional and independent of all local features. No collective infrastructure is part of this roadmap change.

Separate permissions for local retention, showing a note to a local model, local training, creating an export and submitting that export. Start with no training or contribution permission. Keep reviewer-only notes out of context, model-facing retrieval, embeddings used by the agent and model-visible tool results. Apply exclusions to derived examples and descendants. Test secret and source canaries, path and identity leakage, free-text reidentification, revocation before submission and plugin removal. A hash alone does not anonymize content. Keep the live journal and training corpus outside Git. Use synthetic fixtures in repository tests.

## What a programmer sees

1. Add an unobtrusive feedback action to ordinary chat and both A/B lanes. Anchor comments to a turn, individual tool call, changed span, file revision or mounted block. Support quick reactions, tags, a free-text correction, explicit ties, both failed and insufficient evidence. Keep correctness, minimality, efficiency, verification and clarity separate. Leave unreviewed fields unknown.
2. Default each observation to **Notes only**. Toggle **Context aware** explicitly. Let a paired programmer propose a note while the model works. Show author, intended audience, scope, source revision, expiration and a preview of exactly what the agent would see. A private note cannot be promoted by a model or an imported transcript.
3. For a contextual note, choose next request, task, file, project or a named condition. Attach at the next eligible request boundary, never midway through generation. Show queued, delivered, expired, conflicted or withdrawn status and the request that consumed it. Use a separately revisioned note block. Invalidate stale file advice after an edit or branch change. Removing a note stops future inclusion and invalidates dependent context. Preserve the fact that a past request already saw it.
4. Keep advice subordinate to permissions and task constraints. Never let feedback grant shell access, override approval, trigger a tool directly or change a sealed comparison. Intervention during a comparison creates a labeled branch. Offer an untouched sibling for evaluation.

## Local event and replay contract

Use append-only event records with amendments, a local retention policy and explicit deletion controls. Keep raw artifacts separate from the index. Collect only necessary fields. Do not require private reasoning traces. Version all schemas and mark absent measurements unknown.

| Record | Minimum evidence |
|---|---|
| State before action | Project, task family, session, lane, branch, parent and event IDs, clock, exact input and file revisions, immutable workspace snapshot reference, tool results available then, model, adapter, tokenizer, prompt template, sampling, harness build, shell permission and declared tools |
| Memory and execution | Ordered block identities, revisions, dependencies, residency, extraction and invalidation, inline text references, per-call fresh and reused tokens, first-call and later reads, time to first token, elapsed phases, generation, retries, cutoffs, tool outcomes and errors |
| Human judgment | Target event and revision, pseudonymous local author or role, annotation version, timestamp, dimensions, preference, rationale, suggested correction, uncertainty, visibility, scope, permission and provenance |
| Intervention | Decision point, candidates including silence, policy version, confidence, chosen action, override, note actually included, expiry, delivery receipt, overhead and rollback |
| Outcome | Independent tests and hidden checks, edit scope and regressions, next reader and later task outcome, stale canary, human acceptance or dismissal, abandoned runs and missing labels |

Freeze the pre-decision state before inspecting outcomes. Reconstruct files, tools, permissions, message order, model settings, RNG state where available and matching context manifests. A KV handle alone cannot restore an experiment. Replay an unchanged branch first and measure variation. Label unrepeatable external effects and exclude them from causal comparisons. Fork siblings for silence, human hint, fixed hint, memory-only adjustment, harness-only change and learned advice. Change one variable per comparison. Never train on later test outcomes as input features.

## Decide which component should learn

| Track | Candidate examples | Primary test |
|---|---|---|
| Harness | Repeated reads of unchanged files, failed exact edits, malformed self-tests, redundant verification | With frozen weights, compare tool descriptions, retry rules and evidence presentation. Count regressions, extra calls and time through the following edit. |
| Coding fine-tune | Human-corrected patches and independently verified trajectories for supervised fine-tuning. For direct preference optimization (DPO), retain chosen and rejected continuations from the same effective starting input. | Compare base, supervised and preference-tuned adapters under one fixed harness. Match prompt, visible evidence, tools, state and action format. Cross-harness votes remain harness evidence unless alternatives are regenerated under matched conditions. |
| Nudge | Short, grounded hints paired with preceding evidence, delivery time, recovery and silent controls | Hold intervention timing fixed. Compare a template, retrieval, human wording and generated guidance. Measure recovery, harm to already-correct runs and extra work. |
| Pilot | Choose silence, ask a question, offer a hint, suggest a dependency, checkpoint, request verification or request human review | Hold available hints fixed. Score timing and action selection separately from wording. Begin in shadow mode with no effect on the agent. Compare against always silent, fixed triggers and human decisions. |
| Memory | Rank relevant files, choose inline versus prepared context, suggest prefetch, retention, refresh or eviction | Compare recency and dependency rules with learned ranking. Charge preparation, misses and the next reader. Protect dirty state, pinned readers, permissions and revision validity in deterministic code. |
| Failure prediction | Detect a probable loop, stale assumption or premature finish using only evidence available at the time | Report precision at a fixed interruption budget, missed failures, calibration and lead time. A predicted risk alone is insufficient evidence to intervene. |

Preserve the distinction between **what went wrong**, **whether to intervene**, **what to say** and **what actually helped**. A correction followed by success is a candidate example. Only a controlled alternative can estimate how much the correction helped. Include successful silence, rejected hints, harmful interventions, delayed regressions, unresolved cases and reviewer disagreements. Blind lane identity and randomize display order where possible.

## How small can the model be?

Treat these sizes as experimental budgets. Compare trained specialists against heavily fine-tuned 1B, 2B and 4B models. A model earns its place by improving verified outcomes at an acceptable total cost. Record parameter count and actual serialized bytes separately. The blueprint's sub-50 KiB CPU target is a hypothesis to test, including feature extraction.

| Decision frequency and evidence | Cheapest candidate | When to test a larger model |
|---|---|---|
| Every event, exact facts | Rules for permission, duplicate content hashes, changed revisions, test exit codes and allowed actions | Never delegate authority or freshness checks to a model. |
| Every few tokens or tool calls, numerical history | KiB-scale logistic regression, shallow trees or a tiny temporal filter for repeated actions, oscillation and progress stalls | Compare a small sequence encoder if ordering changes decisions. A 1–4B call at every step must justify its latency. |
| Every candidate file or block | Linear ranker or small boosted trees over recency, dependency distance, symbol overlap, changed lines, last failure and reuse cost | Test a compact dual encoder for ambiguous names and a tuned language model only for difficult cross-file dependencies. |
| At tool failure or turn end | A purpose-built 10K–1M parameter classifier over event sequences for failure type, interruption benefit and abstention. Retrieve a vetted template by class. | Try a 1–100M parameter encoder over short local error and diff windows when structure alone cannot distinguish causes. |
| At an ambiguous decision | Rank a finite action set with a small calibrated policy. Allow silence when confidence is low. | Compare a heavily tuned 1–4B pilot for competing constraints, intent, planning and uncertainty. Require a typed proposal and independent permission checks. |
| When wording or synthesis matters | Retrieve an approved hint with grounded fields, or abstain | Compare a tuned 1–4B nudge writer or reviewer for novel explanations spanning instructions, code and tool output. Measure unsupported claims and whether a shorter template works as well. |

**First candidate experiment.** Use the Studio cases where an agent repeatedly built the wrong argument shape for its own batch test. A shape checker can establish a mismatch. A tiny classifier can estimate whether another retry will waste a turn. A template can point to the contract. A tuned model can explain which nesting level is wrong. Include a look-alike where the implementation really is broken, a changed contract, and a successful self-recovery. A hint that suppresses a valid failing test counts as harm. Use these familiar examples for development only.

Compare five policies on the same held-out decisions: no intervention, deterministic rules and templates, specialist alone, tuned language model alone, and a cascade. In the cascade the CPU specialist decides whether to stay silent, use a fixed action or escalate to the language model. Log disagreements and a random sample of confident negatives so the router cannot hide missed opportunities. Compare both identical evidence and each model's best allowed representation. Separate the value of more context from the value of more parameters. Evaluate one shared multi-task model against separate specialists with the same total resource budget. Distill high-quality local teacher decisions only after verifying the labels against independent outcomes.

Measure total verified work per unit time, outcome quality, false interruptions per successful task, recovery, calibration, abstention, escalation rate, p50/p95 latency, resident RAM and VRAM, KV pages displaced, CPU time, training and update costs, and cold versus warm startup. Include tokenization, feature extraction, retrieval, routing, inference, extra agent turns and user review. Report MeanGen, MaxGen and Cutoffs for generative arms. Freeze correctness margins, acceptable harm and resource ceilings before unblinding. Choose the cheapest policy that clears all gates. If incremental benefit is uncertain, keep the simpler policy or stay silent.

## Evaluation sequence and dependencies

Split by repository, task family, time and shared branch ancestry before generating variants. Keep siblings, near duplicates, corrections and derived labels together. Evaluate personalization on future work from the same local user separately from transfer to unseen projects. Report paired outcomes, uncertainty intervals, inconclusive cases and order effects. Use fresh per-arm state and verified cache isolation for cold timing. Report deliberate within-task reuse separately. Keep shell permissions identical across paired arms. No loss, stale action, unauthorized disclosure or hidden change to a permission can count as a success.

For a longer validation, reserve a held-out multi-file order-management project. Explore, repair inventory, add reservations, persist state, revise a requirement, diagnose a regression and review the complete change. Test each stage and the next reader. Rotate branch order, preserve a no-hint sibling and check whether interventions help as the conversation grows.

F01 has a synthetic design and F02 has an initial A/B implementation. The remaining nodes are proposals. Output names below denote future local artifacts. No node authorizes execution.

| ID | Inputs → owned output | Blocked by | Acceptance gate |
|---|---|---|---|
| F01 | Existing Studio notes, permissions and synthetic events → local schema and consent fixtures | None | Review the smallest record, missing values, withdrawal, retention and local-only boundary. |
| F02 | Schema and UI mockups → annotation and visibility tests | F01 | Notes survive reload and forks. Private canaries never reach inference, shared artifacts or network traffic. |
| F03 | Versioned state and tool receipts → replay manifests and baseline variation | F01 | Reconstruct an unchanged sibling, preserve dirty files and detect stale revisions. Mark incomplete states. |
| F04 | Reviewed labels and replayable examples → local splits, harness controls and specialist baselines | F02, F03 | No future leakage or sibling overlap. Report rule, silence and failure baselines. |
| F05 | Scope and policy tests → opt-in intervention branches | F02, F03 | Verify next-request delivery, conflicts, revocation, stale notes and no-hint controls. |
| F06 | Matched alternatives and verified corrections → separate supervised and DPO evaluations | F04 | Same effective inputs for preference pairs. Beat the frozen baseline on held-out verified work without unacceptable regressions. |
| F07 | Intervention branches and specialist baselines → nudge, pilot and memory-policy shadow evaluations | F04, F05 | Compare rules, specialists, 1–4B tuning and cascade under frozen budgets. Separate selection from wording. |
| F08 | Shadow decisions and safety checks → reversible, opt-in paired trial | F07, verified isolation and permissions | Demonstrate benefit over silence and simpler controls, preserve rollback and measure harm on successful tasks. |
| F09 | Local export specification → separate-repository plugin proposal only | F01, independent future decision | No core upload path. Test minimal export, preview, consent, removal and offline operation before any contribution. |

## F01 design review · one edit, two audiences

**First implementation slice for review.** In the A/B inspector, let the reviewer attach a private comment to one lane's edit. Save it outside the workspace, reload it, amend it and delete it. Keep the existing comparison score and Markdown journal separate. The current `save_turn_note` replaces a single note on the turn and `export_markdown` renders its text. Treat those as existing journal behavior. Do not silently import earlier notes into training or reuse that export for private comments.

The following synthetic records describe two alternatives at the same point. They share an edit target but have different IDs and different payloads. Neither is a training example. The contextual record illustrates a later F05 decision. In the first slice only Notes only is available.

```json
[
  {
    "schema": 1,
    "id": "note-01",
    "target": {"session": "demo", "branch": "main", "turn": 7, "lane": "A", "event": "edit-2", "revision": "r3"},
    "visibility": "notes_only",
    "comment": "PRIVATE-CANARY-17. The patch looks right. The agent built its test with one list level missing.",
    "verification": null,
    "local_training": false,
    "export": false
  },
  {
    "schema": 1,
    "id": "note-02",
    "target": {"session": "demo", "branch": "main", "turn": 7, "lane": "A", "event": "edit-2", "revision": "r3"},
    "visibility": "context_aware",
    "hint": "Check how many arguments the batch helper expects before revising the patch.",
    "delivery": {"branch": "hint-fork", "scope": "next_request", "state": "proposed"},
    "verification": null,
    "local_training": false,
    "export": false
  }
]
```

| Consumer | Reviewer observation | Proposed hint |
|---|---|---|
| Authorized local reviewer and private store | Full first record | Full second record, including delivery state |
| Comparison transcript, ordinary chat, original branch, sibling lane, tools and model-facing search | No fields | No fields |
| Verified local model on the designated fork | No fields | Only the approved hint text, once, after scope and revision checks. Nothing while proposed. |
| Local trainer, Markdown export, diagnostics, network and contribution plugin | No fields | No fields |

**Proposed storage rule.** Keep an explicitly saved comment with its local session until the reviewer deletes it or the session is deleted. Use an immutable event identity, independent of display order. Keep amendments linked to their predecessor. On deletion remove the content and derived indexes. A retained audit marker must contain no comment text. Missing review scores stay unknown. Invalid visibility, missing targets or unverified destinations must never enable disclosure. To share guidance later, author a separate previewable hint. Never copy the private comment into it automatically.

**First acceptance test.** Save the private canary on lane A, reload, and confirm the reviewer can find it on the exact edit. Fork the session. Inspect both agents' serialized requests, tool results, search index, exported journal and diagnostic logs. Compare each with a no-note control. Fail if the canary or note metadata appears, or if the note changes model inputs. Amend and delete the comment, restart, and verify that neither version is recoverable through the application. Use a synthetic workspace and a local mock server. No inference or training is needed.

**December 12 implementation update.** [Private A/B observations](STUDIO_CACHE_CHECKPOINTS.md#private-observations-in-coding-ab) cover responses and individual tool events in the current browser profile. [Synthetic browser checks](../tests/test_studio_private_notes.cjs) exercise reload, revisions, lane and session separation, deletion and exclusion from mock requests and journal exports. This is partial F02 evidence. The prototype keys an event by its position within a timestamped turn. Stable event IDs, real fork isolation, session retirement, and coverage of diagnostics and retrieval remain open. Context delivery, training and contribution remain disabled for these notes.

**Next review.** Complete F02 isolation tests before relying on the boundary for F03 replay. Use recurring, manually verified failures to decide whether the first optimization needs a rule, a specialist or a tuned model. Start with the batch-shape checker and measure false alarms on valid tests before collecting training pairs.
