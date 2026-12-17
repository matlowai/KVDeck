# KVLink Lab Notes (Raw Sprint Chronicles)

## December 12 · Experimental series

Start with [the running research journal](RELINKING_2026-12-12.md) for the original question, worker fixes, failed transfer, guarded file updates, measured prefix-boundary effects and the first Studio composition check.

The latest local entry records the limits of the clean-reader experiment. Both ordinary prefix reuse and background scheduler decisions can matter to a comparison. The scheduling replay still favors lazy preparation when discarded work is charged equally.

| Question | Record |
|---|---|
| Did the 23-position pilot transfer? | [H7 signed calculations and label controls](../../experiments/relink/TRANSFER.md) |
| How much changed because of the sampling draw? | [H9 matched decisions, failed control and task breakdown](../../experiments/relink/CONTINUITY.md) |
| Why did every observed H9 recall error advance one symbol? | [Fixed-answer recall and reversal results](../../experiments/relink/RECALL.md) |
| What should we try next, and which evidence motivates it? | [Three histories, four computational references and three dependency graphs](REVISION_RESEARCH_2026-12-12.md) |
| Which file revision can a reader trust? | [F1 evidence and the F2 reconstruction plan](../../experiments/memory_research/direct_edits/PLAN.md) |
| Did faster setup improve complete repairs? | [Fifty two-edit tasks and the missed time target](../../experiments/memory_research/release/FIFTY.md) |

## December 5–6 · Original sprint

This directory archives the unedited chronological engineering notebooks from the December 5–6, 2026 research campaign that produced KVLink v0.1–v0.4.3, the 9 Empirical Engine Laws, and the `[198, 198]` BPE-valid padding discovery.

Nothing here was scrubbed or rewritten after the fact — failed hypotheses, dead ends, CUDA async stream bugs, and late-night breakthroughs are preserved verbatim for full scientific transparency.

- **[`OVERNIGHT_LOG.md`](OVERNIGHT_LOG.md)** — Cycle-by-cycle raw execution log across Stages 0–23.
- **[`MORNING_BRIEFING_2026-12-06.md`](MORNING_BRIEFING_2026-12-06.md)** — Mid-campaign checkpoint digest summarizing the initial `40/40` RepoQA, `124k` monorepo, and `L1 Resident` discoveries.

For the curated technical narrative, canonical specs, and forward plan, see:
- [`docs/KVLINK_ENGINEERING_JOURNEY.md`](../KVLINK_ENGINEERING_JOURNEY.md)
- [`docs/SCOREBOARD.md`](../SCOREBOARD.md)
- [`ROADMAP.md`](../../ROADMAP.md)
