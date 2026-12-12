# Release decision · December 12, 2026

**Hold the release and public announcement.** The [larger repair screen](FIFTY.md) cleared the narrow functional check but missed its timing gate. On 49 common successes the mounted and plain medians were 3.384 and 2.763 seconds, a ratio of 1.225 against a limit of 1.10. The [Studio pilot](../../../docs/STUDIO_PILOT.md) and [revision diagnostics](../../relink/CONTINUITY.md) answer separate questions. Recovery, isolation, performance and release-candidate checks remain open.

## Earlier small screens

- [Five coding questions](BASELINES.md). Mounted KVDeck passed 5/5, stock Flare and the current Basalt release passed 4/5 each. A Markdown code box is accepted for functional scoring. A single tie-breaking problem separates the results. Basalt ran as an external engine, not as a KVDeck backend.
- [Real pi in three configurations](PI.md). In the first screen plain pi passed 4/5, selected text passed 4/5 with one harness failure, and mounted KV passed 5/5. In the second screen plain pi passed 5/5, selected text passed 4/5, and mounted KV passed 3/5. Both selected setups failed a large routing case. The mounted dependency repair referenced a nonexistent variable. These are actionable regressions.
- All ten selected-text versus mounted opening reconstructions matched. The server accepted 54 mounted chat calls across both screens. In each of the ten mounted sessions, two solver changes refreshed the file block while the contract and header remained reusable. All 30 accounting intervals reconciled. A fast response can still be wrong.
- The first screen used 22,161 fresh positions on mounted KV versus 4,015 on ordinary pi. In the second it was 23,792 versus 4,295. Count the extra context and publication work. This is not evidence of lower total prefill.
- The relay is an experimental test harness outside Studio. It checks rendered sequences, measures real cache use and refuses mismatches. A packaged adapter, explicit fallback visibility and appropriate isolation are required before promising this behavior in the app.

## Packaging evidence

Package and test sources matched the research branch at the time of the checks. A clean Python 3.12 wheel installation reported version 0.5.1, loaded the Studio UI and found the built-in skins. The minimal test environment passed 214 of 225 tests. Eleven required optional dependencies. Both affected test modules were rerun in a separate environment with those dependencies and passed all 17 tests including the skipped cases. Five portable C++ tests and five skin checks passed. This is a local validation on one machine. It does not establish a full CI matrix or first-use experience.

## Original acceptance criteria

The [50-task follow-up](FIFTY.md) addressed the first item and the functional part of the second. Retain the timing criterion for a new candidate.

1. Freeze a larger independent task set before looking at outcomes. Give every arm the same visible verification and at most one correction after a failing visible test. Preserve failed first attempts separately. Use independent hidden checks to verify initial repair and following edits.
2. Require at least 80 percent verified completion on the new screen, no fewer successes than plain pi and median time on common successes within 10 percent. Investigate every mounted-only regression and every integrity or transport failure. This is a practical screen, not a statistical proof of equal quality.
3. Require an actual release candidate with reproducible installation, user-visible evidence of composition, restart and stale-revision protection, isolation before any sharing claim and a trustworthy fallback. Repeat pinned repository and long-context regression suites on that candidate. Keep speculative research separate.
4. Once the quality gate is met, complete the visual Studio walkthrough with a new project and verify real changes, recovery and reload. Only then prepare a research-preview post. External publication needs its own decision.

## Fifty-task follow-up

[The larger comparison](FIFTY.md) passed the quality requirement on short repairs. It failed the time gate by a wide enough margin to keep the release on hold. Keep the previous five-task sensitivity failure visible. A separate usability assessment may now proceed.
