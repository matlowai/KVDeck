# Overnight repair comparison · December 12, 2026

**300 reconciled pairs across 94 distinct issues.** The conventional arm C puts selected source in text with ordinary prefix caching. D mounts corresponding primed KV blocks. Each pair shares the issue, selected source bytes and seed. Both receive known changed paths. Templates and positions differ. This is a diagnostic on existing cases, outside the full agent loop. No generated code was executed.

## All reconciled attempts

| Input | Arm | Calls | Applied and parsed | Reference tree | Fresh chat | MeanGen | MaxGen | Cutoffs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6000 | C | 133 | 51 | 8 | 249435 | 18140.03 | 59528 | 0 |
| 6000 | D | 133 | 97 | 20 | 58310 | 17523.5 | 65230 | 0 |
| 16000 | C | 65 | 37 | 7 | 263953 | 14737.43 | 65499 | 0 |
| 16000 | D | 65 | 57 | 11 | 26113 | 10188.08 | 41999 | 0 |
| 48000 | C | 58 | 36 | 7 | 563476 | 11783.29 | 63678 | 0 |
| 48000 | D | 58 | 56 | 8 | 23281 | 11361.81 | 49150 | 0 |
| full | C | 44 | 22 | 7 | 833967 | 10455.25 | 49561 | 0 |
| full | D | 44 | 44 | 12 | 19780 | 7334.32 | 42698 | 0 |
| all | C | 300 | 146 | 29 | 1910831 | 15046.73 | 65499 | 0 |
| all | D | 300 | 254 | 51 | 127484 | 13248.48 | 65230 | 0 |

Source budgets are characters. Text consumed 1,910,831 fresh positions. Mounted chat consumed 127,484, plus 1,775,788 to prepare blocks, for 1,903,272 in total. The signed change relative to text is -0.40%. Chat output changed by -11.95%. These counts do not establish a wall-time speedup.

- parseable · both 138, text alone 8, mounted alone 116, neither 38.
- ast_equal · both 25, text alone 4, mounted alone 26, neither 245.

## Give each issue the same weight

Some issues appear under more source budgets or seeds than others. Average the binary scores within each issue, then average those rates across issues. Ties include joint failures. This checks sensitivity to the sampling mix. It does not remove confounding by prompt layout.

| Check | Text | Mounted | Issues favoring text | Issues favoring mounted | Tied |
|---|---:|---:|---:|---:|---:|
| parseable | 47.55% | 82.57% | 3 | 58 | 33 |
| ast_equal | 9.01% | 16.54% | 1 | 13 | 80 |

## Cache history

| Session | Pairs | Text fresh | KV chat | KV setup | KV total |
|---|---:|---:|---:|---:|---:|
| Pre-restart | 195 | 1,335,201 | 81,749 | 1,248,963 | 1,330,712 |
| Post-restart | 105 | 575,630 | 45,735 | 526,825 | 572,560 |

The model server restarted after memory pressure. The sessions contain different workloads, so comparing their totals does not isolate the effect of a reset.

## Reproducibility on 68 repeated inputs

Hold the issue, selection budget and source digest fixed. Count a positive outcome only if both seeds 119 and 283 achieve it. Failures on both seeds are excluded from the positive count but remain in its denominator.

| Check | Arm | Both seeds | First only | Second only | Neither |
|---|---|---:|---:|---:|---:|
| parseable | C | 21 | 7 | 10 | 30 |
| parseable | D | 53 | 8 | 2 | 5 |
| ast_equal | C | 3 | 4 | 4 | 57 |
| ast_equal | D | 12 | 1 | 2 | 53 |

Repeated inputs can come from the same issue under different budgets. The subset is selected by the schedule and successful accounting. Avoid extrapolating to unobserved tasks.

## Exclusions and sensitivity

Across 62 unsealed or flagged intervals, 139 returned calls are excluded from the main comparison. Another 6 windows did no work. For sensitivity only, pairing all complete recorded outputs, including flagged intervals, gives 369 pairs. Calls without a recorded counterpart total 1. The separate pilot is excluded throughout.

- C · 169 parseable, 30 reference trees, MeanGen 20118.82, MaxGen 69632, Cutoffs 1.
- D · 304 parseable, 53 reference trees, MeanGen 17600.03, MaxGen 66482, Cutoffs 0.

No token savings are assigned to unbalanced intervals. The [counter audit](RESUME_AUDIT.md) explains why excluding long calls may bias results.

## Decision and teaching check

Is a change that parses but differs from the reference wrong? The tree comparison cannot tell. A different implementation can fix the same issue. Require isolated regression and neighbor tests on pinned revisions. Preserve the original comparator and report missing results.

Next compare the [typed file-edit protocol](../direct_edits/PLAN.md) with canonical rebuilds and a following reader. [The header audit](../study07/AUDIT.md) recovered some edits without any new generation. Keep formatting, cache transport and functional outcomes separate. No release decision follows from these structural scores.

## What changed in the research program

- [Context updates](../study01/NOTES.md). In the small generator-order probe, splitting off stable content reduced fresh work from 974 to 783 but changed a six-of-six result into four of six. Shared cache history and differing renderings limit attribution. Reject this as a quality-preserving optimization.
- [Scoring audit](../study06/AUDIT.md). A strict output format was a major bottleneck. A new evaluator must preserve original scores, report recovered edits separately and test ambiguous targets.
- [Retry economics](../study15/AUDIT.md). On the earlier 176-pair roster, none of the 15 policies that retried mounted parses by source budget paid for itself under observed costs, even with perfect selection.
- [Direct edits](../study18/NOTES.md). Persisting the operation identity with its result prevented duplicate writes in 608 simulated interruption branches. [Later recovery tests](../study27/NOTES.md) used an independent client record to recover 59 rollbacks. These are CPU simulations. They do not prove a live cache update or trained writer.

## What to run next

Freeze a held-out issue roster and make isolated behavioral tests the primary gate. Verify an unchanged base failure, a reference success and an unaffected neighbor. Compare identical source bytes under the same typed edit protocol in both arms. Then test multiple dependent edits and a following reader against canonical rebuilds. Report setup, commits, retries, recovery and failures in the total cost per verified outcome.
