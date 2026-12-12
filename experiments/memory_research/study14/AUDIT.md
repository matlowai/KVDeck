## Study 14 follow-up · Is a text retry worth its input cost?

**The proposed blanket retry loses under the observed charges.** In the frozen 161-pair study, mounted alone spent 1,270,311 fresh positions for 26 reference tree matches. A perfect oracle skipping text when mounted already matched still spends another 1,029,804 positions to recover four matches. Its break-even allowance was only 195,432.

### Most favorable possible allocation

Replayed the 176-pair follow-up using the original request usage, paired evidence hashes and reconciled setup totals. Each matched pair occurs once. Give a hypothetical chooser the most expensive skips in each source budget, ignoring whether the skipped call was useful.

| Source characters | Calls | Skips | Text charge | Saved on actual mounted matches | Largest possible saving |
|---|---:|---:|---:|---:|---:|
| 6,000 | 31 | 3 | 59,412 | 3,842 | 8,934 |
| 16,000 | 65 | 11 | 263,953 | 42,294 | 58,004 |
| 48,000 | 58 | 8 | 563,476 | 80,951 | 120,379 |
| Full | 22 | 6 | 414,249 | 118,917 | 155,585 |

Even those ideal skips save just 342,902 of 1,301,090 fresh text positions. The remaining 958,188 exceed the allowance of 185,286. The actual outcome-conditioned remainder was 1,055,086. The calculation assumes the observed cost of each call holds under a different retry schedule. This is a retrospective bound under fixed charges, not a measured sequential retry.

### Teaching exercise

What if we retry only when the mounted patch fails to parse? That rule requires no knowledge of the reference. It selects 14 calls at a cost of 53,408 fresh positions, with **zero** new reference matches. All four recoverable text-only tree matches occur when mounted produced a parseable edit. A parser cannot distinguish all wrong edits from correct ones.

### Next decision

Keep parse failures visible. Look for an independent correctness signal that can reject a syntactically valid wrong change before paying for another generation. Compare a cheap verifier against random selection on a new held-out cohort, counting verification costs and false rejections. No functional outcome has been established by this calculation.
