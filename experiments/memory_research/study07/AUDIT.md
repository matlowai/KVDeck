## Study 07 follow-up · Header insertion cannot close the gap

An offline replay reproduced all 150 original score records from the frozen 75-pair roster. Inputs were checked against stored answer digests, the task manifest, reconstructed base files and rendered source hashes. We left every original score intact. Among 37 zero-block calls, the alternative parser only prepended one file line to a single complete bare block when its SEARCH occurred once across the pinned candidate files and was visible in the corresponding rendered excerpt. No generated code ran.

| Arm | Strict parse | Eligible insertions | New parse total | Reference trees before → after |
|---|---:|---:|---:|---:|
| Text | 43/75 | 11 | 54/75 | 8 → 9 |
| Mounted | 67/75 | 1 | 68/75 | 12 → 12 |

All 12 eligible insertions parsed. Of the remaining 25 rejections, 13 failed marker counts, eight had extra text or a different envelope, and four lacked a unique source match. The gap shrank from 24 to 14. Header omission alone cannot explain the difference. Even allowing every text rejection with exactly one literal SEARCH marker would recover at most 23 calls, short of the required 24.

### Teaching exercise

Does a new parse mean a new verified fix? Of twelve additional parses only one matched the reference tree. Functional correctness is still unknown for both matching and nonmatching trees. Keep the permissive diagnostic separate from the original score.

### Next question

Investigate the remaining format errors by failure class without changing answers. Compare frozen output formatting against model-visible prompt boundaries and distinguish absent edits from ambiguous file targets. Preserve the question of whether any alternative repair actually fixes the issue.
