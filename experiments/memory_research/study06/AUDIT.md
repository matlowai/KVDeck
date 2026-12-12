## Recovered Study 06 evidence

Frozen first 75 closed nonpilot pairs, 75 issues and one seed. The original per-call scores, response IDs, completion counts and source selection hashes were joined locally. A separate line scanner reproduced every recorded strict block count. No generated code ran.

| Arm | Zero strict blocks | Tokens in those calls | Other rejected | Tokens in other rejections |
|---|---:|---:|---:|---:|
| C | 32 | 520738 | 0 | 0 |
| D | 5 | 37496 | 3 | 59863 |

Of 618,097 rejected output tokens, at most 59,863 (9.69%) could have passed the required strict format stage and failed later. This conservative bound rules out the prediction of at least half under the frozen parser. It leaves the causes of the remaining rejections open. Zero strict blocks does not establish that the proposed repair itself was wrong.

The 26 mounted-only parses include 4 reference AST matches and 22 other parses. Only the latter belong to the proposed nonmatching-tree subset. Functional correctness remains unverified.

### Teaching exercise

If all three remaining rejections had failed at the last possible stage, would the prediction survive? Divide their entire output by the output of all forty rejected calls. Even the largest possible share falls below one tenth. An upper bound can disprove a hypothesis without knowing every failure cause.

### Next check

Before attributing the difference to model ability, hold the original answer bytes constant and test whether a conservative decoder can recover missing file headers unambiguously. Retain ambiguous and stale matches as failures. Report both parser scores. Never replace the original scores or infer functional correctness from formatting.
