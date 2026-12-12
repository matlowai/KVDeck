## Live GPU pilot | revision retrieval

The question asks for the first function called inside the world generation hook. The changed fixture renames that call in memory. This is literal recall, with no game edits. Both orders passed, but the second pair inherits prefix state from the first. Zero fresh text positions in that pair cannot be attributed to arm order. Compare split publication and a cross-file execution-order question next. Check usage against server deltas before claiming parity.

### Live GPU diagnostic · identifier · CD

One seed (42), WARMIND Qwen4 35B A3B DUO, greedy, 65,536 output allowance. C is text and D is a mounted prefix. Each received the same source excerpts and question, twice on the original then once on the changed revision in reverse arm order. No cache reset. The templates and positions differ. These are direct calls, outside the pi loop.

Exact answers 6/6. MeanGen 25.50, MaxGen 27, Cutoffs 0. Counters balanced and owned handles released.

| Phase | Fresh | Reused | Generated | Wall ms |
|---|---:|---:|---:|---:|
| C00 | 474 | 13 | 27 | 104.94 |
| C01 | 0 | 487 | 27 | 57.46 |
| anchor | 52 | 13 | 1 | 29.93 |
| source0 | 449 | 64 | 1 | 39.55 |
| D00 | 26 | 512 | 26 | 79.11 |
| D01 | 6 | 532 | 19 | 56.57 |
| source1 | 449 | 64 | 1 | 39.86 |
| D10 | 26 | 512 | 27 | 91.36 |
| C10 | 474 | 13 | 27 | 83.09 |

Fresh positions including all extractions were 948 for text and 1008 for KV. No speedup or release conclusion. The two digits indicate revision and repetition.

### Live GPU diagnostic · identifier · DC

One seed (42), WARMIND Qwen4 35B A3B DUO, greedy, 65,536 output allowance. C is text and D is a mounted prefix. Each received the same source excerpts and question, twice on the original then once on the changed revision in reverse arm order. No cache reset. The templates and positions differ. These are direct calls, outside the pi loop.

Exact answers 6/6. MeanGen 25.67, MaxGen 27, Cutoffs 0. Counters balanced and owned handles released.

| Phase | Fresh | Reused | Generated | Wall ms |
|---|---:|---:|---:|---:|
| anchor | 0 | 65 | 1 | 16.96 |
| source0 | 449 | 64 | 1 | 36.79 |
| D00 | 26 | 512 | 27 | 76.00 |
| D01 | 6 | 532 | 27 | 76.72 |
| C00 | 0 | 487 | 27 | 56.53 |
| C01 | 0 | 487 | 27 | 57.94 |
| C10 | 0 | 487 | 27 | 50.58 |
| source1 | 449 | 64 | 1 | 40.64 |
| D10 | 26 | 512 | 19 | 62.43 |

Fresh positions including all extractions were 0 for text and 956 for KV. No speedup or release conclusion. The two digits indicate revision and repetition.
