### Live GPU diagnostic · sequence · DC

One seed (42), WARMIND Qwen4 35B A3B DUO, greedy, 65,536 output allowance. C is text and D is a mounted prefix. Each received the same source excerpts and question, twice on the original then once on the changed revision in reverse arm order. No cache reset. The templates and positions differ. These are direct calls, outside the pi loop.

Exact answers 6/6. MeanGen 65.83, MaxGen 119, Cutoffs 0. Counters balanced and owned handles released.

| Phase | Fresh | Reused | Generated | Wall ms |
|---|---:|---:|---:|---:|
| anchor | 0 | 65 | 1 | 16.39 |
| source0 | 449 | 64 | 1 | 39.78 |
| D00 | 35 | 512 | 77 | 148.40 |
| D01 | 6 | 541 | 67 | 148.23 |
| C00 | 483 | 13 | 33 | 112.31 |
| C01 | 0 | 496 | 33 | 76.81 |
| C10 | 483 | 13 | 119 | 257.09 |
| source1 | 449 | 64 | 1 | 39.94 |
| D10 | 35 | 512 | 66 | 128.82 |

Fresh positions including all extractions were 966 for text and 974 for KV. No speedup or release conclusion. The two digits indicate revision and repetition.
