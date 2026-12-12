### Live GPU diagnostic · split_sequence · DC

One seed (42), WARMIND Qwen4 35B A3B DUO, greedy, 65,536 output allowance. C is text and D is a mounted prefix. Each received the same source excerpts and question, twice on the original then once on the changed revision in reverse arm order. No cache reset. The templates and positions differ. These are direct calls, outside the pi loop.

Exact answers 4/6. MeanGen 94.33, MaxGen 138, Cutoffs 0. Counters balanced and owned handles released.

| Phase | Fresh | Reused | Generated | Wall ms |
|---|---:|---:|---:|---:|
| anchor | 0 | 65 | 1 | 12.96 |
| stable | 193 | 64 | 1 | 34.32 |
| source0 | 257 | 64 | 1 | 34.86 |
| D00 | 35 | 512 | 116 | 264.62 |
| D01 | 6 | 541 | 138 | 288.87 |
| C00 | 0 | 496 | 33 | 76.57 |
| C01 | 0 | 496 | 33 | 76.75 |
| C10 | 0 | 496 | 119 | 220.75 |
| source1 | 257 | 64 | 1 | 34.17 |
| D10 | 35 | 512 | 127 | 259.77 |

Fresh positions including all extractions were 0 for text and 783 for KV. No speedup or release conclusion. The two digits indicate revision and repetition.
