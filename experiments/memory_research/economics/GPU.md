### Live GPU diagnostic · split · DC

One seed (42), WARMIND Qwen4 35B A3B DUO, greedy, 65,536 output allowance. C is text and D is a mounted prefix. Each received the same source excerpts and question, twice on the original then once on the changed revision in reverse arm order. No cache reset. The templates and positions differ. These are direct calls, outside the pi loop.

Exact answers 6/6. MeanGen 23.00, MaxGen 27, Cutoffs 0. Counters balanced and owned handles released.

| Phase | Fresh | Reused | Generated | Wall ms |
|---|---:|---:|---:|---:|
| anchor | 0 | 65 | 1 | 16.30 |
| stable | 193 | 64 | 1 | 34.41 |
| source0 | 257 | 64 | 1 | 34.84 |
| D00 | 26 | 512 | 19 | 72.66 |
| D01 | 6 | 532 | 19 | 59.15 |
| C00 | 0 | 487 | 27 | 58.02 |
| C01 | 0 | 487 | 27 | 57.15 |
| C10 | 0 | 487 | 27 | 51.02 |
| source1 | 257 | 64 | 1 | 34.91 |
| D10 | 26 | 512 | 19 | 71.27 |

Fresh positions including all extractions were 0 for text and 765 for KV. No speedup or release conclusion. The two digits indicate revision and repetition.
