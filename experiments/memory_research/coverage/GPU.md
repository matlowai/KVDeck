### Live GPU diagnostic · split · CD

One seed (42), WARMIND Qwen4 35B A3B DUO, greedy, 65,536 output allowance. C is text and D is a mounted prefix. Each received the same source excerpts and question, twice on the original then once on the changed revision in reverse arm order. No cache reset. The templates and positions differ. These are direct calls, outside the pi loop.

Exact answers 6/6. MeanGen 23.00, MaxGen 27, Cutoffs 0. Counters balanced and owned handles released.

| Phase | Fresh | Reused | Generated | Wall ms |
|---|---:|---:|---:|---:|
| C00 | 0 | 487 | 27 | 69.18 |
| C01 | 0 | 487 | 27 | 57.72 |
| anchor | 0 | 65 | 1 | 5.52 |
| stable | 193 | 64 | 1 | 34.41 |
| source0 | 257 | 64 | 1 | 32.44 |
| D00 | 26 | 512 | 19 | 73.22 |
| D01 | 6 | 532 | 19 | 56.55 |
| source1 | 257 | 64 | 1 | 34.95 |
| D10 | 26 | 512 | 19 | 72.95 |
| C10 | 0 | 487 | 27 | 50.78 |

Fresh positions including all extractions were 0 for text and 765 for KV. No speedup or release conclusion. The two digits indicate revision and repetition.
