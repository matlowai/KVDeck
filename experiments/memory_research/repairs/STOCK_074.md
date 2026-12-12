# Stock Flare alignment check · 12 issue pairs

The official [NVIDIA v0.7.4 release](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.4) ran separately without a LoRA or the custom loop breaker. Its archive digest matched the published Linux amd64 SHA-256. All 48 local runtime files matched the [publisher’s single-GPU default](https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202/tree/755fc00d6b2fbf0dbb9b864409f41bacaa87bd54). This is WARMIND Qwen4-35B-A3B-DUO, not unmodified base Qwen weights.

S is the release text control. C is text with ordinary prefix caching on the custom v0.7.1-derived server. D is mounted KVDeck on that custom server. C and D both launched with the KVLink adapter at scale 0.35. S kept the C source, chat messages, tool-free repair request, temperature 1, top-p 0.95, top-k 20, steering scale zero, seed and 69,632 output allowance with a 65,536 thinking budget. The original text payload had to match its recorded hash before the unsupported custom loop-breaker field was removed.

From the [overnight comparison](OVERNIGHT.md), rank reconciled pairs by the SHA-256 of the literal prefix `stock-v074-subset-1/` and the pair key. Take three new issues in each of the 6k, 16k, 48k and whole-file source budgets in that order. The key concatenates issue, budget and seed with underscores. No outcome filters. Each budget is measured in characters, not tokens. Technical failures would remain missing rather than be replaced.

| Configuration | Applied and parsed | Reference tree | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|
| S · release text | 4/12 | 2/12 | 10887.75 | 45517 | 0 |
| C · custom text | 7/12 | 1/12 | 10643.08 | 44135 | 0 |
| D · custom mounted | 10/12 | 1/12 | 10908.17 | 43493 | 0 |

## Paired decisions

| Check | Comparison | Both | First only | Second only | Neither |
|---|---|---:|---:|---:|---:|
| parseable | S vs C | 3 | 1 | 4 | 4 |
| parseable | S vs D | 4 | 0 | 6 | 2 |
| parseable | C vs D | 7 | 0 | 3 | 2 |
| ast_equal | S vs C | 1 | 1 | 0 | 10 |
| ast_equal | S vs D | 0 | 2 | 1 | 9 |
| ast_equal | C vs D | 0 | 1 | 1 | 10 |

## Per-issue controls

P means the original strict SEARCH blocks applied and the edited source parsed. R additionally matched the reference syntax tree. A dash means no parse. No generated code was run.

| Issue | Budget | Seed | S | C | D |
|---|---|---:|---|---|---|
| sympy__sympy-21930 | 48000 | 119 | – | P | P |
| sympy__sympy-19495 | 16000 | 119 | – | – | – |
| sympy__sympy-18189 | 16000 | 119 | – | – | R |
| sympy__sympy-24562 | 16000 | 119 | – | P | P |
| django__django-16256 | full | 119 | R | – | P |
| django__django-16667 | 6000 | 283 | – | – | – |
| sympy__sympy-24443 | 48000 | 119 | – | – | P |
| pytest-dev__pytest-7982 | 48000 | 119 | R | R | P |
| pytest-dev__pytest-8399 | full | 283 | – | P | P |
| django__django-17029 | 6000 | 119 | P | P | P |
| django__django-16100 | full | 119 | P | P | P |
| django__django-17084 | 6000 | 283 | – | P | P |

The server reported the same logical prompt length for 12/12 S and C requests. Of six stock two-call intervals, 0 had a nonzero token residual. Runtime versions, adapter state, scheduling and cache history differ. No cost or elapsed-time superiority claim follows. Responses sharing an issue and seed need not decode identically.

This small diagnostic uses known changed paths. One case moves a rate by 8.3 percentage points. Agreement does not establish equivalence, and reference-tree agreement does not prove a working fix. The next attribution control is unadapted custom text versus unadapted custom mounts, with replayed evidence and independent functional verification.

## Separate missing-header check

The original strict score stays frozen. Apply the [earlier diagnostic](../study07/AUDIT.md) to all 36 saved responses. Insert a file header only for one otherwise complete bare edit block with exactly one global target in the pinned files and a matching visible excerpt. Do not alter source lines or execute code.

| Configuration | Extra parses | Revised parses | Revised tree matches |
|---|---:|---:|---:|
| S · release text | 4 | 8/12 | 3/12 |
| C · custom text | 1 | 8/12 | 2/12 |
| D · custom mounted | 0 | 10/12 | 1/12 |

This diagnostic cuts the six-edit mounted advantage over stock to two. It recovers one more reference tree in both text arms. The practical next test is a typed edit interface shared by all arms, with blind execution checks on isolated revisions. Do not extrapolate these 12 cases to a benchmark-wide advantage.
