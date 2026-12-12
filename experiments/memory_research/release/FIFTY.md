# Fifty small repairs in real pi

**The functional check passed. The time target failed.** With one correction allowed after a public example failed, ordinary pi completed 49/50 tasks. Both selected text and mounted KVDeck completed 50/50. Mounted KV was slower than plain pi on 48 of 49 common successes. The difference in correctness is one task, also solved by selected text. It does not establish a general KV-specific quality advantage.

## What was compared

Each task started with a small Python source file containing a seeded bug, a separate specification, and one visible example. First fix the function. Then add a batch operation without breaking the repair. All three setups ran real pi 1.9.0 through RPC with read, edit, write and list tools. No shell. Each had a fresh sandbox, a 900-second session limit, a 524,288-token context, a 69,632-token output allowance and greedy decoding with seed 42. The server used WARMIND Qwen4-35B-A3B-DUO on the custom Helios build with the same KVLink adapter at scale 0.35.

Plain pi used its tools to find the files. Selected text added a snapshot of the current files to the request. Mounted KV attached prepared model state for the same selected source, refreshing the solver block as it changed. The last two setups normalized tool-output boundaries. This is a research relay outside the packaged app. Each opening request had matching reconstructed token sequences between those two setups. Later conversations can diverge.

Ten tasks each covered text, numeric operations, graph and interval problems, state tracking and file operations. The judge ran 48 hidden inputs per task after the first edit, repeated them after the second edit and checked eight batches. One corrective prompt was available after a visible failure. We froze all inputs, checked every intentionally broken solution failed at least one hidden test and verified every reference. These are simple controlled tasks with short seeded changes. They do not measure discovery in large repositories.

## Results by setup

| Setup | First repair passed | Both edits before correction | Both edits after correction | Corrective prompts | File reads | Failed tool calls |
|---|---:|---:|---:|---:|---:|---:|
| Plain pi | 49/50 | 49/50 | 49/50 | 0 | 145 | 0 |
| Selected text | 50/50 | 46/50 | 50/50 | 4 | 60 | 0 |
| Mounted KVDeck | 50/50 | 49/50 | 50/50 | 1 | 62 | 3 |

The one plain-pi loss was a rename problem. It used the requested name as a list index instead of looking up the file that owned that name. That passed the visible example but failed 19 of 48 hidden inputs. The two selected setups fixed the problem. Every public correction in this run was on the second turn.

## Time and memory costs

On the 49 shared successes, plain pi took 2.763 seconds at the median and mounted KVDeck took 3.384 seconds. Dividing those medians gives 1.225. The target was at most 1.10. The median of the individual time ratios was 1.249. This includes pi startup, relay work, compiler checks, serving, tools, public checks and releasing handles. It excludes separate hidden scoring and server startup. The selected arms pay for additional verification inside the relay.

| Setup | Seconds including failures | Seconds per verified success | Model calls | Fresh input incl. setup | Average generated | Largest generated | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Plain pi | 150.84 | 3.08 | 296 | 19,092 | 96.84 | 2,349 | 0 |
| Selected text | 231.48 | 4.63 | 270 | 149,288 | 265.89 | 25,428 | 0 |
| Mounted KVDeck | 203.38 | 4.07 | 270 | 119,988 | 167.10 | 2,888 | 0 |

Fresh input is measured in token positions actually processed by the server. Mounted KV used less than selected text, but more than six times the fresh input of plain pi. Ordinary pi already benefits from prefix caching. The three setups took different actions. This does not isolate a hardware speedup. All 150 session intervals reconciled. The mounted arm used 270 chat calls, with the original contract and header kept resident within each task and 104 solver updates.

## Check for order and pilot effects

The original unscored pilot completed two tasks and stopped before the first model call on task three when a padding character merged with the next file header. We fixed separators, verified 150 offline renderings and started a new frozen run. Omitting those two previously exposed tasks leaves 47/48 plain and 48/48 in each selected arm. The mounted/plain median time ratio remains 1.245. Omitting the ten-task verification pilot leaves 39/40 versus 40/40 and 40/40, ratio 1.218.

| Mounted arm order | Common successes | Mounted / plain median time |
|---|---:|---:|
| 1 | 17 | 1.208 |
| 2 | 15 | 1.302 |
| 3 | 17 | 1.244 |

## Decision

This supports a hands-on usability check, not a claim of broad parity or release readiness. Keep the [earlier failed sensitivity run](PI.md) visible. Profile the extra request preparation and the cost of rebuilding small files. Repeat on genuinely larger, previously unseen projects with multi-file dependencies and isolated regression tests. Require the same quality and timing criteria.
