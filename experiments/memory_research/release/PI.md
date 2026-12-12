# Real pi · Two edits per task

This is a local research harness using real pi 1.9.0 over RPC. It is not a feature in the published Studio build. Each session starts from a known broken Python file and a read-only task description. The first request fixes the bug and the second adds a batch operation without breaking the fix. The original implementation failed at least one hidden test on each problem. The five tasks are reused from the earlier functional exercise, not a held-out repository suite.

Plain pi gets the problem through its own tools. Selected text inserts the current two files in the first user message. Mounted KV supplies the corresponding prefix through three precomputed blocks. Both selected paths format tool boundaries explicitly. Every setup uses the same custom Helios server, WARMIND Qwen4-35B-A3B-DUO, KVLink LoRA at 0.35, seed 42, greedy decoding and a 69,632-token output limit. Tools were read, edit, write and list. No shell. Each arm has a fresh workspace and a 900-second session limit. All changes stay in the test directory.

For a pass both turns must finish with a reply and the changes must pass independent behavior checks. The evaluator runs each changed file in an isolated process. It checks the original problem after each turn and 19 batches after the second. The file containing the specification has to stay unchanged. The setup does not test unrestricted tool use or projects with external dependencies.

Timing includes pi startup, compilation inside the relay, all model calls and tools, changes to the prepared blocks and handle release. It excludes separate verification and model startup. MeanGen and MaxGen are mean and maximum output positions per model call. Cutoffs count calls that hit the output limit. Count fresh positions spent building the blocks as part of mounted input.

## First screen · 196,608-token client context

| Problem | Plain pi | Selected text | Mounted KV |
|---|---:|---:|---:|
| Allocation | Pass · 3.35 s | Pass · 3.37 s | Pass · 4.46 s |
| Simultaneous edits | Failed checks · 4.82 s | Pass · 15.26 s | Pass · 6.49 s |
| Dependencies | Pass · 3.90 s | Pass · 3.14 s | Pass · 3.22 s |
| Routing | Pass · 11.51 s | Pass · 11.48 s | Pass · 4.78 s |
| Job selection | Pass · 7.19 s | Harness failure · 255.99 s | Pass · 10.13 s |

| Setup | Passed | Calls | Fresh input | Reused input | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain pi | 4/5 | 29 | 4,015 | 81,083 | 369.3 | 4,170 | 0 |
| Selected text | 4/5 | 33 | 82,043 | 339,358 | 3,873.9 | 26,397 | 0 |
| Mounted KV | 5/5 | 27 | 22,161 | 99,858 | 307.1 | 3,007 | 0 |

The 4 tasks both plain pi and mounted KV passed had median session times of 5.54 s and 4.62 s respectively. The ratio of those medians is 0.833. The median of per-task mounted/plain ratios is 1.077. Individual tasks vary. The narrow mounted vs plain pi screen passed.

All five opening requests matched between selected text and the corresponding mounted reconstruction. 27 mounted chat requests were served. The controller prepared 25 blocks, including 10 file updates. 15/15 session counter intervals reconciled. Failure counts and times are retained even when the model did not finish.

In the selected-text job-selection task, the harness refused a request at its stream and output allowance check after eleven completed calls. The original failed request was not retained. This is a failed control, not a negative functional score for the model. The earlier plain pi simultaneous-edits result produced runnable code but passed only 114/125 original checks.

## Sensitivity check · 524,288-token client context

| Problem | Plain pi | Selected text | Mounted KV |
|---|---:|---:|---:|
| Allocation | Pass · 4.17 s | Pass · 4.79 s | Pass · 2.94 s |
| Simultaneous edits | Pass · 6.53 s | Pass · 16.46 s | Pass · 10.64 s |
| Dependencies | Pass · 2.71 s | Pass · 3.48 s | Failed checks · 3.11 s |
| Routing | Pass · 19.16 s | Failed checks · 14.52 s | Failed checks · 8.14 s |
| Job selection | Pass · 4.74 s | Pass · 16.50 s | Pass · 6.04 s |

| Setup | Passed | Calls | Fresh input | Reused input | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain pi | 5/5 | 31 | 4,295 | 107,694 | 428.0 | 5,605 | 0 |
| Selected text | 4/5 | 30 | 52,769 | 103,060 | 777.3 | 4,548 | 0 |
| Mounted KV | 3/5 | 27 | 23,792 | 97,352 | 318.7 | 2,971 | 0 |

The 3 tasks both plain pi and mounted KV passed had median session times of 4.74 s and 6.04 s respectively. The ratio of those medians is 1.276. The median of per-task mounted/plain ratios is 1.276. Individual tasks vary. The narrow mounted vs plain pi screen did not pass.

All five opening requests matched between selected text and the corresponding mounted reconstruction. 27 mounted chat requests were served. The controller prepared 25 blocks, including 10 file updates. 15/15 session counter intervals reconciled. Failure counts and times are retained even when the model did not finish.

The second pass changed the advertised client context and reversed both task and arm order. Keep it separate from the first. It cannot identify which of those changes mattered.

## What this supports

The relay reconstructs canonical text and the corresponding KV prefix plus tail using the same local frontend. It compares token IDs, checks server prompt lengths and cache use, verifies handle order and reuses unchanged blocks. It checks that a changed solver gets a fresh handle and that the contract and tool header keep their handles. After the opening call agents can take different paths. Matching local token sequences does not prove identical internal model state or a server-side position trace.

A favorable five-task screen is a reason to try a larger set of tasks. The evidence does not establish general quality parity, faster decoding, equal cache costs, autonomous Studio parity or release readiness.
