# Live revision checks

Can a model still use a file after its pages change during generation? Start with the [72-request transfer results and separate label controls](TRANSFER.md). The [lab note](../../docs/lab_notes/RELINKING_2026-12-12.md) gives the motivation and limits. This directory publishes synthetic inputs and selected measurements. It contains no private conversations or deployment credentials.

## Test the later recall study offline

[H9e and the role reversal](RECALL.md) include the initial stopped pass and the complete repeat. Run `python3 -IB experiments/relink/score_recall.py` from the repository root to check the [reduced synthetic score rows](recall.json). The study records both open positions, including the complete permitted recall alphabet. See the [next experiments and prior work](../../docs/lab_notes/REVISION_RESEARCH_2026-12-12.md).

## Later findings

[H9 sampling continuity](CONTINUITY.md) reports a later local study of the first arithmetic choice. [Revision recovery and shadow compilation](../../docs/lab_notes/RELINKING_2026-12-12.md) covers the independent file experiment and proposed design. The commands below reproduce the earlier pilot, H7 and its marker controls. The two later studies have aggregate reports here.

## Recalculate the 23 matched positions

From the repository root, using Python 3.10 or later, run

```sh
python3 -B experiments/relink/verify.py
python3 -B experiments/relink/markers.py
python3 -B experiments/relink/sensitivity.py
python3 -B -m unittest discover -s experiments/relink -p 'test_*.py'
python3 -B experiments/relink/paired_sources.py unique_run_name
```

The verifier reads the frozen prompt and the measured scores and recalculates the answer from the initial width, the swap action and floor division. The two files represent different worker revisions on the same problem. A timing difference between builds is not a throughput measurement.

| Build | Result | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|
| [Cursor fix](https://github.com/matlowai/hyperflare-inference/commit/7fe96c633b67901f09d700e29ce56ea2f6002a33) · [rows](cursor.json) | 13/23 | 190.78 | 191 | 0 |
| [In-flight delivery fix](https://github.com/matlowai/hyperflare-inference/commit/c9843dc131679617e68a05d2d409a68b56631190) · [rows](drain.json) | 23/23 | 190 | 190 | 0 |

The 23 rows contain five fresh requests against resident source, eight actual changes and ten unchanged interventions. Each prebuilt source occupies four 64-token pages. The live cursor includes additional tokens and reached 290 or 442. The injected token count was zero. Scores are natural log probabilities ordered by the candidate digits for widths 16, 32 and 24, respectively 4, 2 and 3. The initial build retained one extra internal sample on each swap. Its counter discrepancy is intentional evidence. The fixed build must have exactly one completion token beyond the visible tape and answer for EOS.

The source fixture uses synthetic Python modules and the checkout's read-only source resolver. Give it a fresh run name. Its output stays under the ignored tmp/relink directory. It tests the filesystem and a fresh process independently of the GPU. The three-answer scorer covers hypothetical full answer labels. The GPU probes measure single digits instead.

## Run on compatible hardware

Use a dedicated empty Helios fork server on loopback and an approved resource allocation. The client never starts or stops a server. It requires the exact WARMIND Qwen4 35B A3B DUO tokenizer and matching core, model and adapter configuration. The recorded core digest is in the row files. The protocol uses adapter scale 0.35, MTP off, concurrency two, a requested temperature of zero clamped by the core to 0.7, seed 42 and a 69,632 output allowance. GPU measurements were taken on a Blackwell RTX PRO 6000 Max-Q with one request in flight. Exact wall times and intervention cursors depend on scheduling.

```sh
python3 -B experiments/relink/run.py pilot tmp/relink-pilot --port 18091
python3 -B experiments/relink/run.py transfer tmp/relink-transfer --port 18091
python3 -B experiments/relink/run.py letters tmp/relink-letters --port 18091
```

For comparable independent runs use a fresh instance for each command. The client requests all ten digit log probabilities. For the earlier three-score instrumentation use the [frozen original client](https://github.com/matlowai/KVDeck/blob/394d8ae3ba0661ad49aabfb2435d806a31931722/experiments/relink/run.py). Choose fresh output directories under an existing ignored parent. The portable client reconstructs the requests from [pilot.json](pilot.json) or [transfer.json](transfer.json) using the frozen token IDs. It supplies no hidden solution, uses a fresh identifier per run, targets only its own active request and releases its own blocks. It aborts on an unexpected registry or tape. The archived 23-position rows are a reduced export from the original client. The portable replay exercises the same conditions without host-specific launch code or a private model path.

## Transfer protocol

The transfer matrix covers three new calculations and two previously supplied label digits. Each group has two old references, one target reference, four early and four late interventions, and a fresh reader using a separately extracted handle. Each intervention group includes a pause alone, a replacement with identical content, and changes from two different old values. Only the result and label digits are unconstrained within 0–9. The forced text supplies the earlier label once. This measures recall of a supplied decision, not independent planning.

Report each digit separately and require both for a joint pass. Keep all 72 attempts. For a qualified comparison require correct old, target and independent-reader answers, both unchanged controls correct, and the same observed cursor across all four interventions. A question mark in the verifier denotes an unqualified comparison. Treat repeated rows as related observations. The preregistered inputs are frozen before the first run. No GPU result here establishes equivalence of hidden states, general coding quality or automatic file-to-cache synchronization.
