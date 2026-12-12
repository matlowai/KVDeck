# Study 19 · Retiring replies across a gap

## Evidence

Can a client retire its old replies safely while another waits? In a CPU
simulation, contiguous retirement recovered every outstanding reply and cut
final storage. **A delayed first reply still pins the entire client history.**

Study 18 supplied the single writer and exact reply check. The new instrument
stores two watermarks and sets of later acknowledgements alongside receipts.
A watermark advances only through consecutive acknowledgements starting at
one. Every arm rejects numbers through its watermark before checking parents.
Full keeps all records, newest keeps the last globally, and prefix drops only
retired records. Maximum deliberately advances across holes.

Three schedules alternated two clients for 2, 8 and 32 writes each. The second
acknowledged immediately. The first acknowledged even numbers immediately,
then odd numbers in descending order. Only explicit acknowledgements count.
At each of 84 acknowledgement boundaries per arm we reopened the image and
decoded saved metadata for independent retries of every prior write. These
are repeated checks on 84 writes per arm, with one synthetic starting value.

| Writes per client | Prefix peak bytes during delay | Prefix final | Full final |
|---:|---:|---:|---:|
| 2 | 87 | 18 | 110 |
| 8 | 256 | 18 | 431 |
| 32 | 1207 | 20 | 2241 |

Longest schedule, including writes and retry probes

| Policy | Peak bytes | Final bytes | Lost / outstanding | Row comparisons | GC scans |
|---|---:|---:|---:|---:|---:|
| Full | 2324 | 2241 | 0/544 | 36080 | 0 |
| Newest | 147 | 64 | 544/544 | 1343 | 0 |
| Prefix | 1207 | 20 | 0/544 | 18056 | 1344 |
| Maximum | 152 | 20 | 496/544 | 128 | 112 |

Each made 4032 watermark checks. Prefix and full returned 588/588 exact
outstanding revision and value pairs across schedules. Each arm refused
2898/2898 retired probes using original and refreshed parents. Any accepted
retired call, retry mutation, missing or wrong outstanding answer, extra
effect, neighbor drift or failure to beat full final bytes rejects prefix.
We compared every event to a clean rebuild including the dependent reader.
Both negative controls fail reply recovery even with correct final values.

The strongest limitation is the 1206 bytes still held just before the last
acknowledgement at 32 writes each. The gap imposes no fixed storage ceiling.
Bytes measure compact JSON including pending numbers and marks, excluding the
common image. Even full records alone took 2158 final bytes. Comparisons count
reverse receipt searches and GC scans count rows inspected for retirement.
Neither prices blob decoding, rewriting, pending set work or physical storage.
We assume atomic snapshots, trusted acknowledgements, sequential issuance and
stable client identities. Concurrent writers and real crash durability are open.

Separately, the observed repair aggregate covers 195 closed pairs over 89 issues
at one seed. Text and mounted strict edits parsed in 104 and 177 cases, with
21 and 32 reference tree matches. MeanGen / MaxGen / Cutoffs were
13780.08 / 65499 / 0 and 12162.96 / 58347 / 0. Known paths, unequal rendering,
shared cache and excluded returns limit comparison. These counts cannot verify
behavior or acknowledgement order. Runtime parity, GPU savings and release
remain unverified.

Validate with `python3 -B study19.py` and `python3 -B -m unittest discover -v`.
Six tests passed.

## Teaching exercise

Starting at 1, alternate three doublings. The first client acknowledges its
second reply, then the other acknowledges its only reply. Predict the result
of retrying the first write. Run
`python3 -B -m unittest test_study19.Retirement.test_gap -v`.

The first client still has a gap at one. Its retry returns revision 1 and
value 2 while the current value stays 8. Closing the gap retires both replies
because the second acknowledgement survived reopening.

## Next study

Can a per-client window of four issued but unretired writes cap retained
records without blocking the other client? Proposal only, blocked on modeling
deferred submissions and fresh parents. Replay the 32-round delay against
unlimited prefix retention. Queue excess first-client intents before execution,
release them in order after catch-up and count queue bytes separately. Measure
peak server and combined bytes, stalled rounds and completed writes by client.
Reject on any wrong reply, duplicate effect, retired acceptance, neighbor drift
or more than four retained records per client. Require all 32 second-client
writes before gap closure, all 64 effects after drain and lower peak server
bytes. Report any shift of storage to the queue.
