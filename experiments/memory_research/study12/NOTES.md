# Study 12 · What can a second candidate buy?

## Evidence

Could generating both candidates match mounted alone on fresh input
positions per reference tree, even with free perfect selection?
**No under the recorded charges.** The closed nonpilot receipt covers
157 matched pairs across 83 issues and one seed. The paired report
counts 14 matches in both arms, four in text alone, 12 in mounted
alone and 127 in neither. These totals reproduce both arm margins.

| Arm | Strict parses | Tree matches | Fresh chat | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Text | 89 | 18 | 1266923 | 13603.10 | 65499 | 0 |
| Mounted | 146 | 26 | 65815 | 11737.72 | 56990 | 0 |

Mounted setup adds 1197469 positions. Mounted alone costs 1263284
divided by 26, about 48588 per match. The strongest contrary evidence
is four recoverable misses. Even granting all four without a loss,
the simulated best choice costs 2530207 divided by 30, about 84340.
Parity requires at least 53 matches at that cost. Equivalently the
four gains buy at most 194351 extra fresh positions. This rejects
the cost case for always generating both under this proxy. It says
nothing about the marginal cost of selecting already saved edits.

Shared cache means removing calls could change charges. Known paths,
different rendering, repeated issues, 80 excluded returns and 26
flagged intervals limit inference. Generation, test costs and latency
are outside this calculation. Different trees can solve the issue.

The earlier 26 equal-size choices among 121 pairs remain a separate
frozen comparison. The single-suite table cannot identify whether
first-suite switches gain or lose on a second suite. The new checker
uses joint counts indexed by tree, screen and holdout outcome. Each
axis orders both passes, text only, mounted only, neither. Only the
text-only screen row switches. All 26 contribute to held-out totals.
A loss in any tree group or zero gains rejects the rule. The other
95 must remain fixed. Missing controls leave the question open.

No isolated scores were available. The optional REPLAY_LEDGER input
follows the synthetic example. Independent review must establish
membership, isolation, suite separation and timing before attesting
them. Aggregate checks cannot establish these facts. No candidate ran.
Behavior, independent replication, runtime parity and release remain open.

Validate with `python3 -B study12.py` and
`python3 -B -m unittest discover -v`. Six synthetic tests passed.

## Teaching exercise

Among 15 double tree misses, one pair favors text on the screen.
On holdout one favors text, one mounted and 13 neither. All other
pairs fail both ways. Predict whether those totals determine the gain.
Run `python3 -B -m unittest test_study12.Study.test_same_margins -v`.
They do not. Switching the text winner raises one pass to two.
Switching the mounted winner drops one to zero. Both assignments
preserve every separate suite total within the tree group.

## Next study

Can a failing mounted regression test target text retries cheaply
enough to preserve verified quality? Proposal only, blocked on frozen
disjoint suites, isolated scoring and attributable retry costs. On
new paired issues, request text only after a strict mounted rejection
or first-suite failure. Switch only to a strict first-suite text pass.
Compare with mounted alone under matched starting cache conditions.
Charge all setup, retries and following reads. Require base failure
and reference success on both suites and score every decision on
untouched holdout tests. Accept only with at least one new pass, no
lost passes and no increase in fresh positions per verified pass.
Any violated threshold falsifies the proposal. Missing controls,
unreconciled costs or a zero baseline denominator leave it open.
Require independent replication before use.
