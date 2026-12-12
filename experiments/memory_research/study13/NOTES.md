# Study 13 · Can a regression screen afford text retries?

## Evidence

The behavioral comparison with mounted alone remains **open**. The
closed nonpilot sample has 161 matched pairs across 83 issues at one
seed. No isolated suite scores or conditional charges were supplied.

| Observed arm | Strict parses | Tree matches | Fresh chat | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Text | 90 | 18 | 1274033 | 13673.48 | 65499 | 0 |
| Mounted | 150 | 26 | 67142 | 11834.91 | 56990 | 0 |

Both match on 14 pairs, text alone on four, mounted alone on 12
and neither on 131. Mounted setup adds 1203169 positions. In the
full-source subgroup mounted parses all 22 but matches only six.
Text uses 414249 fresh positions there.

**Simulation.** Suppose a screen detects every mounted tree miss and
only those misses. Retry 135 times and grant all four extra matches
without losses. At the mounted rate of 1270311 positions per 26
matches, the total incremental allowance is 195432 positions.
Even making every other retry and all following reads free, equal
charges within full source cost 414249 times 16/22, or 301272.
This falsifies parity under that allocation.

The strongest counterexample would concentrate at least 218817
positions on the six skipped full-source calls. The totals permit
that allocation. Shared cache could also change charges on replay.
No such concentration was measured. Tree agreement cannot establish
behavior. Known paths, rendering differences, repeated issues, 85
excluded returns and 29 flagged intervals limit inference.

**Instrument.** The synthetic fixture defines the optional REPLAY_LEDGER
aggregate. For each frozen suite report completed base runs, base passes,
completed reference runs and reference passes. Require every base to
fail and every reference to pass. Group decisions by count, mounted and
text screen states, actual switch, mounted holdout pass and selected
holdout pass. Reject means no strict candidate and scores as failure.
Fail means strict but failed the first suite. Retry once on either,
switch only on a strict text pass and retain every decision.

Each lane records setup, mounted calls, retries and following reads
with logical input equal to fresh plus reused and an independent fresh
counter. The fixture assumes at least one setup and following call per
issue. Include all associated work. Independent reviewers must attest
pairing, isolation, complete attribution and selection before unblinding.
Counts cannot prove these conditions. Missing controls, contradictory
receipts or zero mounted passes leave the test open. Otherwise any
lost pass, zero gains or higher fresh positions per holdout pass
falsifies the rule. Independent replication is required before use.
Latency, generation costs, runtime parity and release remain unverified.

Run `python3 -B study13.py` and `python3 -B -m unittest discover -v`.
Seven synthetic and arithmetic checks passed.

## Teaching exercise

Mounted spends 12 for two passes. Three retries add six and one
switch gains a pass. Predict what happens if the next reader costs
one extra position. Run
`python3 -B -m unittest test_study13.Retry.test_boundary -v`.
Initially both spend six per pass. The extra read raises the policy
to 19/3 and falsifies parity despite the gain.

## Next study

Do skipped full-source calls actually carry enough fresh work to
reverse the equal-charge result? Proposal only, blocked on an
independently reconciled aggregate joining text fresh charges to
mounted tree outcomes within each source budget for these 161 pairs.
Mask text charges on mounted matches in fixed history. Compare with
uniform charges within budget and mounted alone. Require the six
skipped full-source calls to cover at least 218817 positions and all
135 retained calls together to cost at most 195432. Either breach
falsifies affordability even with four free perfect selections.
Accept only fixed-history feasibility if both hold and all margins
reconcile. Missing joins leave it open. Actual conditional cache costs
and blind behavioral replication remain separate gates.
