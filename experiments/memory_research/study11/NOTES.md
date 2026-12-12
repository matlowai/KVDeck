# Study 11 · What does an equal-size switch risk?

## Evidence

Does the text lead at 48000 survive matching parses and weighting each
issue equally? The prior independent follow-up already answered yes.
Rechecking its aggregate gives 7/36 versus 8/56 on each arm's own
parses, a text lead of 13/252. On 36 shared parses, five match both
ways, two only for text and 29 neither. Both paired and equal-issue
differences are positive at 2/36 because each issue occurs once.
A tie or reversal on either would falsify persistence. Of 58 issues,
22 drop out, including 20 mounted-only parses with three matches and
two double failures. No text-only parses occurred. **Mounted wins
8/58 to 7/58 on all attempts**, the decision denominator. The check
relies on published distinctness and joins. Missing joins leave it open.

Can we recover missed trees without sacrificing any mounted-first hit?
In a separate post hoc simulation on the frozen 121 pairs, choose text
only when both strict parses have equal changed-line counts, otherwise
keep mounted first with sole-parse fallback. Use the prior byte-line
metric. The earlier smaller-only rule gained and lost zero.

| Equal-size choices | Both trees match | Text alone | Mounted alone | Neither |
|---|---:|---:|---:|---:|
| 26 of 69 shared parses | 7 | 3 | 1 | 15 |

Switching all 26 raises agreement from 19/121 to 21/121. **One loss
rejects the rule** despite three gains. The other 43 shared choices,
two text-only parses, 42 mounted-only parses and eight abstentions
stay fixed. Reviewing only the four discordant scores would leave
22 switches unchecked, including 15 where both trees miss. Equal
scores do not establish equal behavior or even different edits.

The latest closed nonpilot receipt is an overlapping snapshot, with
149 pairs across 81 issues and one seed. It lacks the size breakdown
needed to replicate this comparison. Keep the snapshots separate.

| Arm | Parses | Trees | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|
| Text | 87 | 18 | 13237.41 | 65499 | 0 |
| Mounted | 139 | 25 | 10739.33 | 49150 | 0 |

Known paths, shared cache, repeated issues and rendering differences
limit attribution. The replay ledger lacks blind scores. The optional
REPLAY_LEDGER checker uses the synthetic fixture schema, with tree
rows and behavioral columns in the table's outcome order. Independent
verification of membership, controls and isolation remains external.
No candidate ran here. Functional quality, runtime parity, held-out
replication and release remain open.

Validate with `python3 -B study11.py` and
`python3 -B -m unittest discover -v`. Seven synthetic tests passed.

## Teaching exercise

Suppose three switches newly pass blind tests. A fourth preserves a
pass. Predict whether the rule survives if one of the 15 double tree
misses passes only under mounted input and all other outcomes tie.
Run `python3 -B -m unittest test_study11.Study.test_hidden_loss -v`.
It fails the no-loss gate. The net gain of two hides a regression
outside the four tree disagreements.

## Next study

Can a blind regression screen preserve the mounted success while
recovering a text success among equal-size choices? Proposal only,
blocked on independently verified isolated scoring of all 26 pairs.
Freeze two disjoint suites before seeing arm labels. Require the base
to fail and the reference to pass each suite. Switch from mounted to
text only when text alone passes the first suite. Compare with mounted
first on the untouched second suite across all 26, stratifying losses
by tree agreement after selection. Accept only with complete controls,
at least one new second-suite pass and zero lost passes. Any loss or
zero gains falsifies the screen. Missing tests leave it open. Retain
the other 95 decisions and require independent replication before use.
