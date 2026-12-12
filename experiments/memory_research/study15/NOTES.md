# Study 15 · Can source budget target a second edit?

## Evidence

**Fourteen of 15 budget choices are too expensive even with perfect
selection.** The remaining choice needs two gains from 27 retries.
Whether it supplies both is unknown.

The preregistered question was already answered in the study 14 follow-up.
I checked its published top sums against the frozen counts and charges
for 176 closed nonpilot pairs across 86 issues at one seed. Skipping
the most expensive 3, 11, 8 and 6 text calls saves 8934, 58004, 120379
and 155585 fresh positions respectively. The sum of 342902 falls below
the required 1115804. The 148 remaining calls cost 958188 versus
1059974 expected under uniform skipping within budgets. Even granting
all four text-only reference tree matches, cost per match rises from
1297002 / 28 = 46321.5 mounted alone including setup to
2255190 / 32 = 70474.69. The aggregate check relies on the prior
independent ordering audit.

**New test.** The observed 14 mounted parse failures account for
53408 text positions and zero recoverable matches. All four gains
lie among 162 mounted parses. Can a rule retrying every mounted parse
in any nonempty subset of source budgets afford the gains? Keep all
176 original mounted calls and grant a free chooser that never loses
a match. Reject if the minimum extra cost exceeds 46321.5 times the
maximum possible gains.

| Source budget | Retries | Fresh cost lower bound | Gains needed |
|---|---:|---:|---:|
| 6000 | 27 | 47500 | 2 |
| 16000 | 57 | 217391 | 5 |
| 48000 | 56 | 510068 | 12 |
| Full | 22 | 414249 | 9 |

For each subset subtract at most 53408 once from total text cost.
Also bound omitted calls by the published largest sums in each group.
Use the stronger floor. Every subset containing a larger budget already
exceeds the four-gain limit of 185286.

**Strongest counterexample.** Both small-budget text matches could
be exclusive. Even the entire group costs only 59412, below the
two-gain allowance of 92643. One shared match kills that possibility.
The later cumulative receipt has 186 pairs, 99 text and 171 mounted
parses, and 20 and 31 matches respectively. It cannot resolve this
earlier overlap. MeanGen / MaxGen / Cutoffs for text and mounted were
13886.55 / 65499 / 0 and 12183.72 / 56990 / 0 on the frozen sample,
13812.02 / 65499 / 0 and 12370.81 / 58347 / 0 on the later receipt.

These are retrospective bounds under fixed charges. Shared cache,
repeated issues, known changed paths, differing templates and excluded
returns limit inference. Generation, verification and following reads
remain unpriced. No sequential policy ran. Tree agreement cannot verify
behavior. Blind replication, runtime parity and release gates remain open.

Validate with `python3 -B study15.py` and
`python3 -B -m unittest discover -v`. Seven checks passed.

## Teaching exercise

The three largest charges sum to 8934. The fourth cannot exceed
8934 / 3 = 2978. Predict whether skipping four calls could leave
only 46321 positions out of 59412. Run
`python3 -B -m unittest test_study15.Audit.test_survivor -v`.
No. At most 11912 disappear, leaving at least 47500. One gain
cannot pay for the retries.

## Next study

Can the smallest budget supply both required gains? Proposal only,
blocked on a reconciled aggregate overlap. Freeze the same 176 pairs.
Simulate requesting text only on the 27 mounted parses at 6000 and
retaining the better tree by oracle, against mounted alone. Independently
cross-tabulate reference matches on those parses. The optional
REPLAY_LEDGER object records parsed_6000 in order both, text only,
mounted only, neither. Require frozen_176_once, independent_join and
same_history all true after independent review. These attestations
cannot be proven from totals. Require 27 pairs, two text matches and
three mounted matches. Missing or inconsistent evidence stays open.
Any shared match falsifies affordability. Accept only fixed-charge
oracle feasibility if both text matches are exclusive. Even then a
blind selector would need to recover both without losing a mounted
match before any practical claim.
