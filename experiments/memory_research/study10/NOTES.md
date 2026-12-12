# Study 10 · Choosing between strict edits

## Evidence

Can fewer changed lines recover a reference tree without losing any
mounted-first matches? **Open.** Study 09 established missed matches,
but the frozen 121 pairs lack an independently verified table linking
line counts to tree outcomes. The available replay ledger covers a
different task. Neither later checkpoint supplies the missing comparison.

The new instrument compares complete file maps against the same base.
Use byte lines with endings retained, per path, base first, Python
SequenceMatcher with automatic junk detection off. Count deletions plus
additions, including both sides of replacements. On 69 shared parses
switch only for strictly smaller text edits. Preserve two text-only and
42 mounted-only choices and eight abstentions. Compare with mounted
first on identical candidates. Any loss or zero gains falsifies the rule.

For an optional REPLAY_LEDGER export, use the fixture schema. Each row
counts both trees matching, text alone, mounted alone and neither.
Rows split shared parses by text size relative to mounted, then record
sole parses and abstentions. The checker reconciles both frozen margins
and reports switches, gains and losses separately. Independent scoring,
pair identity and unchanged selections require external verification.
Synthetic results exercise the gate only. Live switches, gains and
losses are unknown.

### Does excluding failed parses preserve the ranking?

**No.** In the closed nonpilot receipt across 129 pairs, 80 issues and
one seed, mounted leads by five reference trees. Restricting each arm
to its own strict parses drops 52 text failures and ten mounted failures.
Text then leads by 3.13 percentage points on unequal subsets.

| Arm | All attempts | Own parses | Fresh including setup | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Text | 16/129 | 16/77 | 929351 | 13633.05 | 65499 | 0 |
| Mounted | 21/129 | 21/119 | 926473 | 10964.69 | 49150 | 0 |

Mounted includes 873153 extraction positions. In a sensitivity calculation
only, give each failure denominator weight w and each parse weight one.
Solving 16/(77+52w) = 21/(119+10w) gives 287/932, about 0.308.
Above that weight mounted leads. Keep all attempts at full weight for
the primary comparison. This calculation changes no candidate.

A separate, overlapping 130-pair report checks whether pooling source
budgets alone explains reversal. It excludes 75 other calls and flags
24 intervals. Do not combine snapshots.

| Budget | Pairs | Text trees/parses | Mounted trees/parses | Text MeanGen / MaxGen | Mounted MeanGen / MaxGen | Cutoffs both |
|---|---:|---:|---:|---:|---:|---:|
| 16000 | 65 | 7/37 | 11/57 | 14737.43 / 65499 | 10188.08 / 41999 | 0 |
| 48000 | 58 | 7/36 | 8/56 | 11783.29 / 63678 | 11361.81 / 49150 | 0 |
| Full | 7 | 2/4 | 2/7 | 16881 / 49561 | 13587.14 / 42698 | 0 |

At 48000, text trails 7 to 8 across 58 attempts yet leads among own
parses. The strongest counterexample is 16000, where mounted leads
under both denominators. Full coverage ties on attempts. These margins
cannot establish superiority on the same shared parses. Known paths,
repeated issues, shared cache and differing rendering limit attribution.
Tree agreement leaves functional correctness unknown. Held-out replication,
independent blind tests, runtime parity and release gates remain open.

Validate with `python3 -B study10.py` and `python3 -B -m unittest discover -v`.
Seven synthetic tests passed.

## Teaching exercise

In six paired attempts text matches once in two parses and mounted
twice in six parses. Predict the winner when each failed parse counts
as half an attempt. Run
`python3 -B -m unittest test_study10.Study.test_reversal -v`.
Mounted wins 2/6 against 1/4. Text leads only below quarter weight,
because omitting its four failures shrinks its denominator.

## Next study

Does the apparent text advantage at 48000 survive matching both the
parse cohort and issue weights? Proposal only, blocked on independent
aggregate scoring of the frozen 58 pairs. Compare the observed own-parse
control with a paired tree difference restricted to shared parses, then
average within issue before weighting issues equally. Keep sole failures
and double failures in a separate reconciliation to the full 58 and
report issues omitted from the shared comparison. Require the original
36 and 56 parses and seven and eight tree hits, complete accounting and
positive text differences under both paired summaries. A tie or reversal
in either falsifies persistence. Missing joins leave it open. Retain
all-attempt scoring for decisions.
