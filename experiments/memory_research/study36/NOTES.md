# Study 36 · Which input can expose a wrong edit?

## Evidence

Can selecting a test input prevent wrong direct edits at equal staged work?
**With both callers covered, selection rejected 8/8 wrong edits and returned
8/8 correct files exactly. Taking the first input published all eight wrong
files.** A caller uses a setting to pick a winning index. Coverage means its
original and reversed tie rules pick different winners on some available
input. A staged call runs on the proposed file before publication, which here
means returning the new bytes and revision in memory.

We replayed the four missed writes and four correct partners from study 35.
Both addresses agree even when they point to the wrong setting. The requested
setting should switch from last to first on ties. Its neighbor should stay
last. Each row reuses those eight writes with a different pair of fixed pools.
The new three-candidate pools include a tie below the maximum, a split maximum
and a three-way maximum. These are synthetic trials, not independent issues.

We froze expected indices by hand for both roles. Selection compares original
and reversed winners in order, stopping at the first difference per caller.
Only scoring sees the exact reference file. Both methods run two staged calls
per write even after a mismatch. Without coverage we charge the first input
for the missing check and withhold the file regardless of the answers.

| Pool | Wrong returned, first / selected | Exact, first / selected | Extra calls |
|---|---:|---:|---:|
| Original plus ties | 4 / 0 | 4 / 4 | 64 |
| Held-out triples | 4 / 0 | 4 / 4 | 80 |
| Neither covered | 4 / 0 | 4 / 0 | 64 |
| Requested only | 0 / 0 | 4 / 0 | 48 |

Each outcome column has four opportunities per method per row. Each method
spent 16 staged calls per row. Extra calls are selection alone, zero for the
control. Any covered miss, failure to reduce wrong returns on covered cases,
or silent pass without coverage would falsify the proposal. None occurred.

The strongest counterexample to broader usefulness is the last row. The
first input alone separated all eight writes. Selection reported unresolved
on all eight, just as when neither caller was covered. It forfeited four good
writes and failed to classify four visible errors as errors. Across both
uncovered rows all 16 decisions remained unresolved. No speed claim follows.

The observed motivation was a stock tie reversal on 7/124 job checks. Its
cause need not involve addressing. Across five tasks, stock, custom text and
mounted answers parsed as delivered on 5, 3 and 2 and worked as delivered on
4, 2 and 2. Allowing extraction of one Markdown box without changing its code
gave 4, 3 and 5 behavioral passes. Bare and boxed solutions can both earn full
credit. A separate judge compatibility check allowed a valid sorting idiom
and raised custom text with extraction to 4/5. Primary scores stand.

On 12 separate repair pairs strict application and parsing gave 4, 7 and 10
successes in that order. Header recovery gave 8, 8 and 10. The larger closed
repair sample also measured structure without execution. Runtime and adapter
differences limit attribution. No live edit, KV update, GPU measurement or
release gate was validated here.

Run `python3 -B study36.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Predict which input selection takes from (2, 2, 4), (3, 3, 3), (1, 4, 4).
Indices start at zero. The requested rule should now prefer the first winner.

Run `python3 -B -m unittest test_study36.Verification.test_lower_tie -v`.

The second input wins selection. Both rules return index 2 on the first
input because the tied scores lose. On the second, last returns 2 and first
returns 0. Four selection calls suffice to expose the difference.

## Next study

Can a visible contradiction justify rejection before full coverage without
authorizing a partially checked edit? Compare mismatch-first rejection with
the current coverage-first rule on the same partial pools and their mirror.
Add unchanged writes and writes changing both fields so that either caller
alone can miss an error. Freeze expected winners and exact bytes independently.
Keep two staged calls and identical selection work. Require rejection of every
visible mismatch, unresolved status on all remaining incomplete checks and
unchanged results on fully covered pairs. Any partial publication, false
rejection of a correct file or failure to reduce unresolved wrong writes
falsifies the intervention. Offline proposal only.
