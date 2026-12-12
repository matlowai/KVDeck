# Study 35 · When does a caller expose a wrong edit?

## Evidence

Can running two callers catch an edit when both addresses point to the same
wrong setting? **Two callers stopped 8/8 wrong edits and published 8/8 correct
files exactly** in the planned synthetic test. Study 34's agreement check
published all eight wrong files. Agreement means that the field lookup and
byte range locate the same old value. Publication means returning the staged
bytes and new revision. A caller is a function that uses a named setting to
pick a winner.

Both settings initially choose the last candidate on equal scores. Before
choosing addresses we fixed the requested winner and the unrelated caller's
unchanged winner. We crossed two field orders with two requested names and
paired each correct write with a write to the other name. An independent
named replacement supplied the exact file for scoring only.

| Wrong edits stopped | Agreement | Requested caller added | Both added |
|---|---:|---:|---:|
| Both see ties | 0/4 | 4/4 | 4/4 |
| Requested change masked by unequal scores | 0/4 | 0/4 | 4/4 |
| Extra stress test, neither sees a tie | 0/4 | 0/4 | 0/4 |

Every arm returned all four correct files exactly per row. Any incorrect
publication, missed correct file or zero prevented errors falsifies the
planned check. It passed the first two rows only. The last row falsifies
general protection even with two callers. When scores differ, the higher
score wins under either policy. All four bad files still give the wrong
winner on a later tie. These are repeated fixtures, not prevalence estimates.

The tie case reflects an observed stock failure on 7/124 job checks. Stock
picked the larger index on exact ties. There is no evidence an address error
caused it. Across five tasks, stock, custom text and mounted replies parsed
as delivered on 5, 3 and 2 tasks and worked as delivered on 4, 2 and 2.
Allowing unchanged extraction from one Markdown box gave 4, 3 and 5 passes.
Bare and boxed code can both earn full behavioral credit. Separately, allowing
a valid sorting idiom in the judge raised custom text to 4/5 with extraction.
Original scores stand.

In the separate 12 repair pairs, strict application and parsing gave 4, 7
and 10 successes in the same order. Header recovery gave 8, 8 and 10.
Even the larger closed repair sample measured parsing and structure only.
Runtime and adapter differences limit attribution. No model, persistent file,
KV update or GPU was tested here. Release gates remain open.

Run `python3 -B study35.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Start with `jobs=last|routes=last`. Jobs should prefer the first candidate
on ties. Both addresses instead change routes to first. Jobs scores are
(3, 2) and routes scores are (2, 2). Predict which caller stops publication.

Run `python3 -B -m unittest test_study35.Publication.test_neighbor -v`.

Jobs still chooses the first candidate on score alone. Routes now chooses
the first instead of the second, so the unchanged-neighbor check stops it.

## Next study

Can a verifier select an informative input before trusting a direct edit?
For each caller, run its original policy and a deliberately reversed policy
on a fixed pool of inputs. Choose the first input where winners differ, then
check the staged file against independently frozen expected winners. Compare
with taking the first input unconditionally at the same staged call count.
Use the four missed edits, their correct partners and held-out three-way
ties including ties below the maximum. Include pools with no distinguishing
input and require an explicit unresolved result there. Require exact
publication of every correct covered case, rejection of every wrong covered
case and fewer wrong publications than the control. Any miss or silent pass
without coverage falsifies the proposal. Count selection calls separately.
Offline proposal only.
