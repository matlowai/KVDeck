# Study 37 · When one caller can rule out an edit

## Evidence

Can one visible error justify rejection before both settings are tested?
**With one setting covered, checking mismatches first reduced unresolved
wrong writes from 24/24 to 8/24. Neither rule returned any of the 32 files.**
A caller picks a winning index using one setting. Coverage means at least one
available input changes winner when that setting's tie rule is reversed.
Unresolved means we withhold the file without declaring it wrong.

We ran 80 paired synthetic trials. Each of five input pools reused two field
orders, two requested fields and four writes. Each write changed the requested
field, its neighbor, neither or both. Only the requested field should switch
from last to first on ties. We froze expected winners and complete file bytes
separately. Only scoring used the reference file and revision.

Study 36 withheld judgment whenever coverage was incomplete. We instead reject
a wrong winner even then. Both rules share the same selection and two calls on
the proposed file, using the first input when selection finds no useful tie.
Publication means returning the staged bytes and revision in memory.

| Coverage | Wrong unresolved before / after of 12 | Selection calls per arm |
|---|---:|---:|
| Both, pairs | 0 / 0 | 128 |
| Both, triples | 0 / 0 | 160 |
| Neither | 12 / 12 | 128 |
| Requested only | 12 / 4 | 96 |
| Neighbor only | 12 / 4 | 96 |

Each arm used 32 staged calls per row. Both returned all eight exact files and
rejected all 24 wrong writes under full coverage. Across incomplete trials the
new rule rejected all 16 visible errors and left the other 32 unresolved,
including 12 correct writes. Any partial return, false rejection, missed
visible error, other incomplete decision, changed full decision or failure to
reduce unresolved errors would falsify the proposal.

The strongest limit is zero additional correct publications. Even with one
useful test, changing both fields escaped the requested check and unchanged
writes escaped the neighbor check. These are repeated fixtures. The experiment
measures classification only.

Observed motivation came from seven tie errors in 124 stock job checks.
Across five tasks, stock, custom text and mounted replies parsed as delivered
on 5, 3 and 2 and worked as delivered on 4, 2 and 2. Allowing extraction of a
single Markdown box gave 4, 3 and 5 behavioral passes. Bare and boxed code
can both earn full credit. A separate judge compatibility change allowed a
valid sort key and raised custom text to 4/5 after extraction. Primary scores
stand.

On 12 separate repair pairs, strict application and parsing scored 4, 7 and
10 in that order. Header recovery gave 8, 8 and 10. The larger closed sample
also checked structure without execution. Runtime and adapter differences
prevent attribution. No live repair, GPU cost, KV update or release gate was
verified here.

Run `python3 -B study37.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Both fields still prefer last. The requested caller sees (2, 2) and the
neighbor sees (4, 1, 1). Predict the decision if we change neither field.
What if we change both?

Run `python3 -B -m unittest test_study37.Verification.test_partial -v`.

With neither changed, the requested winner is index 1 instead of 0. Reject.
With both changed, index 0 is correct for the requested caller. The neighbor
also picks 0 under either rule because 4 wins outright. Its unintended change
remains invisible, so withhold judgment.

## Next study

Can a direct edit contract expose the eight hidden errors without knowing
the finished file? Before staging, bind the required field and permitted
change scope to the parent revision. Compare mismatch-first alone with the
same checks plus rejection for a missing required change or an altered
protected field. Replay the partial pairs and include legal length changes
that shift the neighbor's byte position. Compare field contents by name.
Accept only if all eight hidden errors become rejections with no correct
rejection, no incomplete publication and unchanged fully covered outcomes.
Any violation falsifies the intervention. Count extra bytes inspected.
Offline proposal only.
