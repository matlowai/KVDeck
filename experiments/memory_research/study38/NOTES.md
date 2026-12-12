# Study 38 · Checking what an edit was allowed to change

## Evidence

Can a rule fixed before writing catch hidden errors without the finished file?
**It rejected 8/8 previously unresolved errors among 24 wrong writes with
one field covered.** A field is covered when a test can distinguish its two
tie rules. Unresolved means withholding a file without calling it wrong.

We replayed 80 synthetic pairs from study 37. Five test pools each used two
field orders, two requested fields and four writes changing neither field,
either one or both. The control rejects a wrong winner first and returns a
file only with both fields covered and both winners correct. The added rule
binds the original revision and bytes, requested name and protected name
before staging a private write. The requested value must change and the
protected value must stay equal by name. Only scoring uses the finished file.

| Fields covered | Pairs | Wrong rejected before / after | Correct returned by both |
|---|---:|---:|---:|
| Both | 32 | 24 / 24 | 8 |
| Requested only | 16 | 8 / 12 | 0 |
| Protected only | 16 | 8 / 12 | 0 |
| Neither | 16 | 0 / 12 | 0 |

A missed hidden error, any correct rejection, any incomplete return or any
changed fully covered outcome would falsify the proposal. None occurred.
Both rules withheld 12 correct files. Ten correct edits moved the protected
field by one byte across the five pools. The added parser read 3,440 bytes
of input, 1,376 on the two partial pools. We count each parent and staged
file once per trial, including unchanged writes. This excludes shared checks
and measures logical input, without measuring memory traffic or latency.

**Separate negative result.** In one extra fully covered trial both rules
returned reordered fields. Both winners were right but the bytes differed
from the reference. Checking named values cannot guarantee an exact edit.
Also, with only two legal values, any change determines the new value.
The repeated fixtures establish no general repair rate or extra correct returns.

Observed motivation includes seven tie errors in 124 stock job checks.
Across five tasks, stock, custom text and mounted code parsed as delivered
on 5, 3 and 2 and worked as delivered on 4, 2 and 2. Allowing one Markdown
box gave 4, 3 and 5 behavioral passes. Bare and extracted code can earn full
credit. A separate judge compatibility fix accepted a valid sort key and
raised custom text to 4/5 after extraction. Original scores stand.

In the same arm order, strict application and parsing scored 4, 7 and 10
of 12 repairs. Header recovery gave 8, 8 and 10. The larger 300-pair sample
recorded 146 and 254 strict parses for custom text and mounts. Neither
repair comparison tested behavior. Runtime and adapter differences limit
attribution. No live edit, GPU performance, memory update or release gate
was verified here.

Run `python3 -B study38.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Start with `jobs=last|routes=last`. Only jobs should switch to first.
Jobs sees tied scores (2, 2). Routes sees (4, 1, 1). Predict both decisions
if both switch to first.

Run `python3 -B -m unittest test_study38.Verification.test_partial -v`.

The control withholds judgment. Jobs picks the expected first item and
routes picks the unique maximum under either rule. The contract rejects
because routes changed. Moving routes one byte right alone is legal.

## Next study

Can a direct writer preserve exact surrounding bytes while allowing a
replacement to grow or shrink? Bind the prefix and suffix outside the
requested value to the parent before staging. Compare against the named
contract on the 80 pairs plus whole-field swaps in both orders and legal
reverse edits with independently frozen expected bytes. Keep caller checks.
Require rejection of every swap, exact returns on all fully covered legal
edits, no incomplete returns and unchanged original decisions. Any violation
falsifies the proposal. Count additional bytes compared. Offline proposal only.
