# Study 34 · When character and byte positions disagree

## Evidence

Can a writer catch the wrong repeated copy before any edit shifts the text?
In a synthetic CPU test the byte-only writer silently changed the wrong copy
in **5 of 8** requests where positions differed. Checking a separately chosen
field and occurrence stopped **8 of 8** before calling the writer. A silent
error means the writer returned success but a reader saw the wrong values.
Both writers produced exact bytes, revision and reader values on **12 of 12**
correct requests and **4 of 4** mislabeled requests with equal positions.

Study 33 checked edits against a pinned source, the unchanged starting revision.
Here each request starts fresh. We froze the intended field and copy and built
the expected fields before converting positions. Each of three prefixes
(`a`, `é`, `🌱`) precedes two fields of six copies of `t`. We targeted the first
or fourth copy in either field. Each of 12 targets got a UTF-8 byte range and
a paired request passing character positions as bytes. The guard finds the
selected copy in the pinned bytes and compares both ends before delegating to
study 33. A reader decodes and splits the returned file and checks every field.

All four ASCII pairs agreed. The baseline already refused three divergent
requests where the old bytes differed. Four silent errors hit an earlier copy
in the same field. One crossed into the preceding field after the emoji.
Most importantly, a separate negative control gave both addresses the same
wrong copy. The guard accepted it. Agreement alone cannot establish intent.

Any correct or equal-position miss, divergent publication or source mutation,
or zero prevented silent errors falsifies the proposal. Publication means
returning a new immutable value. These deliberately repeated one-byte targets
measure a mechanism, not prevalence. No observed model failure establishes
this offset bug. Persistent writes, model readers, KV updates and GPU behavior
remain untested. Release gates remain open.

**Observed context.** On simultaneous edits, custom text produced invalid
Python, so behavior was untested. Stock and mounted each passed 125/125.
Across five tasks the original results were

| Setup | Parsed as delivered | Worked as delivered | Worked allowing one box |
|---|---:|---:|---:|
| Stock | 5 | 4 | 4 |
| Custom text | 3 | 2 | 3 |
| Mounted | 2 | 2 | 5 |

Parsing checks syntax. Bare code and code extracted unchanged from one
Markdown box can earn full behavioral credit. A separate judge compatibility
check allowed a valid sorting idiom and raised custom text to 4/5 allowing a
box. It leaves the original scores intact. On the separate 12 repair pairs,
recovering missing headers brought stock and custom text from 4 and 7 strict
parses to 8 each. Mounted stayed at 10. No behavior ran there. Runtime and
adapter differences prevent attributing these results to the edit protocol.

Run `python3 -B study34.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

In `é|tt`, change the second `t` to `!`. Counting from zero, its character
position is three. Predict what the byte-only writer returns at byte three.

Run `python3 -B -m unittest test_study34.Address.test_wrong_copy -v`.

It returns `é|!t`. The accent makes `é` occupy two UTF-8 bytes. The first
`t` starts at byte three and passes the old-byte check. Selecting the second
copy independently requires byte four and gives `é|t!`.

## Next study

Can a consumer catch a shared addressing mistake before publication when
both addresses select the same wrong setting? Stage edits to two named
settings with identical starting values. Freeze a caller's requested behavior
before selecting addresses. Compare today's agreement check with additionally
running the caller on staged bytes and checking an unrelated caller stays
unchanged. Swap field order and pair correct writes with jointly misdirected
ones. Include a branch where the requested caller masks the change, so its
output alone cannot distinguish the edits. Require every correct file to
publish exactly, every wrong file to stop, and at least one shared mistake
prevented. Any miss falsifies the check. Record masked failures separately.
This is an offline proposal only.
