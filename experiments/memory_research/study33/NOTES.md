# Study 33 · When the wrong target still matches

## Evidence

Can two edits keep their intended targets when the first changes byte length?
In a synthetic CPU test, checking both ranges on one pinned source (the
unchanged starting revision) and replacing from right to left gave **32/32**
exact files and reader results. Applying in supplied order and checking each
old value against the evolving file gave **16/32** correct, eight refusals
and eight silent errors. A silent error returns success with the wrong file.
In all eight, the reader found the old middle value and a changed neighbor.

Four targets (ASCII, accented letter, letter plus combining accent, emoji)
crossed growth and shrinkage, unique and repeated values, and both orders.
Ranges use UTF-8 byte positions with the end excluded. An independent check
joined character slices left to right. A following reader split the output
into fields and checked the setting, middle value and both neighbors against
fixture values. Study 32 passed eight predecessor tests. Its reply recovery
checks did not test simultaneous addressing.

The strongest counterevidence is that sequential edits were perfect on all
16 rightmost-first requests. The other order failed silently only with repeats
and refused every unique target. We deliberately shifted by one field width.
These paired cases measure a failure mechanism, not its frequency or a gain
over a caller that already sorts correctly.

The pinned method refused 7/7 invalid batches with zero changes to bytes or
revision. These covered stale revision, overlap, either split edge of a
multibyte character, wrong old bytes, malformed replacement and range overflow.
Any valid miss, invalid acceptance or mutation, or zero prevented silent errors
would falsify the claim. Publication here means returning one immutable value.
Only nonempty source spans were tested. No concurrent writes, persistent
storage, model reader, GPU measurement or release verification occurred.

**Observed motivation.** Custom text produced invalid Python on simultaneous
edits. No behavior ran there. Stock and mounted passed 125/125 checks each.
There is no observed model offset error. Across five tasks the counts were

| Setup | Parsed as delivered | Worked as delivered | Worked allowing one box |
|---|---:|---:|---:|
| Stock | 5 | 4 | 4 |
| Custom text | 3 | 2 | 3 |
| Mounted | 2 | 2 | 5 |

Parsing checks syntax only. Bare code and code extracted unchanged from one
Markdown box can both earn full behavioral credit. Separately allowing a
valid sorting idiom in the judge raised custom text to 4/5 allowing a box.
The original scores stand. On 12 repair cases, recovering missing headers
moved stock and custom text from 4 and 7 strict parses to 8 each. Mounted
stayed at 10. Neither parsing nor those mixed runtime and adapter comparisons
establishes a functional advantage.

Run `python3 -B study33.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Start with `a|t|t|t`. Replace byte zero with `axx` and the middle `t` at byte
four with `!`. Predict which value the sequential reader finds in the middle.

Run `python3 -B -m unittest test_study33.Batch.test_shift -v`.

It finds `t`. Growth moves the first copy to byte four, so the old value
check succeeds and produces `axx|!|t|t`. Editing byte four before growth
produces `axx|t|!|t`.

## Next study

Can a pinned writer detect a caller that supplies character indices as byte
offsets when the wrong copy already matches before any edit? Compare today's
byte-only check with requiring an independently selected field and occurrence
to resolve to the same byte range on the pinned source. Freeze intended
targets before converting coordinates. Pair correct and mislabeled requests
after ASCII, accented and emoji prefixes with repeated targets. Include
equal-coordinate controls. Require every correct request to preserve exact
bytes and reader values, every divergent request to stop without publication,
and at least one silent baseline error prevented. Any miss falsifies the
proposal. Shared mistakes in both addresses remain outside this test.
