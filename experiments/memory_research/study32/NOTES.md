# Study 32 · Recovering a lost edit acknowledgement

## Evidence

Can a caller recover a substituted reply after publication clears preparation?
We simulated one lost acknowledgement per event in four histories of 26 edits.
These 104 cuts share history. We changed the stored reply and recomputed its
checksum. With immediate clearing, study31 refused all 104 retries. Retaining
the length and reply in the atomic counter write recovered 104/104 exactly,
including 56 nulls. The reader replayed the remaining history with zero new
executions of the committed event at both cuts around replacement, 208/208.

Retry rebuilds only the reply and checksum. The original witness, anchor and
reader checks must agree before writing. All 104 variants retaining the old
checksum also recovered. An unrelated checksum failed in a separate control.
Any stale acknowledgement, duplicate effect, mixed fault accepted, changed
suffix or lost rollback protection would falsify the result.

* The next prepare replaces the frame. Older retries produced no writes or
  deliveries at 441 write boundaries across 100 following events.
* All 208 paired reply and request or result changes stopped. All 96 committed
  cross-history swaps stopped. Shared rollback stopped at 59 unchanged and
  41 changed revisions. Server loss alone recovered at all 59 unchanged ones.
* Intact writes matched the control at 461, with 922 successful interruption
  checks. All 253 pending repairs matched. The predecessor suite also retained
  its 506 pending interruption checks and mixed fault refusals.

Keeping the frame added 1,230 logical counter bytes in total, at most 21 per
publication, with zero extra intact writes. One restoration per primary fault
cost 104 slot writes totaling 24,722 bytes. Refusal paid no repair writes.

The strongest counterexample remains joint rollback. Restoring the whole prior
record admitted old state in one test. The anchor must be independent of slot
damage. This serial simulation assumes atomic ordered writes. Physical costs,
real crash recovery, context parity, GPU performance and release remain open.

Separately, observed strict parses were 146 and 254 per 300 text and mounted
repairs. On the 12 stock comparisons, header recovery moved stock and custom
text from 4 and 7 parses to 8 each. Mounted stayed at 10. Runtime and adapter
differences prevent attribution. On five functional tasks mounted passed five
with only two raw modules. Custom text passed three, then four under a separate
judge compatibility check. Its simultaneous edit answer remained invalid
Python. Stock passed four and missed seven tie checks. Recovering a reply
cannot establish whether the edit itself was correct.

Run `python3 -B study32.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Event 18 queues work and returns null. A caller loses the acknowledgement
and finds a different checksummed answer. Predict the writes on retry and
whether a second retry after replacement adds another queue entry.

Run `python3 -B -m unittest test_study32.Recovery.test_null -v`.

The first retry writes the slot once and acknowledges null. The second only
acknowledges. The frame stores four bytes for null plus two for length. The
anchor binds those reply contents to the existing effect. The next prepare
expires that authority even before overwriting the slot.

## Next study

Can a typed simultaneous edit avoid silent target shifts when a Unicode
replacement changes length before a second edit? The observed syntax failure
motivates testing a direct interface. It gives no evidence of offset errors.

After study32 verification, compare sequential application in supplied order
against validating every span on one pinned source and applying from right
to left. Use a separate slice reconstruction oracle. Cross both edit orders,
growth and shrinkage, repeated targets, combining marks and multibyte text.
Include a repeated target where shifted coordinates still match the search.
Reject stale revisions, overlaps and split code point boundaries atomically.

Require exact final bytes and following reader values on every valid fixture,
zero mutations on invalid requests and at least one silent control error
prevented. Any miss falsifies the proposed advantage. Report syntax admission
separately from behavior. Proposal only.
