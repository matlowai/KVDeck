# Study 16 · How far must an edit propagate?

## Evidence

**Observed.** The study 15 follow-up already answered the retry question.
Among 27 mounted parses at 6000 characters in the frozen 176 pairs,
the published join reports 2 shared reference matches, 0 text only,
1 mounted only and 24 neither. Against mounted alone even perfect
selection adds zero matches for 52082 fresh positions. One shared
match suffices to falsify the required two gains. The optional ledger
lacks the join. Its independent gate remains open. Totals cannot attest
provenance.

The newer closed sample spans 189 pairs across 88 issues at one seed.
Text applied strictly and parsed on 100, mounted on 172. Only 20 and
31 respectively matched the reference tree. MeanGen / MaxGen / Cutoffs
were 13744.94 / 65499 / 0 and 12249.69 / 58347 / 0. Known changed paths,
shared cache, differing rendering and excluded returns limit inference.
These counts motivate checking the reader after an edit. They cannot
diagnose stale state or establish behavioral correctness.

**New CPU simulation.** Can replay from the first changed token preserve
the full rebuild result while reusing a prefix? A setting feeds a caller
that doubles it. A third value is independent. Each state records its
entire token prefix. Digits form runs and other bytes stand alone.
Insertion, substitution, deletion, no-op and revert gave 5/5 exact
agreements with rebuilding, including the caller and neighbor. Any
difference in state or expected answer falsifies correctness. A stale
write after revert was rejected despite identical source bytes.

Granting an oracle replacement of just the numeric state left incorrect
suffixes on 4/5 operations. Keeping the old caller separately gave 4/5
wrong answers. The no-op needed no replay in either arm. Across four
changes replay constructed 20 source states versus 40 for rebuilding.
Both refresh the caller on each change. This counts logical states only.
Full retokenization, history copying and reader work preclude inferring
a time saving.

**Strongest counterexample.** Adding a leading zero changes history
while preserving the doubled answer. A behavioral check alone would
miss stale evidence. Conversely the synthetic history forces suffix
divergence by construction. Both arms share tokenizer and state code.
Real cache equivalence, concurrent publication, recovery, GPU performance,
functional repairs and release gates remain unverified.

Validate with `python3 -B study16.py` and
`python3 -B -m unittest discover -v`. Seven tests passed.

## Teaching exercise

Insert 2 after the digit in `rate=1;end`. The reader now returns 24
instead of 2. Predict whether the six bytes before the insertion
preserve six states. Run
`python3 -B -m unittest test_study16.Replay.test_boundary -v`.
Only five survive. The old digit joins the new digit into one token.
That token and the four suffix states must be rebuilt.

## Next study

Can a reader safely make a second edit after publication is interrupted?
Proposal only, blocked on a synthetic durable store. Use this replay
sequence with a staged revision and a single committed root. Interrupt
after each byte, state and root publication phase, then reopen and write
the doubled value through the caller. Compare with a clean rebuild from
committed bytes and an intentionally mixed revision control. Reject on
any mixed read, stale write accepted, lost acknowledged edit or changed
neighbor. Require every interruption to recover the expected committed
revision and exact dependent write, with the mixed control detected
even for a leading zero. Record replay work through the second edit.
