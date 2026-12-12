## Counter discrepancies concentrate in long generations

A retrospective audit through the first stop after 03:30 Eastern covered 173 nonempty complete intervals with no remaining open pairs and no recorded worker failure. Each had matching counts of admitted and completed requests. The audit excluded unclosed attempts, resource failures and the pilot. Of these intervals, 149 balanced and 24 had unexplained token deltas. The latter contain 58 of 356 returned calls and 2,381,147 of 5,953,681 chat generation positions. Excluding them preferentially removes long responses.

### Candidate mechanism

The local Helios source at 1dfc0a205107c99a5580af1d5638624d87a6d008 contains paths that park and resume a sequence after a loop intervention or a reasoning budget boundary. An internally resumed prefix can contribute additional work even when the user sees one completed answer. The observations below are consistent with this mechanism. The experiment did not record an independent request-level resume event.

- Fourteen anomalous windows contained 16 answers missing the usual loop metadata. Eleven were text, five mounted. Each reported internal reasoning count minus 15 matched an available trigger count in the server log, respecting multiplicity. Counts alone do not prove identity.
- Eleven anomalous windows included a response with loop metadata and at least 65,536 generated positions. One window had both signals.
- Diagnostic rule fitted to these records only. For a missing-metadata answer, predict extra input equal to logical prompt plus reported reasoning positions plus two. For a long response with metadata, predict logical prompt plus 65,537. Sum by window. It reconstructs the extra logical input exactly in 22 of 24 windows and within one position in the other two. No signal occurred in the 149 balanced windows.
- The rule does not reconcile extra generated positions. All 24 windows remain excluded from the verified comparison. It is unsafe to promote a result just because a derived rule fits it.

### Teaching exercise

If 58 of 356 calls are excluded, how much generation is omitted? The answer is about 40%, despite only 16% of calls being omitted. State both denominators. Report costs over all attempts separately from a comparison conditional on exact reconciliation.

### Next study

Freeze this rule and evaluate future disjoint intervals. Record an explicit resume ID, original request ID, carried length, extra fresh and reused positions, injected tokens and discarded speculative positions before assigning any residual to a mechanism. Keep the same safety and release gates. Distinguish a correct answer from a fully attributed computation.
