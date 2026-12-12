# Study 08 · Which format failures must recovery reach?

## Evidence

Can envelope repair close the remaining parse gap while preserving
strict successes and refusing unresolved searches?

The recorded independent replay already reconciled 150 scores on 75
pairs. Among 32 text and five mounted zero-block calls, adding a file
line recovered 11 and one respectively. Text parses rose from 43 to 54
and mounted from 67 to 68. The net gain of ten falsified the required
24. Only one additional text tree matched, moving from eight to nine.
Mounted stayed at twelve. This is prior aggregate evidence.

The new calculation splits the remaining 21 text and four mounted
rejections across 13 marker-count failures, eight envelope failures
and four unresolved searches. Enumerating all 15 integer allocations
consistent with these margins places 9–13 marker failures and 4–8
envelope failures in text. Even if every text envelope parses and
no mounted envelope improves, **marker failures must contribute
at least six net parses** to tie. Depending on allocation the minimum
rises to ten. Each mounted envelope rescue raises the requirement by
one. Five net marker rescues falsify closure even in the best case.
The three later mounted rejections remain fixed.

The strongest counterpoint is that every previous eligible header
insertion parsed. The margins still allow a tie with broader recovery.
They reveal neither how many openings were duplicated nor whether
an edit was intended. Marker counts alone cannot distinguish missing
edits from repeated delimiters.

In a synthetic line grammar, removing one of two adjacent opening
lines only when the rendered prompt ended with that line recovered
one parse in one trial versus zero with the same answer and a neutral
prompt ending. Both unchanged controls failed. Hidden, stale,
ambiguous, absent and syntactically invalid targets stayed rejected.
An exact boundary match does not prove copying. No live prompt joins
were available here. This diagnostic never changes strict scores.

The separate cumulative checkpoint covers 107 closed nonpilot pairs
across 77 issues at one seed. Text and mounted parsed 64 and 98,
with 11 and 15 matching trees. MeanGen was 13507.24 and 11077.57,
MaxGen 65499 and 49150, with zero cutoffs each. Do not pool this
checkpoint with the original cohort. Known paths, repeated issues,
shared cache, rendering differences, 64 excluded returns and 20
flagged intervals limit inference. Blind behavior, runtime parity,
GPU validation and release remain open.

Validate with `python3 -B study08.py` and
`python3 -B -m unittest discover -v`. Five tests passed.

## Teaching exercise

A prompt ends with a search delimiter. The answer starts with two
copies followed by one complete visible edit. Predict what happens
if only the prompt ending changes to ordinary prose. Run
`python3 -B -m unittest test_study08.Boundary.test_prompt_swap -v`.
The diagnostic loses its parse because the repeated line no longer
matches the boundary. The unchanged answer fails in both controls.

## Next study

Could adjacent duplicate openings supply even the six net parses
needed under ideal envelope recovery? Proposal only, blocked on an
authorized independent scorer with frozen renderings and revisions.
Reconcile the header replay and classify all 13 marker failures by
arm and opening count, separating absent, single, adjacent double
and other multiple openings. Compare unchanged answers with removal
of one adjacent leading duplicate matching the final prompt line.
Use a neutral prompt ending as a negative control. Require one
complete block, unique visible current source and unchanged original
successes. Report paired parse transitions and tree changes separately.
Fewer than six net rescues falsifies sufficiency even with ideal
envelopes. Accept feasibility only if net rescues plus the observed
text envelope count reach 14 with complete accounting and zero
negative-control rescues. Actual closure requires a measured tie or
better. Blind functional checks remain independent.
