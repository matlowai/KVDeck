# What survives a live source replacement?

December 12, 2026 · transfer screen · synthetic Qwen4 probes

**The original 23/23 result did not carry over to the larger test.** Only 33 of 72 requests returned both the right calculation and the earlier export label. Recall was strong (71/72). Arithmetic was weak (34/72), even when no replacement occurred. Only three of the 24 real edits met all the conditions for interpreting the outcome as a recovery test. Two of those three succeeded.

## Protocol

[Inputs frozen before the first call](https://github.com/matlowai/KVDeck/blob/394d8ae3ba0661ad49aabfb2435d806a31931722/experiments/relink/transfer.json) · [Measured rows](transfer_results.json) · [Offline verifier](verify.py)

Three small Python transforms use signed coordinates. A separate decision in the forced history specifies an export label, either 5 or 8. The model chooses the result digit and then the label digit, each from 0 through 9. The two choices are the only free positions. We test whether a supplied fact survives and the model can act on the current source. No autonomous planning, file edits or code execution are scored.

Each of the six groups starts with a read of each of two old revisions and the target. A pause alone and a re-selection of the unchanged target control for the interruption. Two actual replacements change the old sources to that target. We repeat those four conditions early and late, then read the target under a separately extracted handle. All conditions share the same tokenizer, ordered source length and prompt length. The fresh reader starts a separate request on the same warm server.

| Condition | Calculation | Label | Both |
|---|---:|---:|---:|
| Starting references | 10/18 | 17/18 | 9/18 |
| Early unchanged controls | 8/12 | 12/12 | 8/12 |
| Early replacements | 6/12 | 12/12 | 6/12 |
| Late unchanged controls | 2/12 | 12/12 | 2/12 |
| Late replacements | 4/12 | 12/12 | 4/12 |
| Separate reader | 4/6 | 6/6 | 4/6 |

The source was one 256-token brick occupying four pages. Swaps were acknowledged at 290 or 397 consumed tokens, respectively 33 or 140 generated tokens. The output contained 143 fixed tokens, the first free digit, eight fixed separator tokens, the recall digit and EOS. MeanGen 154, MaxGen 154, Cutoffs 0. The median server-reported time across the 24 resident source changes was 3.05 ms, excluding preparation and downstream work.

For a qualified edit, its original and target references, both unchanged controls at that timing and the separate reader must all pass together. The four interventions at that timing must share a cursor. All cursor groups matched. Only three edits passed the control gate. No late edit qualified. Reporting 2/3 alone would hide the failures. In particular, a wrong answer after an unchanged pause cannot establish that obsolete source leaked into a decision.

## Follow-up after observing the failures

On fresh readers only, hold the nine computations fixed and vary one forced ID at zero-based index 7. Use 5, 8, A or B. End after the calculation, without asking for label recall. The first attempt with full-string tokenization changed the token count at a space before a letter. We excluded its two numeric rows and repeated the full matrix with the marker encoded in isolation and all remaining IDs fixed. That deliberately retains a noncanonical space boundary in the letter cases.

The 18 numeric outputs reproduced all 18 corresponding first answers from the original screen. Ten were correct. Seven of the eight mistakes echoed the label itself. With A and B, 18/18 were correct. The selected digit changed between 5 and 8 on four of the nine computations, and between A and B on none. MeanGen 145, MaxGen 145, Cutoffs 0. This is an exploratory contrast on the same nine calculations. It does not establish that letters are generally superior or that a label change fixes migration.

[Fresh marker results](marker_results.json) · [Offline check and optional live replay](markers.py)

## Reproduction and scope

Use the commands in [README.md](README.md). Run `python3 -B experiments/relink/markers.py` for the sensitivity check. The portable live replay uses `--port PORT --output NEW_FILE` on a dedicated, empty loopback instance. We requested temperature zero and seed 42. Flare clamps sampling to the core's supported range and derives a new continuation seed on re-admission. The raw probability of a candidate digit and the emitted choice measure different properties. Never interpret an answer flip alone as a change in hidden state. No throughput comparison or generalization claim is supported.

## What changed in the worker

These panels ran on [the reviewed worker](https://github.com/matlowai/hyperflare-inference/commit/4add0cd57f623b10e2dab519798ae63d5c393170) using the same model, 0.35 adapter setting, MTP off and a 69,632-token output allowance. The separately built executable had SHA-256 `ee114101d1ae1f21eda3d4de938de7664665ce981e538baae0290aedb7a9fe8d`. The prepared model manifest digest was `64643516626b2811cc1b4682cf75f395f5fe22a9c4040a0cd4dbf2afe363dcad`.

If a completion ends a request while a swap drains, the worker finishes it once. A grammar rollback or checkpoint takes ownership of the continuation and completes the swap command with an explicit skipped status. Cancellation and rejected admission release temporary views. The nine CPU worker regressions cover these collisions. The GPU screen exercises preserving swaps with grammar-constrained output. It does not test rewind, excision, OS crash recovery, partial device-tensor equivalence or multiple concurrent agents.

The model imposes a sampling floor. The [sampler](https://github.com/matlowai/hyperflare-inference/blob/4add0cd57f623b10e2dab519798ae63d5c393170/helios/src/server/request.rs) clamps values and the [worker](https://github.com/matlowai/hyperflare-inference/blob/4add0cd57f623b10e2dab519798ae63d5c393170/helios/src/server/runtime.rs) derives a continuation seed. A no-op can change the sampled result even when the highest-scored digit is stable. Differences in score vectors also require controls for restore, batching and cache history.

## Separate repetitions with all digit scores

A review of the first answers revealed that the core clamps temperature to a minimum of 0.7. We froze two additional panels after that observation. Both requested all ten digit log probabilities at the arithmetic slot. We kept the source length, request order, trigger targets, arithmetic grammar and exact forced length fixed. The numeric repeat retained the same label and recall alphabet. In the exploratory letter panel we changed the supplied 5/8 to A/B and the final ten recall options to A–J. These are the same nine computations on the same model, not independent held-out examples. Never add these rows to the original denominator.

Run `python3 -B experiments/relink/sensitivity.py` to compare [the numeric repeat](numeric_repeat.json) with [the letter panel](letter_results.json). The raw top digit is the unique maximum among 0–9 at the first open position. It is different from a sampled choice. A tie does not earn a unique top score. The second slot follows the first sampled answer, so its score is conditional on that answer. See [the server-reported sampling settings](sampling.json).

| Metric | Numeric repeat | Letter follow-up |
|---|---:|---:|
| Arithmetic emitted correctly | 35/72 | 57/72 |
| Earlier label recalled | 71/72 | 72/72 |
| Both correct | 34/72 | 57/72 |
| Correct digit uniquely highest-scored | 55/72 | 70/72 |
| Early replacements, both correct | 6/12 | 12/12 |
| Late replacements, both correct | 5/12 | 5/12 |
| Late unchanged controls, both correct | 2/12 | 4/12 |
| Actual changes with valid controls | 3/24 | 16/24 |
| Successful among those qualified | 2/3 | 15/16 |
| MeanGen / MaxGen / Cutoffs | 154 / 154 / 0 | 154 / 154 / 0 |

All 72 observed cursor conditions matched between panels. The numeric repeat reproduced 71 of the original arithmetic choices and all 72 label choices, with exactly matching three-candidate scores in 61 rows. For arithmetic, 27 pairs succeeded only with letters, five only with digits, 30 with both and ten with neither. Case selection was informed by the first errors. Do not interpret these counts as independent trials or general evidence for one alphabet.

**At the close of H7, late resumption remained unresolved.** In the letter panel, the correct digit had the highest raw score on all 12 late unchanged controls and all 12 late replacements. Yet only four and five respectively emitted that answer. A functional failure remains a failure regardless of rank. The current screen cannot attribute those misses to stale source. The [H9 follow-up](CONTINUITY.md) subsequently matched the predicted random word at the first decision. It also recorded a failed unchanged control. Full-stream continuity and independent attribution of recall remain open.

**Interrupted runs.** A private launcher import error ended one numeric start before inference. The first letter attempt stopped on the client's temperature guard after 66 rows. It had 53 joint passes, MeanGen 154, MaxGen 154, Cutoffs 0. We preserved [those rows](letter_interrupted.json) separately, changed admission pacing and repeated the entire panel. Sixty-five arithmetic answers and all 66 recall answers agreed on the overlap. No partial attempt contributes to the table. These observations do not compare timing.

This experiment used only isolated synthetic data. All names and prompts in the public fixtures are synthetic. The client records requested IDs, counters, endpoint receipts and selected scores. It does not capture model-internal state tensors.
