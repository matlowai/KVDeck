# Studio cache checkpoints

Studio can publish a group of file changes at a round boundary or after a coding turn. A reader can keep using its previous ordered block IDs while a second reader publishes edits. This ownership accounting applies to kernels sharing one Helios adapter in a single Python process. Independent processes can still race between inventory validation and server admission.

## Configuration

The coding endpoint accepts these request fields. The A/B endpoint accepts the first three in `left_controls`. The JavaScript SDK exposes them in the options for `agent.run`.

| Field | SDK option | Coding default | Meaning |
|---|---|---:|---|
| `n_ctx` | `nCtx` | 524288 | Runner token budget. Verify actual backend capacity before using it. |
| `compact_scope` | `compactScope` | `prompt` | Use the assembled prompt estimate or select `tail` to count retained tool history only. |
| `compact_high_water` | `compactHighWater` | 180224 | Attempt a checkpoint strictly above this many estimated tokens. |
| `max_tokens` | `maxTokens` | 69632 | Output allowance per coding request. Explicit 65536 requests remain supported. |

The prompt default matches the absolute compaction threshold observed with pi 1.9.0 configured for a 196608 context and 16384 reserve. KVDeck's estimator, history retention and checkpoint algorithm differ from pi. Ensure the threshold plus the output allowance fits inside the chosen runner window with additional space for framing and mounted files. The native pi bridge keeps its own settings.

For a controlled tail comparison, use the same runner budget and change only the last value in this A/B configuration.

```json
{
  "left_controls": {
    "n_ctx": 524288,
    "compact_scope": "tail",
    "compact_high_water": 48000
  }
}
```

Record trigger attempts and before/after history sizes separately. Fewer than five recent tool exchanges can leave no eligible older span even when the threshold is crossed. Folding also refreshes the file checkpoint. A no-fold trajectory cannot establish an effect of changing the fold threshold.

## Publication and retirement

- Coding anchors contain paths and symbols. Checkpoints rebuild packed members, distinguish an empty file from deletion and retain pending edits when synchronization fails.
- The adapter validates its inventory before returning a warm plan. This adds a registry round trip when handles are known. If a registry restarts, missing handles invalidate the local extraction and plan caches. A failed registry query blocks reuse on supported endpoints.
- Candidate handles remain pinned through publication. Exact IDs retire only when no tracked plan needs them. Prefix deletion could also invalidate siblings such as `api_helpers` when updating `api`. Offloaded handles belong to the vault. Call `release_reader(kernel)` after the reader is idle and verify the inventory.
- A nonblank final answer on the last allowed round can finish. An unresolved tool invocation, empty answer, abort or length cutoff cannot demonstrate completion. Functional tests must independently check the result.

## Regression checks

Run the following from the checkout root in the project's test environment.

```sh
PYTHONPATH="$PWD:$PWD/tests" python3 -B -m unittest test_studio_shared_cache test_kvos3_v3_upgrades
```

[Recorded controls](../experiments/results/studio_checkpoint_controls.json) include deliberately stale source cases, final-round decisions and a live registry check. In 24 simulated edit streams, stale or missing writer checkpoints fell from nine to zero and stale refreshed reads from six to zero. The live test returned the same free page count after both readers released their blocks. These checks measure file and handle correctness. For performance comparisons measure cold extraction, elapsed edit time, actual prefill, reuse and generation separately. A client reporting zero new extraction time does not establish a server-side cache hit.
