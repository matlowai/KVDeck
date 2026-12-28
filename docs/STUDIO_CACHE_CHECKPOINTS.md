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

## Select an installed pi in Coding A/B

Open **Coding A/B → Choose pi installation**. Paste the path to the executable on the machine running Studio, such as `~/.local/bin/pi`, and press Enter or **Use this pi**. Studio resolves symlinks, reads the npm package version and selects **Real pi CLI (RPC)** for B. The path stays with the comparison. Check the version and resolved path after reload. **Auto-detect** uses the server's `PI_BINARY`, PATH and local bin lookup. If a selected installation becomes unavailable, select a working installation or explicitly save **Built-in Pi-Linear**. The latter uses Studio's own linear agent.

Manual selection accepts executable npm entry points for `@earendil-works/pi-coding-agent` and `@mariozechner/pi-coding-agent` in standard global npm, local, Homebrew and nvm locations. For another installation, set `KVLINK_PI_ROOTS` on the server to the trusted package directory containing the resolved executable before starting Studio. Use the platform path separator for multiple directories. Limit roots to trusted installations outside editable projects. Package metadata identifies the entry point and does not establish authenticity. A sandbox must expose the installation and Node. An executable path is local to Studio, even if the browser runs elsewhere.

Both agents can write and execute commands automatically. Use isolated sample directories. Leave B empty to create a fresh scratch copy before the first paired request. When switching projects, clear the previous B directory and start a new session. Send a shared prompt with Ctrl+Enter or use the individual boxes. Expand the Turn Inspector to score results. Check actual files and tests independently. Git counts reflect current directory status, and Σ TTFT sums per-round time to first token. Compare whole-task timing separately, including startup and preparation.

## Matched trials

Choose real pi, save the source under **Dir A**, then click **Matched trial**. Studio creates two fresh scratch copies using the existing A/B copy filters. The trial uses new chat histories and separate project paths. KVDeck uses a unique trial identifier in its system prompt and brick identity. Both agents can list, read, edit and write files. **Allow shell on both sides** adds KVDeck's command tool and pi's bash tool. Commands run automatically with the permissions of the Studio process. Scratch copies alone do not provide operating system isolation. Use trusted samples and run Studio in an isolated environment.

The trial locks its tool settings and runs both lanes sequentially. Start another matched trial to change permissions. Ordinary A/B sessions retain automatic command execution. The trial uses a shorter instruction prompt and omits the general Studio tool registry. This changes model behavior, so keep these results separate from ordinary A/B measurements.

The opening check requires pi to report zero cached tokens on its first RPC call and KVDeck to report only the prepared prefix length. Unknown counts, unexpected reuse and incomplete openings block paired follow-ups. The check covers reported opening usage only. It does not prove physical isolation on a shared backend. Later calls can reuse their own history. Use independent backend cache namespaces or dedicated fresh servers before labeling performance results cold. Do not purge a shared server.

## Turn budgets

A request to the coding agent has no time limit unless one is set on the Settings page (`agent_minutes`) or named by the caller. The coding A/B workbench follows that setting and otherwise allows 900 seconds per lane, because both sides must have the same. Both accept a positive finite `timeout_s` and an optional `max_rounds`. In the JavaScript SDK these are `timeoutS` and `maxRounds`. Leave the round count unset for a time-only run. Set it explicitly to reproduce the older KVDeck round budget. Native pi uses its RPC deadline. It has no equivalent enforced round cap here.

A KVDeck deadline stops new model requests and tool calls. The runner checks streamed events, bounds shell waits by the remaining time and reports `timed_out` separately from cancellation, the optional round cap and generation cutoffs. Timeouts are cooperative. In-progress synchronous operations and the final checkpoint can finish after the deadline. The latter defers its GPU synchronization on timeout. Review modified files before resuming an incomplete turn.

### Edit workload

[The recorded edit pair](../experiments/results/biome_edit_pair.json) predates the time-only default. Two agents edited identical copies of an existing 27-file voxel game to add a seeded marsh, travel shortcut and persistence. KVDeck prepared the 20 runtime sources without selecting files based on the request. The pi CLI used its standard tools and prefix caching. Both ran sequentially on one warm model service.

Both versions retained the starting scene and passed the 30 original tests. KVDeck attached all 20 runtime files to its first request. Its edit stopped at round 64 with four new tests failing. A later startup step overwrote most crystal and reed placements. The pi version finished in 51 rounds with more visible vegetation and crystal groups. Its travel shortcut did not restore the original pose after loading. Both preserved an edited voxel through save and load.

The server reported more prefill work for KVDeck, including initial preparation and final publication. A greater number of reused tokens does not imply lower total prefill. The agents also differed in tool use, output length and completion. This single pair cannot establish parity, reliability, or a speedup.

### Release evaluation

1. Freeze prompts, build hashes, budgets and independent acceptance checks. Include a negative control that distinguishes a generated biome from its actual state after every startup hook has run. Check the full scene after load.
2. Use repeated paired trials with equal elapsed-time budgets, alternating order, an unseen edit and unchanged tests. As a minimum screen, require at least four verified successes out of five, no fewer than pi, no silent timeouts and median time within 10% on paired successes. Report unsuccessful attempts too. Five pairs cannot establish broad equivalence.
3. Before tagging a candidate, repeat the earlier coding and long-context regressions with their pinned inputs. Check cold creation, warm composition, prefix-only reuse, restart recovery, stale source rejection, concurrent reader isolation, memory accounting and clean teardown. Resolve material regressions and skipped coverage before making claims about those paths.
4. Verify installation and rollback from a clean package, inspect security and licensing and review the report before publication. Evaluate research features separately with targeted interventions, controls and held-out tasks.

### Interpreting the prefill counters

The edit receipt at revision `6e98c94` includes a studio checkpoint at the end of the capped turn. Helios counts new input positions when prefill work completes. An extraction also performs prefill, so the server's cumulative counter covers more than chat. The aggregate identity below reconciles every input position from this run.

| Interval | Model admissions | New prefill | Reused positions | All input positions |
|---|---:|---:|---:|---:|
| KVDeck preparation | 8 extractions | 35,771 | 14,349 | 50,120 |
| KVDeck turn through final publication | 64 chats and 8 extractions | 88,536 | 5,255,060 | 5,343,596 |
| Native pi | 51 chats | 46,682 | 3,499,917 | 3,546,599 |

Each KVDeck chat used the same ordered eight handles covering 35,776 tokens. Refilling those blocks from scratch on every call would alone require 2,289,664 tokens. The measured 124,307 over the entire lifecycle rules that out. The 64 prompt usage records sum to 5,287,204. The remaining 56,392 logical positions equal 40,000 published body tokens, eight 2,048-token primers and eight sentinel positions. Published body sizes are not measurements of uncached work. Chat and publication cannot be split exactly because the receipt omitted per-response cache reads and an intermediate counter sample.

The frozen coding policy returns numbered file excerpts in addition to mounted blocks. A tokenizer reconstruction of 15 reads gives 33,585 tokens of numbered text before wrappers, including 12,855 from unchanged mounted files. Read-only tests also became publication candidates through the touched-file list. They accounted for 12,288 of the 40,000 published body tokens. These values describe different stages and must not be added to the prefill counter. The receipt field `uncached_prompt_tokens` in the measured KVDeck policy accumulated estimates of whole updated file sizes after edits. Replaying the 32 mutations exactly reproduced its 108,227 estimate. Use native counters for performance claims.

For the next comparison, retain per-response cached prompt usage and sample immediately before and after final publication. Report chat-only, first-use and amortized totals. Compare clean-file excerpts against narrow windows and evaluate deferred read-only publication with an unchanged following-reader workload. Keep dirty-file refresh and stale-read checks in every arm.

## Private observations in Coding A/B

Choose **+ Private note** beside a completed tool event or below a response. The note belongs to that session, turn, lane and event. Reopen it to amend it or review older versions. **Delete history** asks for confirmation and removes the entire note and its revisions from the local store.

This first version stores observations in IndexedDB in the current browser profile and Studio origin (scheme, hostname and port). Use a dedicated, trusted profile and origin. Other programs with access to that origin or profile may read the data. Clearing site storage can erase notes. They do not travel with a copied session. Delete notes before retiring a session. There is no remote backup or model delivery. The separate Turn Inspector lab journal is still exportable.

The visible browser regression test uses synthetic sessions and an intercepted local mock. Run `node tests/test_studio_private_notes.cjs` with Chrome, playwright-core and KVLINK_TEST_SCRATCH set to a dedicated project-local scratch directory. It checks request equality, export exclusion, edit history, response and tool targets, lane separation, a different session and deletion.
