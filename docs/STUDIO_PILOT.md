# Pilot KVDeck Studio with Codex or Astra

*Written in the middle of December 2026, for the older page and the settings of that time. Today your own agents use the open page through [`kvdeck mcp`](../README.md#start-it).*

The experiment is to build a game **through Studio**. The pilot can set goals, report failures and verify results. Only the model in the KV-OS lane writes game files and tests. Start with an empty directory and a new Studio state. Never point the agent at a finished solution or let the pilot fix the source.

The [Amberwatch source history](https://github.com/matlowai/amberwatch) preserves the local model's work turn by turn. An earlier prototype took about ten minutes of recorded agent time and then received direct graphics and engine edits. That mixed result is excluded. Do not use its time or images as a claim about Amberwatch.

## Start a fresh Studio

Use Python 3.11 or 3.12, Git, a desktop WebGL browser and Node.js 22 for the game checks. These commands assume a POSIX shell and a **running** local KVLink-capable Helios backend serving the intended model on port 8010. The Studio install does not supply model weights or start Helios. The pilot used WARMIND Qwen4-35B-A3B-DUO, the KVLink adapter at 0.35 and a 69,632-token output allowance. The model needs enough context for the prompt plus the output allowance.

```bash
python3 -m venv .venv-studio
. .venv-studio/bin/activate
python -m pip install --upgrade --force-reinstall "git+https://github.com/matlowai/KVDeck.git@main"
curl -fsS http://127.0.0.1:8010/v1/models
mkdir amber-sample
kvlink-studio --host 127.0.0.1 --port 8775 --workspace "$PWD/amber-sample" \
  --adapter helios --backend http://127.0.0.1:8010 --max-tokens 69632
```

Choose a new directory if that name exists. Open **http://127.0.0.1:8775/** on the Studio machine. Confirm the displayed model and live backend. Select the Code IDE skin and **Coding A/B**. Check Dir A before sending anything. Ordinary A/B agents can edit and run commands automatically. Use a disposable, OS-isolated environment without credentials, personal files or access to unrelated projects. A new folder alone is not a security boundary. Keep the backend and Studio on loopback. Keep browser profiles and private notes out of the agent's workspace.

## Paste this into the assistant controlling the browser

```text
Pilot my local KVDeck Studio in visible Chrome at http://127.0.0.1:8775/
at 1920×1080. Confirm the live model and empty, isolated Dir A with me
if either differs from the setup. Use Coding A/B, left KVDeck-OS lane,
the input directly beneath it and Send A. Leave B idle. No comparison
run. Use the Amberwatch stages below, one request at a time.

Send one bounded task at a time. Wait for the actual turn to complete.
Inspect the changed files and run independent checks inside the sample.
Open the game in a separate visible tab. Use the camera and chop controls.
If the scene fails, describe what you saw and send a minimal corrective
request. Never tell the agent that a test passed unless you verified it.
Preserve each turn's output before the next edit. Write no game code,
patches, tests or assets yourself, including temporary rendering fixes.
Ask Qwen for every change through Send A. Report any unexpected writer.

Use + Private note on a completed response or tool event for observations.
Keep observations local. Do not send note text, private data or raw traces
to the model or to a repository. Record corrections separately. Report
which checks passed, what remains uncertain, and actual agent time.
```

If browser control is unavailable, open the same page yourself and use the [prompt sequence](#prompts-for-the-local-agent). No pi installation is required for **Send A**. Avoid the shared composer for this walkthrough. If real pi is selected for a separate comparison, follow [the installation and matched trial guide](STUDIO_CACHE_CHECKPOINTS.md).

## Keep evidence useful

- Record the opening mounted prefix, fresh and reused token counts, tool failures, wall time and independent checks. A cache-read total can fall when a turn makes fewer calls.
- On a failed edit, give the agent the current file revision, smallest failing case and expected behavior. Keep a separate record of unsolicited human or pilot repairs.
- Use **Private note** for local annotations. The Turn Inspector journal is exportable. Private notes are stored in the current browser profile and origin. They are not delivered as model instructions. See [storage limits](STUDIO_CACHE_CHECKPOINTS.md#private-observations-in-coding-ab).
- Serve generated browser code separately from Studio, in a disposable profile without secrets or external network access. Inspect generated scripts before running them. Do not publish the Studio profile, session JSON, model traces, server logs or credentials.

## Prompts for the local agent

These are reusable briefs, not a raw transcript. Do not send any private reviewer notes back to the agent. Supply an unmodified local Three.js r160 browser library as a separate dependency. The pilot can serve that dependency without editing the game. Check the model's HTML for the expected path.

### 1. World

> Create Amberwatch from an empty directory. You are the only game author. Use Studio write_file and edit_file for every file, no downloads, no outside files. Use classic scripts with a locally supplied Three.js r160. Create a seeded valley with a long lake, terraced headland, safe southern overlook and downhill path. Use roughly 10–15 cm voxels, efficient typed storage, exposed-face chunks with ambient occlusion, grouped carving and exact undo. Test determinism, mesh capacity and seam updates. Reserve a bridge route. Report the API and landmarks.

### 2. Art and navigation

> Sculpt an original asymmetric limestone castle with steep teal roofs, gilded spires, pennants, lit windows, a gate and a walkable approach. Give it enough vertical space. Frame a clear view over the water with clusters of amber maples and dark evergreens. Build a multi-arch bridge with connected banks. Keep the landmarks destructible and test the geometry.

### 3. Playable world

> Create the browser entry point. Start on solid ground facing the castle. Implement a grounded first-person walker with gravity, jumping, wall sliding, small steps and water behavior. Add a visible swinging axe, multi-voxel cuts, persistent grouped undo and a safe reset. Use warm light, atmospheric perspective and reflective water. Show controls. Verify scene membership, not just mesh counts.

### 4. Play, then ask for corrections

> I will give you the observed failure, expected result, and steps to reproduce. Identify the relevant files and repair only the failure. Add a test that would have caught it. Preserve all working behavior. Report exactly what ran and what remains unverified.

Check the first frame in visible Chrome. Walk downhill, jump and land, chop a support, and try a wall and a step. Chop twice, reload and undo each change independently. Inspect the scene after rebuilding dirty chunks. Compare live backing allocations and the previous revision's geometry on identical input. Do not infer speed from triangle counts or compare incremental edits with a full rebuild and call it an optimization.

### 5. Verify authorship

> Finish the project with local setup instructions, dependency versions and test commands. Do not include logs, transcripts or credentials. Use only the Studio file tools for any change.

For each turn, preserve the previous tree and reconstruct successful writes and exact edits in order. Compare all shipped bytes with the resulting workspace. Treat ambiguous replacements, unexplained files and shell-written changes as unresolved. Keep evidence outside the project and commit only reviewed source and tests. No direct edits by the pilot, even to fix a broken build.
