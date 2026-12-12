# Pilot KVDeck Studio with Codex or Astra

Build a small, playable scene with a local coding agent. A browser-capable assistant operates Studio. The local model edits files. The pilot checks the actual result and gives the next instruction. You can also perform the browser steps yourself.

[Glasswater Vale](https://github.com/matlowai/glasswater-vale) has the finished source, [six prompts and checkpoints](https://github.com/matlowai/glasswater-vale/blob/main/RECREATE.md) and a [clean development log](https://github.com/matlowai/glasswater-vale/blob/main/HISTORY.md). The original six turns took 589 seconds of recorded agent time. Setup, review, browser verification and the independent graphics and engine pass took additional time. Treat this as an example, not a deadline or a promise of identical output.

## Start a fresh Studio

Use Python 3.11 or 3.12, Git, a desktop WebGL browser and Node.js 22 for the game checks. These commands assume a POSIX shell and a **running** local KVLink-capable Helios backend serving the intended model on port 8010. The Studio install does not supply model weights or start Helios. The pilot used WARMIND Qwen4-35B-A3B-DUO, the KVLink adapter at 0.35 and a 69,632-token output allowance. The model needs enough context for the prompt plus the output allowance.

```bash
python3 -m venv .venv-studio
. .venv-studio/bin/activate
python -m pip install --upgrade --force-reinstall "git+https://github.com/matlowai/KVDeck.git@main"
curl -fsS http://127.0.0.1:8010/v1/models
mkdir vale-sample
kvlink-studio --host 127.0.0.1 --port 8775 --workspace "$PWD/vale-sample" \
  --adapter helios --backend http://127.0.0.1:8010 --max-tokens 69632
```

Choose a new directory if that name exists. Open **http://127.0.0.1:8775/** on the Studio machine. Confirm the displayed model and live backend. Select the Code IDE skin and **Coding A/B**. Check Dir A before sending anything. Ordinary A/B agents can edit and run commands automatically. Use a disposable, OS-isolated environment without credentials, personal files or access to unrelated projects. A new folder alone is not a security boundary. Keep the backend and Studio on loopback. Keep browser profiles and private notes out of the agent's workspace.

## Paste this into the assistant controlling the browser

```text
Pilot my local KVDeck Studio in visible Chrome at http://127.0.0.1:8775/
at 1920×1080. Confirm the live model and empty, isolated Dir A with me
if either differs from the setup. Use Coding A/B, left KVDeck-OS lane,
the input directly beneath it and Send A. Leave B idle. No comparison
run. Use the six stages in the Glasswater Vale RECREATE.md guide.

Send one bounded task at a time. Wait for the actual turn to complete.
Inspect the changed files and run independent checks inside the sample.
Open the game in a separate visible tab. Use the camera and chop controls.
If the scene fails, describe what you saw and send a minimal corrective
request. Never tell the agent that a test passed unless you verified it.
Preserve each turn's output before the next edit. Separate your own edits
from the local model's work. Ask before changing scope or permissions.

Use + Private note on a completed response or tool event for observations.
Keep observations local. Do not send note text, private data or raw traces
to the model or to a repository. Record corrections separately. Report
which checks passed, what remains uncertain, and actual agent time.
```

If browser control is unavailable, open the same page yourself and use the [prompt sequence](https://github.com/matlowai/glasswater-vale/blob/main/RECREATE.md). No pi installation is required for **Send A**. Avoid the shared composer for this walkthrough. If real pi is selected for a separate comparison, follow [the installation and matched trial guide](STUDIO_CACHE_CHECKPOINTS.md).

## Keep evidence useful

- Record the opening mounted prefix, fresh and reused token counts, tool failures, wall time and independent checks. A cache-read total can fall when a turn makes fewer calls.
- On a failed edit, give the agent the current file revision, smallest failing case and expected behavior. Keep a separate record of unsolicited human or pilot repairs.
- Use **Private note** for local annotations. The Turn Inspector journal is exportable. Private notes are stored in the current browser profile and origin. They are not delivered as model instructions. See [storage limits](STUDIO_CACHE_CHECKPOINTS.md#private-observations-in-coding-ab).
- Serve generated browser code separately from Studio, in a disposable profile without secrets or external network access. Inspect generated scripts before running them. Do not publish the Studio profile, session JSON, model traces, server logs or credentials.
