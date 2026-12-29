# KVDeck Quickstart: `kvdeck pi`, `kvdeck chat`, & Chimera Chat

**You need a model server that is already running.** No server yet? The [README](../README.md#start-it) shows how to start our Flare fork, which can store files. On any other server files go along as plain text ([all engines](ENGINES.md)). KVDeck itself needs no heavy ML packages.

## Prerequisites & Install

Requires Python `>= 3.11` (`pyproject.toml` installs the `kvdeck` and `kvdeckd` entry points).

```bash
git clone https://github.com/matlowai/KVDeck.git
cd KVDeck
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
```

---

## Tier 0 — Works Today on ANY OpenAI-Compatible Backend

**As text only**, KVDeck talks to any server with OpenAI's chat format. Without `--backend`, `kvdeck` and `kvdeck chat` look for one on this computer: on the ports 8010 (our Flare fork, as in the README), 18091, 18820 (SGLang), 8000 (vLLM), 8080 (`llama.cpp`), 11434 (Ollama, not tested), 18095 and 8095 (our own `llama.cpp` build), and 1234 (LM Studio, not tested). The first that answers is taken. Even without stored files, `kvdeckd` transparently provides Two-Plane Prefix-Lock, `.kvcore/` Souls, `RetconShear (B10)`, `CrossCheck (B4/B9)`, progressive-disclosure MCP Tool Experts (zero `T0` bloat), `<think>` loop rescue, and blind `/check` red-teaming.

### 1. Run the 3-Second Boot Canary (Sensor #1)

```bash
kvdeck canary --backend auto
```

Add `--json` for structured CI output, `--allow-offline` to warn instead of fail when no server is running, or `--allow-remote` when pointing at a non-LAN URL.

### 2. Launch `kvdeck pi` or Fast Interactive `kvdeck chat`

```bash
# Attach pi-coding-agent through kvdeckd with auto backend discovery (needs `pi` installed; works with text):
kvdeck pi --workspace . --backend auto --soul strict_systems_engineer

# Or launch the native inline KVDeckTUI (< 80 ms boot, zero torch):
kvdeck chat --workspace . --backend auto --soul strict_systems_engineer
```

If you also run a second small model for `/check` and loop rescue (a **sidecar**), add `--sidecar http://127.0.0.1:18820`.

*Preview any launch plan without spawning a session by appending `--dry-run --json`.*

Each question goes out with the questions and answers before it. If they no longer fit, the oldest leave, and both you and the model are told. A new start begins a new conversation; `kvdeck chat -c` goes on with the last one, and `/talks` shows all of this folder.

**One question, for a script.** `kvdeck chat -p "Repair the failing test"` answers and ends. Standard output has the answer alone, standard error the steps; `--mode json` prints one event in each line. The exit code is 0 with an answer, 1 without one, 2 if nothing could be asked, 130 after Ctrl+C. Files are changed and commands run without a question, by the coding agent that Studio has:

- **What may run:** `--no-tools`, `--tools read` or `--exclude-tools bash,write,edit`. The names are `read` (also lists and searches), `write`, `edit` and `bash`. It holds whatever the model tries, and the model is told.
- **AGENTS.md and CLAUDE.md** of the project and of the folders above it go along whole; `--no-context-files` leaves them out. Files that you hide stay hidden, also from commands.
- **Undo:** Studio opened on the same project shows the conversation and can take back what it changed. If Studio was open at the time, only Git can.
- **`-c -p`** goes on with the last conversation of the terminal. So does the window with `-c`.
- **The older agent of the terminal** still answers where only it can, here and in the window: with a cloud service, `--watch-mode`, `--rules-dir`, `--core`, another `--soul`, `--oracle-model`, `--sidecar`, `--session`, `--no-agent-loop`, `--vram-budget`, `--expose-kv-tools`, with tools of your own (`mcp.json`, `.kv_os/extensions`), and if talks are kept in the project; in the window also with commands or skills of your own in `.kv_os`. `KVDECK_CHAT_AGENT=old` chooses it always.

**The window has the same coding agent.** `kvdeck chat` without a question opens it. Conversations, files and Undo are those of the page. `KVDECK_CHAT_AGENT=old kvdeck chat` opens the window with the agent from before.

- `/diff` shows what the last answer changed, `/diff all` everything since you last kept it with `/keep` or on the page, also from other conversations, `/diff FILE` one file whole. `/undo` takes back a whole answer, `/redo` brings it back. If you write “take your change back” instead, the agent does the same with its last change, and `/undo` right after that brings it back.
- `/talks` shows the conversations of the project and `/talks 2` goes on with one. Its files are loaded with it, as on the page. `/new` begins one, and what is loaded stays loaded. `-c` goes on with the last one of the terminal.
- `/model` shows the models on this computer and those of your own list, `/model 2` changes to one. A model that is off is loaded after one question that says what is unloaded for it; a server that KVDeck did not start, you end yourself.
- If the program is killed in the middle of an answer, `-c` finds the question and what was done. `/undo` takes it back, unless the page or another window was open on this project before: only the first one keeps the steps for Undo.
- What you delete or go back on in the page is gone here too, from your next question or list on.
- What a command prints stands on the screen while it runs. Before an answer you read which file the model reads first.
- Commands of your own in `.kvdeck/prompts/NAME.md` are `/NAME`, and `/skill:NAME` takes a skill from `.kvdeck/skills` or `.agents/skills`.
- A conversation from before goes on with the agent that held it: `-c`, if it was the last one, or `KVDECK_CHAT_AGENT=old kvdeck chat` and `/talks`.
- `/tree` shows the questions of the conversation with their numbers. `/fork 2` goes on in a copy of its first two, and the conversation before stays as it was. `/rewind` takes the last question and its answer out, `/rewind 2` all behind the second; what an answer has changed in the project stays, and `/undo` brings the questions back. `/notes` shows what the agent has noted.
- `/yoink FILE` puts a loaded file away and `/back FILE` loads it again. `/files join`, or `/bus join` as in the older window, shows how loaded files are joined, `/status` which model answers, `/check` runs the checks of the project, `/canary` looks at the model server.
- Not there: souls and memory cores (`/soul`, `/core`, `/wrap`) and tools of MCP servers (`/mcp`). `/compact` and `/reload` are not needed; each says why. With a cloud service, tools of your own or one of the options above the older window opens by itself.

**Where conversations are kept.** In `~/.local/state/kvlink/chat` (or `KVLINK_STATE_DIR`), which only you can open, and not in the project: there a model would find them with a plain `grep`. A project that you rename keeps them, a copy of it does not have them. (By the empty folder `.kvdeck` in the project KVDeck knows it again; Git does not see empty folders.)

- **Older versions kept them in the project**, in `.kv_os` and `.kvcore`. Those files stay as they are; `-c` and `/talks` find them, and going on with one writes a copy. KVDeck's own search leaves these folders out, but an ordinary shell command that a model runs can read them. `/talks move` ends that: it copies them to your home folder, compares, and takes the old ones out. What is in Git, of another user or behind a link stays there, without a copy, and so do your own files.
- **`-c` takes the one with the newest entry**, whatever the date of the file. If another is about as new, one line names it. One that may be another person's (it is in Git, or of another user) or another folder's is not sent to the model: the line says how to go on with it. Then a copy goes on in your own place, and the other person's file stays as it is.
- **To keep them in the project**, set `KVDECK_TALKS=project` or write `{"talks": "project"}` into `~/.config/kvdeck/settings.json` (the usual is `home`). KVDeck does so by itself, and says it once, where your home folder cannot be written to, and in a container with a mounted project, when the state folder lies in the container's own layer and the project does not.

A question may take as many rounds of tools as it needs. If the same calls keep bringing the same results, the agent is told, and a line under the answer says so. Esc or Ctrl-C stops it at any time.

**Commands of the older window** (`KVDECK_CHAT_AGENT=old`, and where it opens by itself). Those of the usual one are above and in `/help`:

| Command | Action |
| :--- | :--- |
| `/help` | Show interactive command reference |
| `/soul [preset]` | Inspect or switch `.kvcore/` Soul preset |
| `/core` | Inspect active `.kvcore/` bundle status |
| `/wrap` | Trigger conservative context compaction wrap |
| `/check [path]` | Run blind clean-room config/diff red-team check via sidecar |
| `/canary` | Re-run Sensor #1 backend & policy health canary |
| `/mcp` | Inspect progressive-disclosure MCP Tool Experts & `T0` token savings |
| `/new` | Begin a new conversation; loaded files stay |
| `/talks [move]` | Show the conversations of this folder, or move old ones out of the project |
| `/tree` | View ASCII session branch tree |
| `/think` | Toggle collapsed/expanded `<think>` reasoning blocks |
| `/bus join [mode]` | Show or set how loaded files are joined in this workspace (`auto`, `decay_blend`, `jepa_gdn_ortho_sym_norm`) |
| `/reload` | Hot-reload workspace `.kv_os/extensions/*.py` |
| `/quit` | Exit session cleanly |

*(Use `--show-think` to expand reasoning blocks by default, `--no-tui` to disable ANSI chrome, or `--no-session` for ephemeral runs.)*

### 3. Manage Modular Seam Packs (`SKILL.md` + `mcp.json`, Zero Glue)

Drop any `SKILL.md` and/or `mcp.json` folder into `.kv_os/packs/<name>/` (or `~/.kv_os/packs/<name>/`) and inspect or audit packs without writing Python glue:

```bash
kvdeck pack list
kvdeck pack doctor
kvdeck pack enable <pack_name>
kvdeck pack disable <pack_name>
```

### 4. Launch Chimera Chat Web Studio (Zero Audio GPU Required)

```bash
# for llama.cpp, Ollama or vLLM; leave both flags out for Helios / Flare on :8010
kvlink-studio --adapter openai --backend http://127.0.0.1:8080
```

Use the installed commands (`kvlink-studio`, `kvdeck`) or `python -P -m ...`. Without `-P`, Python also loads modules from the folder you stand in, so a project from somewhere else could run its own code.

Open `http://127.0.0.1:8770` for the chat-first Studio UI with:
* Live `.kvcore/` Soul & Episodic Memory Sidebar + 60-Second Setup Wizard (`POST /api/studio/wizard/compile_kvcore`)
* 3-Stage Batched JSON Sidecars (`GET/POST /api/studio/sidecars/config`, `POST /api/studio/sidecars/run`) ready for `Igor` (`:18820`)
* Swipe-Anchored Committed State Snapshots (`POST /api/studio/snapshots/{commit,rollback,lock}`)
* Header `LCARSWatchdog` pill (`GET /api/studio/watchdog/status`) & SHY Sleep Consolidation (`POST /api/studio/memory/sleep_consolidate`)

---

## Tier 1 — Automatic Upgrade on `hyperflare-inference` + `.kvb` Bricks

Start your local `flare` server on `:18091` (the first port probed by `--backend auto`) and run the same `kvdeck chat` command:

```bash
kvdeck chat --workspace . --backend auto --tier kv_native --sidecar http://127.0.0.1:18820
```

`backend_discovery.py` automatically detects `flare_kvb` capabilities (`has_kvb`, `supports_lightning_5m`) and upgrades `kvdeck chat` from Tier 0 to persistent `.kvb` bricks, `RetconShear (B10)` tombstones, and `Lightning-5M` without changing your workspace config.

**`kvdeck pi` stays on text, with every server.** Pi keeps the files it reads in its own conversation, and KVDeck adds its notices, checks and `/beam-back`. Stored files are joined in KVDeck Studio and `kvdeck chat`. The line at the bottom of Pi says `TEXT` and how many files KVDeck watches.

Useful `kvdeckd` introspection endpoints (default `127.0.0.1:18740` when launched via `kvdeck pi`):
* `GET /health` and `GET /v1/kvdeck/status`
* `GET /v1/kvdeck/canary` and `GET /v1/kvdeck/mcp/experts`
* `POST /v1/kvdeck/mcp/discover`, `POST /v1/kvdeck/loop_check`, `POST /v1/kvdeck/check`

---

## Tier 2 — Direct Neural Audio Duplex (`PlatoEar` + `Duplex-JEPA v5` + `SteerSpeech`)

When you have a Blackwell / RTX GPU running `flare-h7-chimera-audio` (`:18091`) and public HF Collection #3 organ checkpoints, launch the 20 ms WebSocket Direct Neural Audio bridge alongside Studio (`:8770`):

```bash
# 100% CPU smoke test first (verifies wiring and prints JSON):
python -P -m kvlink.chimera.launch_chimera_studio --dry-run

# Live 20 ms Direct Neural Audio duplex server (:8780):
python -P -m kvlink.chimera.launch_chimera_studio \
  --host 127.0.0.1 \
  --port 8780 \
  --flare-url http://127.0.0.1:18091 \
  --studio-url http://127.0.0.1:8770 \
  --ear-bridge-version v5 \
  --mouth-mode moss_realtime \
  --max-tokens 262144
```

* Audio-free text models stay bit-exact (`0.00000000` Text KL) via `PlatoEar` boundary grafting.
* Tune live `SteerSpeech` emotion dials safely through `GET/POST /api/studio/chimera/lora` (`alpha=0.0` exact identity bypass).
* Keep `--audit-dir .qwen-audit/chimera_direct_audio` local and unpublished.
