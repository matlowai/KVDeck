# KVDeck Studio Companion Knowledge Base (`studio_help_kb.md`)

> Canonical Primer: `canon:docs_md:v1` · Read-Only `.kvb3` Pin Target (`0 B` SSD wear, `<50 ms` mount contract) · Updated `2026-12-10`

---

## 1. Quick Start & Standing Orders

KVDeck Studio (formerly KVLink Studio; internal package `kvlink`) is a 3-pane local-first virtual-memory workbench for modular KV-Cache Bricks (`T0–T4`), live mid-bus edits, Layer-1 security guardrails, and dual WebMCP/MCP agent orchestration.

- **Hard `64k` (`65,536`) Thinking Output Floor:** Every thinking/reasoning inference request and live adapter hot-swap enforces `max_tokens >= 65536`. A smaller number is raised to it. If the model itself has less room than that, KVDeck uses the room there is.
- **How Long Undo Keeps Text:** The last 80 steps and their old texts lie in `~/.local/state/kvlink`, in at most 1% of the free disk space, also after KVDeck is closed. "Kept by Undo" lists every text that Undo took away; you can delete them there. "Forget", under `⋯` beside a loaded or taken-out file, removes a file from the deck, the model server and Undo, and removes notes about it from all conversations, but not recorded turns or answers that quote it. It needs a second press and cannot be taken back. In `kvdeck chat` it is `/forget FILE`. If another KVDeck of yours still has the file, or files that were stored behind it, it says so: forget it there too, or end that chat.
- **Localhost Security Boundary:** Studio validates `Host`, rejects non-localhost `Origin`, enforces per-boot `X-Studio-Human-Token` on privileged writes, locks `SHELL_CSP` to `connect-src 'self'` (allowing local `media-src 'self' blob: data:` and `worker-src 'self' blob:`), and isolates external/iframe skins under `sandbox="allow-scripts"`.
- **Human-Press-Only Weight Installs (`SNAP-R301`):** Hardware Quick-Setup probes local GPUs/RAM and loopback ports (`:8010`, `:18095`, `:8095`, `:8080`, `:11434`, `:1234`) and generates transparent `sha256`-verified install proposals. Studio **never** auto-downloads weights and **never** lets agents or voice trigger model installs.

---

## 2. Keyboard Shortcuts & Accessibility (WCAG 2.2 AA / AAA)

KVDeck Studio supports full keyboard navigation, screen readers (Orca, NVDA, JAWS, VoiceOver), and motor/vision accommodations:

- **`Ctrl+K` / `Cmd+K`**: Open Command Palette (actions, themes, skins, lenses, snapshots, files). `Esc` closes and restores focus.
- **`Alt+D`**: **Describe Current View** — announces a concise canonical summary of active theme, skin, backend status, mounted KV bricks, token budget, and editor state.
- **`Alt+Shift+S`**: **Toggle Screen-Reader Pass-Through** — immediately mutes browser SpeechSynthesis so Orca/NVDA/JAWS has exclusive speech priority.
- **`Alt+V`**: **Push-to-Talk Voice Draft** — half-duplex dictation into the editable chat composer (mic OFF by default, never auto-sends, voice is NEVER auth/confirmation/authority).
- **`Ctrl+S` / `Cmd+S`**: Save active file and trigger live Hot `T2` GPU KV patch.
- **Arrow Keys / `Home` / `End`**: Navigate Left Rail tabs, Workbench tabs, File Tree (`role="treeitem"`), and Flight Recorder timeline sliders.
- **Accessibility Settings Drawer (`♿` topbar button)**:
  - **Themes:** `sage-light`, `evergreen-dark`, `midnight`, `archmage-dark`, `manila`, plus **`hc-dark` (≥7:1 AAA)** and **`hc-light` (≥7:1 AAA)**.
  - **Colorblind Tier Shapes:** Adds distinct symbols (`T0 ◆ · T1 ■ · T2 ▲ · T3 ● · T4 ◇`) alongside tier colors (WCAG 1.4.1).
  - **Text Scale & Fonts:** `100%–150%` scale, Atkinson Hyperlegible, OpenDyslexic, `44×44px` large targets, Reduced Motion, `Enter` vs `Ctrl+Enter` send, and 1-click **Accessible Table / Outline View Twin** for Graph Explorer & KV Inspector.

---

## 3. Enabling Native Browser WebMCP (`chrome://flags/#enable-webmcp-testing`)

KVDeck Studio mirrors its unified tool table directly onto the browser's native **`document.modelContext ?? navigator.modelContext`** API whenever available in a secure context (`https://` or `http://127.0.0.1` / `localhost`).

### Step-by-Step Chrome / Chromium Setup
1. Open **`chrome://flags/#enable-webmcp-testing`** in Chrome or Chromium (`v136+` / Chromium Canary / Playwright Chromium 1234+).
2. Set **WebMCP for testing** (`#enable-webmcp-testing`) to **Enabled**.
3. Click **Relaunch** to restart the browser.
4. Open KVDeck Studio on loopback **`http://127.0.0.1:8770/`** (loopback qualifies as a `window.isSecureContext === true` origin).
5. Open the Left Rail **MCP** tab — the **WebMCP Status Pill** will display **`● Native WebMCP Active`** with the exact mirrored tool count.

### Fallback & External MCP Clients
- When the Chrome flag is off, Studio stays 100% functional via its built-in **Local Bridge Mode** and offers the same tools to agents outside the browser: Claude Code, Codex, agy or Pi use the open Studio through **`kvdeck mcp`**, for example `claude mcp add --scope user kvdeck -- kvdeck mcp`. It can ask the local model, read, search, load files and start helpers by itself. Such an agent has its own conversation, does not see hidden files, and lets go only of files that it loaded itself. Before it writes a file, runs a command, uses one of your accounts or touches your conversations, it asks you: the question stands on the page with **No**, **Yes for this session** and **Yes**.
- **What an agent may do** is chosen beside its name above the box, or in Settings, **Your agents**: "Asks me" (as it comes), "Yes for this session", "Acts as me, only this session", or "Acts as me, also its new sessions". An agent that acts as you may do everything that you may do on the page, without a question, also what cannot be undone, such as what a command sends away. The texts of your keys, also those in `.env`, are left out of what it gets; a password of fewer than eight letters is not noticed, nor a PIN of fewer than six digits. When it reads a file with a copy of such a line, the key goes only if the setting is called a key, a password or the like, or if it looks like one. If this hiding is switched off for the project, Settings, **Your agents** says so. **Take back** ends it at once, with everything that still runs on it. "Only this session" also holds when you open that session again; while it is closed, Settings lists it with Take back. With "also its new sessions" every session of this agent that you start in the folder of this project has the right, now and later, and Take back ends it for all of them, also in Settings when none is connected. A project folder that you move or copy asks again. A session that another agent has started still asks you, if KVDeck can see that; it cannot always see it. Helpers that KVDeck runs for an agent do not get its right; helpers inside the agent's own session cannot be told apart from it. Only you can make the choice, on the page. A list of rights that somebody writes into KVDeck's folder counts for nothing there. The record names the agent and the session for each thing it does. If you put your home folder back from a backup, a right that you have taken back since then is there again: look at Settings, **Your agents**.
- **Your yes is for what the question shows.** If the file, the conversation or the list of files has changed before you press Yes, nothing is done, a line on the page says so, and the agent may ask again. What an agent deletes, renames, opens or undoes stands in the list of steps with its name, and **Undo** brings it back, also a deleted conversation. A conversation that an agent has deleted stays on this computer, also when Undo knows of it no more: Settings, **Your agents** lists it with its first question, the number of answers and the time, with **Bring back** and **Delete for good**. The second asks once more, "Really delete?", because KVDeck cannot bring the conversation back after that. Its text stays in KVDeck's log on this computer, `session_tree_*.jsonl` in the state folder, as after your own Delete. Several changes that an agent asks for in one file can be allowed one after the other.
- **Helpers of an agent** ask the agent first, and it can say yes only to what it may do itself. Everything else comes to you. **Yes for this run** on such a question holds until the helper is done, for commands or for writing; what sends your work away, touches hidden files or runs by itself later is asked about all the same, as far as KVDeck can see it. A line above the box shows this yes, with **Ask again**.
- **Commands of KVDeck's own coding agent** run without a question, as it comes. **Undo** takes back what they did to the files of the project. You are still asked, with the reason, before a command whose words show that it sends something away, touches hidden files, deletes or writes outside of the project (temporary folders are free), takes the rights of the administrator (`sudo`), installs for the whole computer, ends programs that it did not start, throws away what only Git still has (`git stash drop`), or empties a folder named by a variable that may be empty. If you want to see each command first, set Settings, **Commands of the coding agent** to `ask`; then only commands that just look, such as `ls` or `git status`, run by themselves. Only you can change this. The same commands are asked about after "Yes for this session". When a search (`grep -r`, `rg`, `git grep`) finds something in a hidden file, its lines are left out and the agent is told how many; of any other output that holds text of a hidden file you are asked whether the model may read it. `kvdeck chat` in the terminal does the same with outputs, and a yes there holds for that conversation. With `ask` it also asks before each command; with `auto` it runs all commands, without the other questions. Where nobody can answer (`kvdeck chat -p`), such an output is held back, and with `ask` such a command does not run.
- **What KVDeck can see of a command, and what not.** It reads the words of the command: `git push`, `rclone copy photos drive:`, `rm notes.md` or `cd docs && rm diary.md` say what they do, and are asked about also after "Yes for this session" or "Yes for this run". So is a command that names the folder where KVDeck keeps its own things, or KVDeck's own address. It does not look into scripts, `make` or `npm run`. A program that an agent writes and starts runs with your account and can do what you can on this computer: send files away, delete a hidden file, start something that runs later, or even press the buttons of KVDeck's page, without a question. After a command, KVDeck looks for lines of hidden files in what it printed and leaves such output out, and from the files that hold keys the keys and the other lines one by one; short lines, parts of a line and changed text are not noticed. The list of steps says what Undo cannot bring back. If that is too little for a project, stay with "Asks me" and read each command.
- **When an agent has left**, the files it loaded stay loaded. A line says so, with **Unload** and **Keep**.
- **What a command of an agent left running**, such as a server that it started with `&`, is named in a line when the run is over, and at once after Stop, with the button **End it**, as for the terminals of agents. The button ends the program with all that it has started; KVDeck does not do that by itself. A program that has made itself independent (`setsid`) is not seen, and on macOS KVDeck cannot see any of them. `kvdeck chat` says it in one line, with the command that ends the program.
- **Older entry:** `python3 -P -m kvlink.studio.mcp_bridge` has a kernel of its own. `kvlink-kb-mcp` is read-only by default; workspace mutations require opt-in `kvlink-workspace-mcp`, honor Layer-1 Guardrails, support `if_revision`, `propose`, and `dry_run`, and enforce `Idempotency-Key` deduplication.

---

## 4. Settings & Provenance Reference

**What models get to see (Settings, General):** four switches, for this project or for all: hide files with passwords from models (on at first), hide passwords and keys from your other agents (on), leave files that Git ignores out of the lists and searches of models (off), list every kind of text file for models (off). In the terminal: `/settings`. Only the person turns them.

| Control | Range / Values | Provenance & Enforcement |
| :--- | :--- | :--- |
| `max_tokens` (Thinking Models) | `>= 65536` (`64k` hard floor) | Clamped server-side in `StudioKernel` & `adapters.py` |
| `dpo_scale` | `0.00 – 0.60` (default `0.35`) | Gate-1 base-KV isolated query adapter (`baked core` or `live`) |
| `loop_detector_profile` | `auto`, `pooled_multilang`, `python`, `js-ts`, `rust`, `v1` | `5.25 KiB` per-language over-thinking sensor (`<50 µs` swap) |
| `loop_breaker_mode` | `off`, `monitor`, `nudge` | Human-only `POST /api/studio/loop-breaker` |
| `compose_mode` (How loaded files are joined) | `auto` (default), `decay_blend`, `jepa_gdn_ortho_sym_norm` | Kept per workspace, also for `kvdeck chat`; a request with its own mode wins |
| `after_edit` (Questions right after a change) | `some` (default), `text`, `note`, `off` | Kept per workspace, for Studio's chat, the coding agent and `kvdeck chat`. When a loaded file changes, the files stored after it still remember its old lines until a quiet moment. `some`: a question that comes before that gets them as plain text, as long as KVDeck expects the model server to read it in a second at most. That is the reading for this one question; with several questions at once it can take longer. If they are too many, only those go that still have a removed line themselves, if they alone are quick enough, and the others as they are stored; about these the answer may mix up old and new lines. `text`: all of them or none. `note`: the same as `text`, but above that a few lines in front of the changed file say which other files still have the old lines (not in `kvdeck chat`). `off`: they always go along as they are stored, so nothing is waited for, and old and new lines are mixed up more often. The answer says what went along, also to an agent that asks with the tool `ask` |
| `second_reader` (Second reader) | `off` (default), `on` | Kept per workspace, for Studio's chat. When the model goes round in circles over loaded files, the same question is asked again with the files as plain text, and the answer that is ready first is shown |
| `compile_on_save` (Get saved files ready at once) | `off` (default), `on`, `all` | Kept per workspace. A loaded file that is saved outside KVDeck, by an editor, a formatter or Git, is noticed at once. `on`: it is compiled right away, in Studio and in `kvdeck chat`. `all`: a second later the files stored after it, which still remember its old lines, are stored again too, one after the other, so that the next question finds everything ready; a file that Git takes away or brings back leaves or comes back then as well. A file that is still being written waits until the program closes it. Nothing happens while a question is answered, while more than three requests run on the model server, or when the card has no room. Work that no question has used takes at most about a tenth of the time. Linux only, and only for changes made on this computer: on macOS, Windows and network folders changed from another computer the next question reads the files, as with `off` |
| `first_place` (Choose the right place by itself) | `on` (default), `off` | Kept per workspace, for the page at `/v2/`. Before a request the model that answers there says in one word whether it is work in the project's folder or something to answer. For work the page changes to Engineering with the coding agent and shows the files beside the conversation, and one click leads back. The model sees only what you typed now and just before, and which kinds of files the folder has. Your own choice in a conversation stays; with a connected cloud model, in an incognito chat or with tools switched off nothing changes by itself. The agent has the same rights as when you press its button. A model that is too slow twice in a row is not asked again until Studio restarts. Ollama and unknown servers are asked only before the first request of a conversation, because they would have to read a long conversation anew afterwards. Agents can ask the same with the tool `which_place` |
| `load_found_files` (Load the files a question needs) | `off` (default), `100k`, `200k`, `all` | Kept per workspace, for Studio's chat and the coding agent with stored files. At the first question of a conversation the search loads what it finds, best first: up to 100,000 or 200,000 tokens, or `all` that the server has room for. The model is told the names of found files without room. Files that you loaded stay, and Undo takes it back. The coding agent keeps the loaded files as long as the server has room for them; until December 25 it put some of them aside before it began |
| `second_try` (Second try when tests fail) | `off` (default), `on` | Kept per workspace, for Studio's coding agent. If the last test command of a run failed after the agent's edits, they are set aside, the agent tries once more, the same command runs again and the better result stays. Files that you changed in the meantime are never set back. Only commands run that already ran, and you are asked for them as always. No second try if an edit needed your yes |
| `kvlink-studio-a11y` | `localStorage` JSON | Pre-paint boot + `MessageChannel` sync to sandboxed iframes |
| `kvlink-studio-voice` | `localStorage` JSON | Mic OFF by default; zero silent cloud fallback |

---

## 5. The 7 Thought Arcs of KVDeck Studio

1. **Virtual-Memory Attention Bus (`T0–T4`):** Treat context as addressable, immutable-or-hot GPU KV pages (`T0` anchor, `T1` cached bricks, `T2` live-editable hot slot, `T3` ephemeral outputs, `T4` paged RAM/NVMe vault).
2. **Mid-Bus Hot-Swap & Zero-Recompute RoPE Shift:** Editing a file in the middle of the bus re-extracts ONLY the dirty slot (`FRONT 0ms` untouched, `BACK 0ms` RoPE-shifted in place).
3. **Over-Thinking Detection & Anti-Spiral DPO:** Lightweight `5.25 KiB` loop sensors + Gate-1 DPO scale detect reasoning spirals early while sparing healthy high-confidence derivations.
4. **SIGKV Mid-Decode Sterile Cockpit:** Inspect live decoding agents, honor `<think>` Sterile Cockpit locks, and inject verified mid-decode patches cleanly without corrupting shared prefix pages.
5. **Layer-1 Guardrails & Two-View Noninterference:** Denied or spoiler-locked paths never enter agent SQLite indexes, file listings, or graphs (uniform 404 eliminates existence oracles).
6. **Inclusive Accessibility & Blind-Friendly Voice:** WCAG 2.2 AA/AAA contrast, keyboard-first semantics, `Alt+D` view narration, `Alt+Shift+S` screen-reader pass-through, earcons, and smart `<think>` speech filtering.
7. **Unified Dual WebMCP + MCP Companion Bridge:** One canonical schema-checked tool table mirrored across native browser `modelContext`, local Studio skins, and split-authority MCP (`kb` read-only + opt-in `workspace`).
8. **Files Keep Their Line Ends:** Studio and the terminal program change only the lines that were changed. Windows line ends, a byte order mark and bytes that are not UTF-8 stay as they were in all other lines.

---

## 6. 7-Layer Scoped Instruction Stack

When assisting inside KVDeck Studio, agents compose context in strict precedence order:
1. **L1 Global Standing Orders** (`>= 65,536` output floor, zero silent fallbacks, local privacy).
2. **L2 Kernel Guardrails Floor** (`deny`/`ro`/`confirm_write` rules, uniform 404 noninterference).
3. **L3 Active Workspace Lens** (ordered entities, horizon rank, graph neighborhoods).
4. **L4 Active Skin Contract** (`code_ide`, `chronicler`, `graph_explorer`, namespace isolation).
5. **L5 Mounted Brick Provenance** (`T0` static anchor + `T1`/`T2` content hashes & revisions).
6. **L6 Companion KB (`canon:docs_md:v1`)** (grounded Studio docs, shortcuts, WebMCP setup).
7. **L7 Touch-Following Focus Context** (currently focused file, cursor selection, active tab).

## Interactive Studio Tutorials, Watch-Me Yellow Orb, Glow Beacons & Built-In Helper Agent

- Launch via **🎓 Tutorials** in the top bar, **🐧 Start Penguin Demo Tutorial** / **🤖 Ask Studio Helper** on the welcome card, or **Ctrl+K → Open Interactive Penguin Studio Tutorials / Ask Studio Helper Agent**.
- **Two Modes on Every Track (`▶ Watch Me` & `🖱 Interactive`, Switchable Anytime):**
  - **▶ Watch Me (Auto-Play Chill Path):** Hit **▶ Watch Me** (or **▶ Auto / ⏸ Auto** in the Coach Box) to sit back while the glowing yellow orb glides across Studio, visibly types prompts, clicks real buttons, and runs live GPU inference alongside baked `48 kHz` MiniMax-H3 `CSTR VCTK p302` (CC BY 4.0) voice narration — with dedicated **▶ Voice / ⏸ Voice** play/pause, **🔊/🔇** mute, a launch-time audio toggle inside the Tutorial Picker, CLI flags (`--tutorial-audio` / `--no-tutorial-audio` / `--mute-tutorial-audio`), and URL query flags (`?audio=off` / `?tutorial_audio=0`).
  - **🖱 Interactive (Follow the Yellow Orb):** Follow the glowing directional arrow and yellow orb yourself (`Next →` stays locked until you complete the highlighted action, with an accessible `Skip` override). The yellow orb automatically fades away the moment your cursor gets close so the real button underneath is completely unobstructed, and clicking the real UI widget (`Send ↵`, Slot #4 hot-swap card, `✕` evict, `Swarm`, `Arena`, `p_loop`, `⚔ Coding A/B`, `♿`, `SR Pass`, `MCP`, or Helper chip) flashes emerald and auto-advances automatically.
- **5 Interactive Penguin Cinema Tracks (Live Inference + Multi-Widget Glow):** (1) Mini-Tetris ↔ Mini-Snake Whole-Codebase Swap, (2) Store Policy Hot-Swap (`SPRING20 → FLASH50 → None`), (3) Flagship 8-Agent Blast Radius & 3-Issue Paging + W0, (4) Live SIGKV Hot-Swap (`A3_new_notice_sig`) & `⚔ Coding A/B`, and (5) Accessibility, Local Voice, Companion KB & Helper Agent.
- **Built-In Browser-Agnostic Helper Agent (`🤖 Ask Helper`):** Works in EVERY browser even when Chrome's native WebMCP flag is disabled — explains concepts using your live hot LLM + Companion KB (`docs_kb`), makes multiple Studio widgets glow with numbered callout pills, navigates tabs/rails/popovers, and stages Penguin demo scenes cleanly (strictly allowlisted UI actions, zero disk writes).
- **Zero-Risk Session Restore:** Tutorials stage ephemeral bricks strictly in memory (`0` workspace files written), auto-snapshot your active bricks/thread/tab/mode, and finish with the Recovery Hub (**Try It Yourself (Interactive Mode)** after Watch Me, **Return to Prior State**, **Try Another Tutorial**, **Load a Project**, or **Start Fresh Session**).
- **Shortcuts:** `Alt+ArrowRight` (next/skip step), `Alt+ArrowLeft` (previous step), `Esc` (pause & open recovery hub).

## KV-OS v3 Coding Agent, `[KV-OS | Legacy]` A/B & Live Hot-Swap Laws

- **Memory Mode Toggle:** Flip `[KV-OS | Legacy]` in the composer bar to compare composable KV bricks + W0 + AST slicing + Semantic Channel 3 against append-only linear history on the same model and hard `64k` (`65,536`) output floor.
- **⚔ Coding A/B Workbench:** Compare KV-OS (Left) against real `pi --mode rpc` or Legacy Linear (Right) across two project directories (with 1-click Dir A → sandbox Dir B cloning and paired JSON export).
- **Locked 3-Regime Hot-Swap Router (`route_hotswap_regime`):** Unread/cosmetic → `SILENT_SWAP`; read + shallow (`<1500t`, `<64k`) → `CANCEL_RESTART`; read + deep → declarative `A3_new_notice_sig` with verbatim AST `new_signature=`; final answer open → `DEFER_STERILE_COCKPIT`.
- **Law #15 & Channel 2 `flag_only`:** Never bake volatile v1 symbols from mutable files into immutable `t0_anchor`; keep `KernelChannel2Board.render_canonical(flag_only=True)` so unverified draft shapes never leak to peers.
- **Compose Mode Guard:** Unstripped primer-conditioned `[b0, f1]` (`len <= 2`) defaults to `naive_last`; `decay_blend` activates for `>= 3` bricks or reloaded `STRIPPED` bricks.
