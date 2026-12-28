# KVDeck Studio

A page on your own computer: the files of the project, an editor, a chat, and a coding agent. You see which files are loaded, and you can load, take out, cut and forget them.

```bash
# Flare on its usual port 8010
kvlink-studio --workspace .

# another address
kvlink-studio --backend http://127.0.0.1:8000 --workspace .
```

Studio asks the server whether it can store files. If it cannot, files go along as text, and one line in the terminal says so. Studio is then at `http://127.0.0.1:8770`, the newer page at `http://127.0.0.1:8770/v2/`. It runs without a model server too, but then nobody answers.

Engines and what works with them: [ENGINES.md](ENGINES.md).

## What the model can see and do

**Hidden files and commands.** Files that you hide, and common files with passwords and keys, are kept away from the model's file tools and searches. Of what a command prints, a search loses the lines of hidden files, `git diff` and `git log -p` lose their changes, and for other output with their text you are asked; text that a program has changed, and short lines, are not noticed. The two A/B coding lanes run commands without asking, and lane A works in your real folder, so a command there can still print a hidden file or change the rules in `.kvstudio/guardrails.json`. Use a copy of the project if it holds secrets. `kvdeck chat` and `kvdeckd` follow your own rules, locks, tags and cuts too. Where you have set nothing they hide less than Studio, only files with keys or passwords, and a file that you name yourself (`/mount FILE`) is loaded and can be edited in that chat, unless a deny rule of yours forbids it or it is one like `.env`, `*.pem` or `*.key`. If something is cut out of `AGENTS.md`, start a new chat. Pi reads files with tools of its own, which do not know your rules.

The coding agent writes in the whole project and runs its commands without asking, and **Undo** takes back what it did to the files of the project. You are asked where it matters: before a command whose words show that it sends something away, touches hidden files, deletes or writes outside of the project, takes the rights of the administrator, installs for the whole computer or ends other programs, and before it writes a file that starts by itself later, such as a git hook. KVDeck reads the words of a command and does not look into scripts. If you want to see each command first, set Settings, **Commands of the coding agent** to `ask`. One yes can then cover the commands of a run, but what matters is asked about all the same.

A [walkthrough with two coding agents](STUDIO_PILOT.md) shows the page at work on a small game.

## What stays on your disk

Everything lies in `~/.local/state/kvlink` (or where `KVLINK_STATE_DIR` points), for your own user only. Of its own things Studio puts only one into your project: your rules for files (`.kvstudio/guardrails.json`), once you have made some. Commit that file or not, as you like.

- **Undo.** The last 80 steps, the last 80 on what is loaded, and the old texts that belong to them, in at most 1% of the free space, also after you close KVDeck. Runs of the agent are kept whole.
- **"Kept by Undo".** Every text that Undo took away or wrote over, until you delete it there. The list has a button that empties it.
- **Recorded turns.** The text of each file that was loaded when a question was asked. In a git project a copy goes into the project's own `.git` folder, outside any commit.
- **A question that is being answered.** What was asked, written and done so far, in a file of its own until the answer is there. If KVDeck is killed or the computer goes off, the next start puts it into the conversation, or another KVDeck that is open on the project does. The file goes when the answer is stored.
- **Links and lenses.** Which files belong together, orders that you set by hand, and what was loaded in which lens. If you rename the project folder, KVDeck finds them again, and with them conversations, Undo, passages that you cut out and settings. A copy of the folder, or a folder that was moved to another disk, is a new project: it begins without your cuts too. Lenses in `.kvstudio/lenses/` of the project are read too, whenever one has changed.
- **Stored beginnings.** The start of each stored file's front, until the files are stored again.

**Forget** takes a file out for good: from the deck, the model server, the stored beginnings, the undo steps and the texts that Undo kept under this file's name. It says what it could not remove. You find it under `⋯` beside a loaded file, and beside one that you have taken out. The button wants a second press, because this cannot be taken back. In `kvdeck chat` type `/forget FILE`; bookmarks of that chat let go of the file too. Only you can do this, not an agent. The project can be open in more than one KVDeck on this computer, for example on the page and in `kvdeck chat`. What you forget in one leaves the others too, without a question and with one line there: from what is loaded, from Undo, and from the model server. A page does that as soon as it hears of it (on Linux at once, elsewhere with its next question), the older agent of `kvdeck chat` with its next question or command or when it ends, and Pi with its next question and without a line. If you forgot only a part of a file, only that part leaves the others: the rest stays loaded there, and their Undo keeps the whole file. If you have renamed a file and there is a new one under the old name, the new one stays. Undo can then still have texts of the first one under the old name; Forget says so. A line in the notices says it for renamed files that you forgot with an older version. A list of forgotten files that came with the project through Git deletes nothing, but older lists do not load these files. That also holds for your own list if you keep talks in the project (`KVDECK_TALKS=project`) and they are in Git: Forget says so, and you forget the file in each KVDeck. An answer that is being written at that moment may still have it. A page that is closed does it at its next start; until then Undo on the disk may hold an old text of the file, and `/forget` in the chat says so. If a KVDeck of **another** project has stored the same text on the same model server, it stays there; Forget says so and names that one: forget the file there too, or end that chat. KVDeck cannot see other people or other computers that use the same server, and on Windows not your other KVDecks either. Notes about the file go too, in all conversations of the project, whichever of the two programs they belong to. The model and KVDeck write such notes while files are loaded. A note goes if it names the file, or by its words: if it has one word that no other file of the project has, or two that of all files that were loaded with it only this one has. So a note about something else can go too, about one in eight in one trial, and a note that says the same in quite other words can stay. Notes that you wrote yourself always stay. Forget says how many notes went, and shows those that were written while the file was loaded and stay; in the chat `/notes FILE` lists them, and `/notes` shows the notes of the open conversation. If the text of the file is not at hand, only the notes that name it go, and Forget says that too. The file itself stays on the disk, and so does the record of your conversations on this computer, with what the model read, printed or noted. Answers that quote the file go to the model again with your next questions in that conversation; a new conversation (`/new`) begins without them. You or the model can load the file again, with the text it has then. No older list does that by itself, also not after a restart, and it does not matter whether you forgot the file in Studio or in `kvdeck chat`: a kept conversation or bookmark of the chat, a conversation or a snapshot in Studio, and the files that come back when Studio starts. A snapshot stays as you saved it; restoring it leaves the file out and says so. So does a step of Undo that would load the file again. If the model server does not answer, the text is deleted there later: the page remembers which server it was, asks only that one, and tells you until it is done, also if you use another model meanwhile. If you do not use that server any more, press “Do not try again” in that line. The older agent of `kvdeck chat` remembers it as long as it runs. A file that you forgot with an older version of KVDeck can still come back: forget it once more. If a password was in a file, change the password.

## Settings worth knowing

**How loaded files are joined** can be set for each workspace: in Studio under Settings (Memory tab; in Studio v1 the engine settings), or with `/bus join decay_blend` in `kvdeck chat`. It counts from 3 bricks on (the opening text is one of them).
`auto`, the default, uses `decay_blend` and in chats changes to `jepa_gdn_ortho_sym_norm` at 8 bricks and back at 34, because the server needs seconds for it from there on. Studio's coding agent always uses `decay_blend`.
With 9 and 17 bricks `decay_blend` got 778 and `jepa_gdn_ortho_sym_norm` 763 of 1,120 answers right (+1.3 points, 95% range -0.5 to +3.3), with 9 alone +3.4 (+1.1 to +6.1). With 33 to 92 bricks it was 581 and 585 of 625, too close to call. One seed set, one model.

**Second reader** (off by default, beside the setting above, Studio's chat only): now and then a model keeps going round in circles over files that are loaded as bricks. If it is on, KVDeck then asks the same question once more with the files as plain text and shows the answer that is ready first. An answer that has begun to appear always stays.
Replayed on 1,737 saved answers, not yet measured live: it started for 16 of them. The longest wait went from 690 to 14 seconds with 24,000 tokens loaded, but the 690 seconds were one single answer that never ended; the mean wait went from 1.3 to 0.9 seconds. It needs a free place on a server that reports its free places and memory; Flare/Helios does.

**End thinking that repeats itself** (`loop_breaker_mode`, under Settings, General): `nudge` (default), `monitor` or `off`. Now and then a model writes the same words in its thinking again and again and never comes to an answer. With `nudge` the server notices it and ends the thinking, the model answers with what it has until then, and a line at the answer says so. Thinking of less than 12,000 tokens is never ended. `monitor` ends nothing and only shows figures on the older page; `off` does neither. The setting counts for `kvdeck chat` in the same project too. It needs our Flare; with any other server nothing changes.

**Text of the file you ask about** (`asked_file`, on by default, under Settings, Memory): with many loaded files the model sometimes takes one for another and gives a value of one file under the name of another. If your question names a loaded file, or has a name or value from the code that stands in only some of the loaded files, the text of these files goes along once more, right beside the question. What counts as such a name or value: anything in backticks, several words in double quotes, or a word with an underscore, a digit or a capital inside, if at least half of the loaded files do not have it. A number needs four digits. An ordinary word points at a file only in backticks, and "and in the other one?" points at none; then the question goes as before. If the question names a file that is not loaded, or one that goes as plain text already after a change (next paragraph), no other file goes in its place because of a word. Several files go all together or not at all, and only as long as KVDeck expects the server to read them in a second at most and the card has room; that second is shared with the files of the next paragraph. It is the reading for this one question. If several questions come at once, the server reads the text for each of them, and all wait longer. If the server says that it has no room after all, the question goes again without this text, before any file leaves the card. The files stay loaded as they are, so the conversation is not read again when you ask about another file. Studio's coding agent gets the files that its task points at once, at the beginning, and is told that this is the text of that moment and that later changes come further below. It works in Studio, for other agents that ask through KVDeck, and in `kvdeck chat`, with a server that stores files. With 30 files that hold the same setting with different values, 984 of 984 answers were right with it and 968 without; every question named its file or a value that only one file has. The receipt of an answer names the files that went along.

**Questions right after a change** (`after_edit`): `some` (default), `text`, `note` or `off`. A file is stored behind the text of other files (next paragraph). If one of those changes, the stored file still remembers the old line until KVDeck has a quiet moment to store it again. A question that comes before that gets such files as plain text, as long as KVDeck expects the server to read them in a second at most. That is the reading for this one question. If several questions come at once, the server reads the text for each of them and all wait longer: with eight at once the first word came after about 6 seconds instead of 1.6. In a deck of 120,000 tokens these files are too many for that second at most places of the changed file. Then only those go along as plain text that still have a removed line themselves, if they alone fit into it, and the others as they are stored: the answer begins 0.4 seconds later in the middle, 1.8 with eight questions at once. If these are too many as well, all go as they are stored, and the answer may mix up old and new lines. In quiet moments KVDeck first stores the files again that have the changed line themselves, and then as few as it takes until the rest fits into that second. With `text` it is all of these files or none. With `note` it is the same, and a few lines in front of the changed file then say which other files still have the old line. `off` sends no text: nothing is waited for, and old and new lines are mixed up more often. The answer says each time what went along. [What we measured](journey/how-a-perfect-law-fell.md#right-after-a-commit).

**Where a new file is stored,** in Studio and in `kvdeck chat`. Behind the text that the model server read last, because that costs least: with 400,000 tokens loaded, three new files took 1.6 seconds instead of 34.9. That text holds the loaded files, and it may hold files that have left since, up to about a third as much as is loaded. It never holds a hidden or forgotten file, an old version of a file, or one that has left and has wording in common with the new file. So taking a file out of the deck is not the same as forgetting it: files stored later can still carry traces of it. Hide it or press Forget, and everything that was read behind it is stored again. There is no setting for this. [What we measured, and what not](journey/how-a-perfect-law-fell.md#one-new-file-and-everything-was-read-again).

**Read only what has changed** (`store_behind`, on by default). After an edit the files stored behind the edited one are stored again in a quiet moment. They are put behind the other files as those are stored, so the server mostly reads only the files themselves, and they are ready again within seconds. With `off` they are stored behind the text itself, and if the server does not have that any more it reads all of it again, which took about 70 seconds in a project of 200,000 tokens. The price: answers may be right a little less often. We asked 384 questions about eight large projects twice, straight at the engine: 689 of 768 answers were right, 696 with `off` and 689 with all files as plain text. That may be chance or a small real loss; one of five points would have been seen in most cases. The first of the two runs (345, 351 and 348) was made with a build of the engine that had one more change, the second (344, 345 and 341) with the public one. Choose `off` if every last answer counts. An edited file that cannot stay in its place comes last, and a question right after the edit gets it as plain text. A hidden, cut or forgotten file is never among those in front, also not through a stored file that has read it. You can try the idea behind it in six small cells: our notebook of December 8, [Mid-Bus Yoink](../examples/kvlink_midbus_yoink_playground.ipynb), edits a file in the middle, takes one out, brings it back and changes the order, and nothing else is read again. There each file is read by itself. Here it also reads the files in front of it, through what is stored of them. When more than 20 files would stand behind each other in this way, KVDeck begins with the text again, because that is about how far we have tested it. By our reckoning on real commits that is after one change in four in a project of 120,000 tokens, never in one of 30,000, and more often in a larger one. A question right after a change does not wait for it; it is done in the next quiet moment. It needs a Flare that can do this; with any other server nothing changes.

**Load a file again when it is saved** (`compile_on_save`, off by default). With `all`, the files stored after it are renewed too, before you ask. [What we measured](journey/real-codebases.md#everyday-work-timed-fairly).

## Pictures

From December 2026, the older page. The numbers on them belong to that day and that machine.

### 1. 3-Pane Sage Light Workspace: VS Code File Tree, Live GPU Chat & Code Editor

Mount or evict any file straight from the collapsible folder tree (`+` / `T1` badge), inspect live thinking/loop telemetry (`H20` + `5.25 KiB` `p_loop`), and edit files with instant `Ctrl+S` Hot `T2` GPU patching.

![KVDeck Studio Sage Light 3-Pane Workspace with VS Code folder tree, live 563.6 tok/s GPU chat, and ecs.py editor](assets/studio_sage_workspace.png)

### 2. 3-Tier Memory Telemetry, KQL Context Query Engine & `64`-Token GPU Page Explorer

Inspect live `[measured]` **GPU 0 VRAM**, **Host DDR5 + Helios Cgroup (RAM safety floor: 16 % of the computer's memory, at most `14 GiB`)**, and **NVMe weights disk + 24h TBW** bars with hover tooltips, query all indexed benchmark receipts & cached bricks via sub-millisecond **KQL** (`Mount` / `Slice` sub-docs / `→RAM` DMA offload), and click any `64`-token GPU page (`P15`) to inspect exact lines or surgically excise it.

If you move a file with `→RAM` or `→NVMe` and there is no room for it, it stays loaded on the card, and on the page at `/v2/` one line says so. When a full card makes room by itself, and in the terminal, such a file is taken out and read again when it is needed. For KVDeck to know of every such file, it needs a Flare server from our fork with the change of December 27, 2026.

![KVDeck Studio 3-Tier Memory Telemetry, KQL Context Query Engine, and 64-Token GPU Page Explorer](assets/studio_sage_kv_inspector.png)

### 3. Live Topbar Performance Telemetry (`KVDeck M tok/s` · `Indexing` · `Decode` · `DMA`)

Click the topbar sparkline pill anytime to inspect separate-scale task history graphs for **KVDeck linking (`M t/s`)**, **cold brick indexing (`k t/s`)**, **per-turn & aggregate decode (`t/s`)**, **in-flight requests**, and **PCIe DMA offload throughput (`MB/s`)**.

![KVDeck Studio Topbar Live Performance Telemetry popover showing KVDeck, Indexing, Decode, and DMA history](assets/studio_sage_perf_meter.png)

### 4. KVB3 `O_DIRECT` Bandwidth Waterfall (Scales With Your SSD — up to `22.75 GB/s` on 2× Gen5 RAID-0) & Manual Read-Only Pinned Library Manifests

Inspect exact `Read → Verify (CRC32C) → PCIe Upload (GB/s) → RoPE Shift → Query Tail = TTFT` waterfalls in both the Topbar Performance Meter and `KV Inspector` (backed by our shipped Phase 0 cold `O_DIRECT` C++ loader — streaming as fast as your SSD can rip, measured up to `22.75 GB/s` on a `2× Gen5 NVMe RAID-0` host — plus `kvlink kvb` CLI and `POST /v1/kv/register_kvb3` binary `.kvb3` registration across both `llama.cpp` and Helios), and manage **pinned read-only library manifests** (stdlibs, reference docs, world bibles) with `source_sha256` drift checks and T1 mounting (up to 24 source files, **`0 B` active SSD spill** with Auto Active Spill hard **`OFF`**).

![KVDeck Studio KV Inspector showing KVB3 O_DIRECT 22.75 GB/s waterfall on 2x Gen5 RAID-0, Auto Active Spill OFF, and Manual Pinned Read-Only KVB3 Libraries](assets/studio_sage_kvb3_pinned_libraries.png)

<details>
<summary>More Waterfall &amp; Telemetry Captures (Topbar KVB3 Popover &amp; Pages Light/Dark)</summary>

1. **Topbar Performance Meter (`Context Placed` + `KVB3 O_DIRECT` Waterfall, `22.75 GB/s` on 2× Gen5 RAID-0):** ![KVDeck Studio Topbar Performance Meter showing KVB3 O_DIRECT 22.75 GB/s waterfall](assets/studio_sage_kvb3_waterfall_popover.png)
2. **Overview A Bandwidth Waterfall (Light):** ![KVDeck Pages Overview A Interactive Bandwidth Waterfall in Botanical Sage Light](assets/pages_waterfall_kvb3_light.png)
3. **Overview A Bandwidth Waterfall (Dark):** ![KVDeck Pages Overview A Interactive Bandwidth Waterfall in Evergreen Night Dark](assets/pages_waterfall_kvb3_dark.png)

</details>

### Interactive Studio Tutorials & Helper Agent

*This part describes the older page. On the new one at `/v2/` the tours are in Settings, or type `/tutorials`.*

Click **🎓 Tutorials** in the top bar (or press `Ctrl+K`) to run any of the **5 built-in Penguin walkthroughs** directly inside KVDeck Studio (`0` files touched on disk, automatic pre-tutorial session snapshot & clean restore):

- **Two Modes on Every Track (Switchable Anytime):**
  - **▶ Watch Me (Auto-Play Chill Path):** Hit **▶ Watch Me** (or **▶ Play / ⏸ Pause** in the Coach Box) to sit back while the glowing yellow orb glides across Studio, visibly types prompts, clicks real buttons, and runs live GPU inference alongside baked MiniMax-H3 narration (`🔊 / 🔇` toggle; *Voice ref: CSTR VCTK p302, CC BY 4.0*).
  - **🖱 Interactive (Follow the Yellow Orb):** Follow the glowing theme-matched arrows and yellow orb yourself (`Next →` stays locked until you complete the highlighted action, with an accessible `Skip` override). Clicking the real UI widget (`Send ↵`, Slot #4 hot-swap card, `✕` evict, `Swarm`, `Arena`, `p_loop`, `⚔ Coding A/B`, `♿`, `SR Pass`, `MCP`, or Helper chip) flashes emerald and auto-advances automatically.
- **Built-In Browser-Agnostic Helper Agent (`🤖 Helper`):** Works in Firefox, Safari, and Chrome even without Chrome's experimental WebMCP flag — explains concepts from your live LLM + zero-VRAM Companion KB (`docs_kb`), opens popovers/tabs, and lights up widgets directly.
- **Recovery Hub:** When finished or paused, choose **Try It Yourself (Interactive Mode)** (after Watch Me), **Return to Prior State**, **Try Another Tutorial**, **Load a Project**, or **Start Fresh Session**.

## Building a page of your own

```bash
# check the built-in pages and the template (from a checkout)
python3 studio/validate_skin.py studio/skins/code_ide studio/skins/_template
```

The rules are in [SKIN_CONTRACT.md](../studio/SKIN_CONTRACT.md), the design and its security model in the [RFC](KVLINK_STUDIO_RFC.md).
