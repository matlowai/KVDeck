# RFC: Zero-Boilerplate Modular Plugin & Seam Packs (`kvlink.os_core.seam_packs`)

## Motivation

Minimalist terminal coding agents stay fast because their core loop is small. The moment users want to swap an edit wire format (`hashline` vs. `str_replace`), plug in a local `400 tok/s` `Igor` sidecar, mount a `SKILL.md` folder, or hot-plug a `PlatoEar` / `PlatoKey-VL` organ, ad-hoc extension glue quickly turns into brittle boilerplate.

**Seam Packs** keep KVDeck's core loop lean while letting any developer assemble or swap a local stack from a **single folder** (`.kv_os/packs/<name>/`) or a **10-line declarative `pack.toml` / `pack.json`**—with zero glue code and `< 50 ms` stdlib startup.

---

## Standards First (Snap Onto 2026 Open Ecosystems)

Instead of inventing another proprietary plugin format, `seam_packs.py` treats `pack.toml` strictly as a **thin composition manifest** over established 2026 open standards:

| Concern | Standard We Snap Onto | How KVDeck Bridges It |
| :--- | :--- | :--- |
| **External Tools & Data** | **MCP** (`mcp.json`, Linux Foundation AAIF) | Auto-registered into `MCPToolExpertRegistry` behind 2 frozen `T0` meta-tools (`mcp_discover` + `mcp_call`) for `0`-byte `T0` prefix bloat. |
| **Procedural Knowledge & Workflows** | **Agent Skills (`SKILL.md`, `agentskills.io`, Apache-2.0)** | `parse_skill_md()` + `SkillFolderToolProvider` exposes a skill's `~100`-token `name`/`description` for discovery and loads full instructions/resources only into volatile `T2` on activation. |
| **Repository Rules** | **`AGENTS.md`** (AAIF) | Read directly alongside `.kvcore/` procedural rules without custom wrappers. |
| **Model Endpoints & Tool JSON** | **OpenAI Chat / Open Responses + OpenAI Tool Schema** | Native Tier-0 compatibility across `llama.cpp`, `SGLang`, `vLLM`, `Ollama`, `flare`, and cloud APIs; declarative OpenAI-tool JSONs auto-register via `openai_tools_json`. |
| **Untrusted Code Containment** | **Docker / OpenSandbox** | `mcp_codemode_sandbox.py` handles local tool-policy & resource containment; untrusted code escalates cleanly to container boundaries. |
| **Python Packaging** | **`importlib.metadata` entry points (`kvdeck.packs`)** | `pip install`-able community packs auto-register with zero manual config edits. |
| **MIT Extension Inspiration** | **`pi` extension seams (MIT)** | Clean conceptual alignment with `ExtensionManager` lifecycle hooks (`on_before_tool`, etc.). Copyleft (`AGPL-3.0`) or source-available (`FSL-1.1`) projects remain behind a strict clean-room firewall and are flagged by `kvdeck pack doctor`. |

---

## The 6 Swappable Seams (`@runtime_checkable` `Protocol`s)

Each interface in `kvlink/os_core/seam_packs.py` is `< 30 LOC`, pure stdlib, and structurally typed so third-party implementations never need to subclass KVDeck internals:

1. **`BackendSeam`** — `probe()`, `chat_endpoint()` (Tier-0 OpenAI-compat, Tier-1 `flare` `.kvb`, or custom routers).
2. **`EditFormatSeam`** — `select_format(model_name)`, `format_text_for_model(text, model_name)` (wraps `PerModelEditFormatRouter` + `tools.py` `hashline` / `str_replace` / `apply_patch`).
3. **`ToolProviderSeam`** — `tool_specs()`, `invoke(tool_name, arguments)` (auto-bridges `mcp.json`, `SKILL.md` directories, OpenAI tool JSONs, and local Python tools into `MCPToolExpertRegistry`).
4. **`SidecarSeam`** — `sidecar_url()`, `run_task(task_kind, payload)` (unifies live `<think>` loop rescue, blind `/check` red-teaming, `tool_repair.py` schema repair, and batched Studio trackers).
5. **`MemorySeam`** — `snapshot_state()`, `mount_core(core_path)` (`.kvcore/` Souls, `RetconShear (B10)`, swipe-anchored state snapshots, `.kvb` bricks).
6. **`OrganSeam`** — `health()`, `attach_config()` (`PlatoEar`, `Duplex-JEPA v5`, `SteerSpeech`, `PlatoKey-VL`).

---

## 10-Line Declarative `pack.toml` Examples

### 1. Coding + Igor Sidecar Pack (`.kv_os/packs/igor-coding/pack.toml`)

```toml
[pack]
name = "igor-coding"
version = "0.1.0"
description = "Hashline edits + Igor :18820 structured-JSON sidecar + repo skills"
license = "Apache-2.0"
skills_dirs = ["skills"]
mcp_config = "mcp.json"

[seams]
edit_format = "kvlink.os_core.tool_repair:PerModelEditFormatRouter"
sidecar = "http://127.0.0.1:18820"
```

### 2. Chimera Direct Neural Audio Pack (`.kv_os/packs/chimera-voice/pack.toml`)

```toml
[pack]
name = "chimera-voice"
version = "0.1.0"
description = "20 ms Direct Neural Audio duplex organs (PlatoEar v5 + SteerSpeech)"
license = "Apache-2.0"

[seams]
backend = "http://127.0.0.1:18091"
memory = ".kvcore"
organ = "kvlink.chimera.launch_chimera_studio"
```

### 3. Zero-Manifest Drop-In Skill Folder

Dropping any standard AAIF folder containing `SKILL.md` (or `mcp.json`) directly into `.kv_os/packs/<name>/` requires **zero `pack.toml`**: `SeamPackManager` auto-discovers it and bridges it into `MCPToolExpertRegistry`.

---

## Discovery Order & CLI (`kvdeck pack`)

1. Python entry points (`group="kvdeck.packs"`) — lowest precedence
2. User packs (`~/.kv_os/packs/`)
3. Workspace packs (`.kv_os/packs/`) — highest precedence

```bash
kvdeck pack list                  # Show all discovered packs, origins, and enabled state
kvdeck pack enable igor-coding    # Persist enabled=true in .kv_os/packs_state.json
kvdeck pack disable chimera-voice # Disable without deleting files
kvdeck pack doctor --json         # Verify seam keys, files, license firewall, and >= 65,536 max_tokens floor
```
