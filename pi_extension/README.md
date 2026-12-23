# `pi-kvdeck` — Thin `pi 1.9.0` Extension for KVDeck (`kvdeckd`)

100% of KVDeck intelligence (Universal `--backend auto` Tier-0 OpenAI-compat, Two-Plane prefix-cache layout, `.kvcore/` Souls & `L3_events`, 3-hash AST-CoW, Law `#15` declarative notices, `PytestSubprocessMemoizer`, `LCARSWatchdog`, `75%` `Δ_goodies` wrap, Sensor `#1` 3-second Boot Canary, Table 187 `< 5 ms` `<think>` Loop Rescue, and Ritual `#4` Blind Clean-Room `/check` Red-Teamer) lives in the local Python daemon [`kvdeckd.py`](../kvlink/os_core/kvdeckd.py). This extension is a strictly thin HTTP skin with zero npm dependencies.

**In Pi, KVDeck works with text today.** Pi keeps the files it reads in its own conversation. Stored files (memory bricks, `.kvb`) are joined in KVDeck Studio and `kvdeck chat`, so nothing is compiled for Pi. The badge says `TEXT` and how many files KVDeck watches for its notices and `/beam-back`. What KVDeck adds is only appended, so each request begins with the whole one before it and the server has little to read again.

## 1-Command Quickstart (`kvdeck pi`)

Works on **ANY** OpenAI-compatible backend today (`Flare :18091`, `Igor/SGLang :18820`, `vLLM :8000`, `llama.cpp :8080`, `Ollama :11434`, or any `--backend URL`):

```bash
# Auto-discovers your local backend, spawns loopback kvdeckd if needed, runs Sensor #1 Boot Canary, and launches pi!
kvdeck pi --workspace . --backend auto

# Optional: attach a fast local sidecar (e.g. Igor :18820) for live <think> loop-rescue & blind /check red-teaming
kvdeck pi --workspace . --backend auto --sidecar http://10.77.0.1:18820

# Run Sensor #1 Boot Canary standalone (verifies reachability, max_tokens >= 65536 / 262144 default, tool schemas)
kvdeck canary --backend auto
```

Or preview the launch plan without spawning `pi` (`--dry-run`):

```bash
kvdeck pi --workspace . --backend auto --dry-run
```

## Manual Daemon + `pi` Launch

```bash
# 1. Start the local KVDeck brain daemon (binds strictly to 127.0.0.1:18740)
kvdeckd --workspace . --backend auto
# (or: kvdeckd --workspace . --backend http://127.0.0.1:18091)

# 2. Launch pi 1.9.0 with the KVDeck extension (or point KVDECKD_URL at another port)
pi -e ./pi_extension
```

## Slash Commands Inside `pi`

- `/check [file_or_diff]` — Ritual `#4` blind clean-room config & diff red-teamer (strips all writer `<think>` traces, spec-sandwiches before & after the artifact, returns `{verdict, findings}` + status widget)
- `/canary` — run Sensor `#1` 3-second anti-sandbagging Boot Canary against the active backend
- `/soul [preset]` — hot-swap `01_soul/` while preserving 100% of `02_episodic/`
- `/core` — inspect `.kvcore/` SHA-256, watched files, AST-CoW stats, ctx fill
- `/wrap [notes]` — trigger deliberate `75%` `Δ_goodies` wrap + `.kvcore/` checkpoint
- `/beam-save [label]` / `/beam-back [reason]` — atomic Transporter Pattern Buffer save/restore with scar logging
- `/bridge` / `/handoff` — LCARS Tactical Bridge HUD & Captain's Log Stardate shift handoff
- `/ask [template:] <question>` — escalate `~10k`-tok surgical dossier to `consult_oracle`

Select the `kvdeck-flare/qwen4-35b-a3b` model (`262,144` max output tokens, reasoning enabled) via `/model` or `pi --model kvdeck-flare/qwen4-35b-a3b`. If `kvdeckd` is not running, the extension degrades gracefully to a `[KVDeck offline]` status badge and never crashes `pi`.
