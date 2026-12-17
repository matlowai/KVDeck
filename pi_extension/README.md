# `pi-kvdeck` — Thin `pi 1.9.0` Extension for KVDeck (`kvdeckd`)

100% of KVDeck intelligence (Two-Plane prefix-cache layout, `.kvcore/` Souls & `L3_events`, 3-hash AST-CoW, Law #15 declarative notices, `PytestSubprocessMemoizer`, `75%` `Δ_goodies` wrap, `consult_oracle`, and the `256k`-enforced Flare proxy) lives in the local Python daemon [`kvdeckd.py`](../kvlink/os_core/kvdeckd.py). This extension is a strictly thin HTTP skin with zero npm dependencies.

## 3-Line Quickstart

```bash
# 1. Start the local KVDeck brain daemon (binds strictly to 127.0.0.1:18740)
kvdeckd --workspace . --backend http://127.0.0.1:18091
# (or: python3 -m kvlink.os_core.kvdeckd --workspace . --backend http://127.0.0.1:18091)

# 2. Launch pi 1.9.0 with the KVDeck extension (or point KVDECKD_URL at another port)
pi -e ./pi_extension

# 3. Use KVDeck slash commands inside pi:
#    /soul [preset]   — hot-swap 01_soul/ while preserving 100% of 02_episodic/
#    /core            — inspect .kvcore/ SHA-256, mounted bricks, AST-CoW stats, ctx fill
#    /wrap [notes]    — trigger deliberate 75% Δ_goodies wrap + .kvcore/ checkpoint
#    /ask <question>  — escalate ~10k-tok surgical dossier to consult_oracle
```

Select the `kvdeck-flare/qwen4-35b-a3b` model (`262,144` max output tokens, reasoning enabled) via `/model` or `pi --model kvdeck-flare/qwen4-35b-a3b`. If `kvdeckd` is not running, the extension degrades gracefully to a `[KVDeck offline]` status badge and never crashes `pi`.
