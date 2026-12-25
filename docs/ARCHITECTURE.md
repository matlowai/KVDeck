# KVDeck Architecture

## Terminology

| Term | Meaning |
| :--- | :--- |
| **KVDeck** | The linker & resident memory engine that manages KV address spaces, checkpoints, RoPE relocation, and backend memory hooks. |
| **KVBrick (`.kvb`)** | A compiled, warm-canonical KV object file (`Q8_0` QSA K/V + Lightning Indexer keys; `14.10 KB/tok` on `Qwen4-35B-A3B`). |
| **Resident Primer** | A neutral `512–6.8k`-token prefix kept parked once in VRAM so independent KVBricks are born on the model's steady-state warm manifold before the primer is sliced away. |
| **Resident Patch** | KVDeck's in-place update mode for active repositories: keeps the unified workspace in VRAM, checkpoints recurrent boundary states (`S[k]`), and overwrites only edited spans inside `+256` contiguous `\n` slack slots. |
| **Modular Link** | KVDeck's dynamic composition mode: loads pre-compiled `.kvb` KVBricks from RAM/NVMe, applies RoPE position relocation to the rotated subspace, and serves queries in `~40–75 ms`. |

---

## Mode 1: KVDeck Resident Patch (Live Codebases & Workspaces)

```text
VRAM Resident Address Space (seq 0, Q8_0 KV, 14.10 KB/tok)
┌────────┬─────────────┬───────┬─────────────┬───────┬─────────────┬───────┐
│ System │   File 1    │ +256\n│   File 2    │ +256\n│   File N    │ +256\n│
└────────┴─────────────┴───────┴─────────────┴───────┴─────────────┴───────┘
         ▲                     ▲                     ▲
       S[0]                  S[1]                  S[N-1]   (62.9 MiB DeltaNet boundary checkpoints)
```

1. **Startup:** Warm-prefill the unified workspace once, leaving `+256` contiguous `\n` slack tokens after each file span and saving lightweight recurrent boundary checkpoints `S[k]`.
2. **In-Place Edit:** When File `k` changes, restore `S[k-1]`, re-decode ONLY File `k` at its exact VRAM slot, and overwrite any shrunk tail with `\n` tokens (physically scrubbing stale KV rows so deleted canaries cannot leak — empty-gap `rm()` was empirically rejected in Stage 4.5G).
3. **Query Isolation:** Copy sequence metadata (`seq_cp 0 -> q`, `~4 ms`, `1.11×` overhead) and optionally attach query-side LoRAs without invalidating the base resident KV cache. *(Important: always execute sync on a clean base-only context; see Stage 4.5H Gate 1.)*

---

## Mode 2: KVDeck Modular Link (Warm-Canonical Independent KVBricks)

```text
Build Time (once per doc, O(brick) @ ~11,017 tok/s):
  [Parked Neutral Primer (512–6.8k tok)] + [Doc / Chunk] ──► slice off primer ──► doc.kvb (Q8_0)

Link Time (per query, ~41–72 ms):
  [System] + Link(doc_A.kvb, doc_C.kvb, doc_F.kvb) + [Optional Path Binder] + [Query]
```

1. **Why Warm-Canonical Matters:** Cold extraction (`primer = 0`) suffers from a sharp `L35–L39` manifold cliff on `Qwen4-35B-A3B` (`L39` indexer cosine `0.496`, CKA `0.281`). Priming once moves all `30` DeltaNet layers, `4` `mHC` streams, and `10` QSA layers into the steady-state long-context attractor before the brick is extracted.
2. **Storage Footprint:** Compact QSA + Lightning Indexer-only `Q8_0` `.kvb` files use `14.10 KB/tok` (`~479 MiB` for `34.8k` tokens, `1.83×` smaller than `FP16`).

---

## Backend Adapter Contract

KVDeck separates the memory-linking semantics from any individual inference runtime. A KVDeck backend adapter exposes:

1. **Span Extract / Inject:** Read/write `Q8_0` KV + indexer tensors for a contiguous `[pos_start, pos_end)` span on a sequence.
2. **RoPE Relocation:** Shift rotated key dimensions from `[src_pos]` to `[dst_pos]` on GPU without touching NoPE or V tensors.
3. **Recurrent State Checkpoint (`S[k]`):** Snapshot and restore recurrent/SSM state (`DeltaNet`, `Mamba`, etc.) at span boundaries.
4. **In-Place Re-Decode Hook:** Temporarily redirect KV writes to `[span_start, span_end)` on an active sequence without mutating downstream positions.

The backend in daily use is [our Flare fork](https://github.com/matlowai/hyperflare-inference). [`backends/llama_cpp/`](../backends/llama_cpp/) came first and is behind. State of all engines: [ENGINES.md](ENGINES.md).

---

## What is where in this repository

| Path | Description |
| :--- | :--- |
| [`kvlink/`](../kvlink/) | Python runtime: Split-Plane ECS (`ecs.py`, `systems.py`), `Keystone-KVB` (`keystone_kvb.py`), two-sided `BpeValidPagePadder` (`bpe_seam.py`), 10-Law join-table & `CuratorPolicy` (`join_table.py`), OpenAI-compatible HTTP/SSE server (`server.py`), file watcher (`watcher.py`), and client (`client.py`). |
| [`kvlink/arch/`](../kvlink/arch/) | Pluggable `KVArchAdapter` registry (`rope_standard`, `olmicro_nope_gdn`, `inkling2_local_relpos`, `qwen4_gdn_mrope`, `qwen35_gdn_imrope`, `gemma4_hybrid`) + `jepa_gdn_ortho_sym_norm`. |
| [`kvlink/backends/`](../kvlink/backends/) | Pure PyTorch / Hugging Face `transformers` backend (`hf_transformers.py`) & notebook helper (`playground.py`). |
| [`kvlink/os_core/`](../kvlink/os_core/) | KV-block-native Agent OS: `kvdeckd` daemon (`kvdeckd.py`), **`CrossCheck`** *(B4/B9)* clean-room verifier (`crosscheck.py`), `LCARSWatchdog`, JSONL `SessionTree` (`/fork`, `/switch`), `ASTSymbolIndex`, `KVCompactor`, `ConstitutionalWatcher`, and `/reload` `ExtensionManager`. |
| [`kvlink/studio/`](../kvlink/studio/) | KVDeck Studio headless kernel: `.kvcore/` Memory Cores (`memory_core.py`), `HippocampalIndex` (`hippocampal_index.py`), `AutoRouterV2` (`auto_router.py`), `AgentGateway` & MCP server (`agent_gateway.py`, `mcp_server.py`), Layer 1 Guardrails (`guardrails.py`), Knowledge Graph (`graph.py`), adapters, kernel (`kernel.py`), and HTTP/SSE server (`server.py`). |
| [`docs/course/`](course/README.md) | Interactive CPU course (14 lessons `M00–M13`, 13 executable `.ipynb` permutation labs + starter `.kvcore/` bundles + Math/Systems appendices). |
| [`pi_extension/`](../pi_extension/README.md) | `pi-kvdeck` — zero-npm thin `pi 1.9.0` coding-agent extension backed by local `kvdeckd`. In Pi, KVDeck works with text today: Pi keeps the files it reads in its own conversation. Stored files (memory bricks) are joined in KVDeck Studio and `kvdeck chat`. |
| [`examples/`](../examples/) | 9 Colab-ready interactive notebooks (`Mid-Bus Yoink`, `Rule-Remix`, `Why Naive KV Breaks`, `Olmicro 2.7B NoPE`, `Inkling 2 Mini RelPos`, `Qwen4-35B-FP8 + KV-OS v2`, `Multi-Agent Blast Radius`, `Live Hot-Swap & 3-Regime Router`, `KV-OS v3 Coding Agent A/B`). |
| [`hf_space/`](../hf_space/) | Turnkey Hugging Face Space Docker deployment with 1-env-var Pure Apache-2.0 presets (`olmicro-2.7b-gpu` ZeroGPU/T4 + `olmicro-810m-cpu` / `olmicro-275m-cpu` / `qwen35-0.8b-cpu` / `qwen25-0.5b-cpu` `$0` Free CPU Spaces). |
| [`studio/`](../studio/) | KVDeck Studio 3-pane workbench shell, SDK (`studio-sdk.js`, `sdk.d.ts`), built-in `code_ide` skin, `_template` starter skin, validator (`validate_skin.py`), and [`SKIN_CONTRACT.md`](../studio/SKIN_CONTRACT.md). |
| [`backends/llama_cpp/`](../backends/llama_cpp/) | Reference `llama.cpp` backend patch and stateful dual-context daemon (`kvlink_daemon.cpp`). |
| [`tools/spatial_lens/`](../tools/spatial_lens/) | Interactive 3D/2D Spatial Lens UI, live GPU VRAM block graph, text-to-KV explorer, and end-to-end GPU verification suites. |
| [`experiments/`](../experiments/) | Reproducible benchmark harnesses (`exp1`–`exp36`), DPO glue-calibration pipelines, and JSON receipts (`experiments/results/`). |
| [`tests/`](../tests/) | Zero-GPU unit & security test suites ([`tests/test_kvlink_unit.py`](../tests/test_kvlink_unit.py), [`tests/test_studio_unit.py`](../tests/test_studio_unit.py)). |

Documents: [to do](TODO.md) · [technical report](index.html) ([PDF preview](papers/kvdeck_technical_report_preview.pdf)) · [scoreboard](SCOREBOARD.md) · [engineering journey](KVLINK_ENGINEERING_JOURNEY.md) · [Studio design](KVLINK_STUDIO_RFC.md) · [backend contract](CROSS_BACKEND_CONTRACT.md) · [Flare blueprint](FLARE_BACKEND_AND_CROSS_POLLINATION_BLUEPRINT.md) · [BPE seam audit](BPE_SEAM_AUDIT.md) · [Inkling 2 Mini](STAGE33E_INKLING2_CODING.md) · [Gemma 4 control](STAGE34_GEMMA4_PROPROPE_CONTROL.md) · [clean room and licences](CLEAN_ROOM_AND_LICENSING.md) · [attribution](CONVERGENCE_AND_ATTRIBUTION.md) · [seam packs](SEAM_PACKS_RFC.md) · [roadmap](../ROADMAP.md)
