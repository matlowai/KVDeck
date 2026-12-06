# KVLink Architecture

## Terminology

| Term | Meaning |
| :--- | :--- |
| **KVLink** | The linker & resident memory engine that manages KV address spaces, checkpoints, RoPE relocation, and backend memory hooks. |
| **KVBrick (`.kvb`)** | A compiled, warm-canonical KV object file (`Q8_0` QSA K/V + Lightning Indexer keys; `14.10 KB/tok` on `Qwen4-35B-A3B`). |
| **Resident Primer** | A neutral `512–6.8k`-token prefix kept parked once in VRAM so independent KVBricks are born on the model's steady-state warm manifold before the primer is sliced away. |
| **Resident Patch** | KVLink's in-place update mode for active repositories: keeps the unified workspace in VRAM, checkpoints recurrent boundary states (`S[k]`), and overwrites only edited spans inside `+256` contiguous `\n` slack slots. |
| **Modular Link** | KVLink's dynamic composition mode: loads pre-compiled `.kvb` KVBricks from RAM/NVMe, applies RoPE position relocation to the rotated subspace, and serves queries in `~40–75 ms`. |

---

## Mode 1: KVLink Resident Patch (Live Codebases & Workspaces)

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

## Mode 2: KVLink Modular Link (Warm-Canonical Independent KVBricks)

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

KVLink separates the memory-linking semantics from any individual inference runtime. A KVLink backend adapter exposes:

1. **Span Extract / Inject:** Read/write `Q8_0` KV + indexer tensors for a contiguous `[pos_start, pos_end)` span on a sequence.
2. **RoPE Relocation:** Shift rotated key dimensions from `[src_pos]` to `[dst_pos]` on GPU without touching NoPE or V tensors.
3. **Recurrent State Checkpoint (`S[k]`):** Snapshot and restore recurrent/SSM state (`DeltaNet`, `Mamba`, etc.) at span boundaries.
4. **In-Place Re-Decode Hook:** Temporarily redirect KV writes to `[span_start, span_end)` on an active sequence without mutating downstream positions.

Current reference backend: [backends/llama_cpp/](../backends/llama_cpp/) (`kvlink-llama`). Planned future backends: `kvlink-basalt`, `kvlink-vllm`.
