# Appendix B — Systems & Hardware Reality Bridge

> **Purpose:** The systems engineering behind KVDeck's speed and scale: exact KV page byte-math, hybrid vs. pure-attention memory footprints, RAM-PLE vs. Disk-PLE tradeoffs, `MTP=7` + C8 batching, zero-leak `/v1/kv/evict` hygiene, and concrete sizing guides for porting KVDeck to `24 GB`, `96 GB`, or multi-node rigs.
>
> **Code Anchors:** [kvlink/arch/qwen4_gdn_mrope.py](../../kvlink/arch/qwen4_gdn_mrope.py) · [kvlink/arch/gemma4_hybrid.py](../../kvlink/arch/gemma4_hybrid.py) · [kvlink/studio/adapters.py](../../kvlink/studio/adapters.py) · [kvlink/studio/config_registry.py](../../kvlink/studio/config_registry.py)

---

## 1. KV Page Byte-Math Calculator

Paged KV engines allocate memory in fixed-size **KV pages** rather than contiguous token buffers. Every byte of a page matters when you pack 8 concurrent reasoning streams (C8) plus mounted `.kvb` bricks into a fixed VRAM arena.

### Exact Production Reference: `Qwen4-35B-A3B` on Flare / Helios (FP8 KV + BF16 Indexer)

From [kvlink/arch/qwen4_gdn_mrope.py](../../kvlink/arch/qwen4_gdn_mrope.py#L9-L14) and [kvlink/studio/adapters.py](../../kvlink/studio/adapters.py#L50-L52):

- **Page granularity:** `QWEN4_PAGE_TOKENS = 64` tokens/page
- **Stored KV layers:** Only the **`10` QSA Sparse Attention layers** store per-token KV pages (the other **`30` GDN layers** store $O(1)$ fixed-size recurrent matrices, NOT token-growing KV pages!)
- **Per-layer page payload:**
  - K + V tensors (FP8, `1` byte/elem): $64\text{ tok} \times 2\text{ KV heads} \times 256\text{ head\_dim} \times 2\text{ (K+V)} \times 1\text{ B} = 65{,}536\text{ B}$ (`64 KiB`)
  - Block-4 compressed QSA selector keys (`IDX_K`, BF16, `2` bytes/elem): $16\text{ records} \times 128\text{ dim} \times 2\text{ B} = 4{,}096\text{ B}$ (`4 KiB`) — **this exact `4096 B` plane is what `extract_nope_idxk_from_kvb2_bytes()` decodes in `M01` and `M05`!**
- **Total bytes per 64-token page:**
  $$\text{KV\_BYTES\_PER\_PAGE} = 10 \times (65{,}536 + 4{,}096) = \mathbf{696{,}320\text{ B}} = \mathbf{680.0\text{ KiB/page}} = \mathbf{10{,}880\text{ B/tok}}.$$

### The `16,384`-Page Streaming Arena Cap (`M03`)

In [kvlink/studio/auto_router.py](../../kvlink/studio/auto_router.py#L44), `DEFAULT_SUPER_SCOUT_PEAK_PAGES_CAP = 16_384`:

| Metric | Formula | Value |
|---|---|---|
| Resident Token Capacity | $16{,}384\text{ pages} \times 64\text{ tok/page}$ | **`1,048,576` tokens (`1M`)** |
| Resident Raw KV VRAM | $16{,}384 \times 696{,}320\text{ B} / 2^{30}$ | **`10.625 GiB`** |
| Single `128k`-tok Brick (`K=1`) | $2{,}048\text{ pages} \times 680\text{ KiB}$ | **`1.328 GiB`** |
| `K=8` Super-Scout Wave (`256k` tok) | $4{,}096\text{ pages} \times 680\text{ KiB}$ | **`2.656 GiB`** |

Because `1M` tokens of Qwen4-35B-A3B KV pages fit in just **`10.625 GiB`**, a single `96 GiB` RTX PRO 6000 can hold model weights + `8` concurrent reasoning lanes + `K=8` Super-Scout waves and virtualize **`4.52M`-token documents** via streaming evict-and-scan without ever exceeding `16,384` resident pages!

---

## 2. Architecture Comparison: Hybrid Qwen4 vs. Gemma-4 vs. Llama-3

```mermaid
flowchart LR
    subgraph Q4["Qwen4-35B-A3B (Hybrid GDN + QSA)"]
        direction TB
        Q4A["30× Gated DeltaNet Layers<br/>O(1) Fast-Weight Matrix S_t<br/>Needs Löwdin / decay_blend compose"]
        Q4B["10× QSA Sparse Attn Layers<br/>head_dim=256, rotary_dim=64 (MRoPE)<br/>+ Block-4 NoPE IDX_K [64:128]"]
    end
    subgraph G4["Gemma-4-31B (Pure Attn SWA + Global)"]
        direction TB
        G4A["50× Sliding-Window Attn (W=1024)<br/>head_dim=256, bounded O(W) KV<br/>0 recurrent / 0 conv state"]
        G4B["10× Global Full Attn Layers<br/>global_head_dim=512, partial=0.25<br/>D/2-stride Proportional RoPE!"]
    end
    subgraph L3["Llama-3-8B / 70B (Uniform Full Attn)"]
        direction TB
        L3A["32 or 80× Full Attention Layers<br/>head_dim=128, 100% NeoX RoPE<br/>O(L) KV across EVERY layer"]
    end
```

| Property | **Qwen4-35B-A3B** (Production Ref) | **Gemma-4-31B** (Pure-Attn Hybrid) | **Llama-3-8B / 70B** (Uniform Classic) |
|---|---|---|---|
| **Layer Split** | `30` GDN + `10` QSA (`40` total) | `50` SWA (`W=1024`) + `10` Global (`60` total) | `32` (`8B`) / `80` (`70B`) Full Attn (`0` hybrid) |
| **KVLink Adapter** | `Qwen4GDNMRoPEAdapter` (`qwen4_gdn_mrope.py`) | `Gemma4HybridAdapter` (`gemma4_hybrid.py`) | `StandardRoPEAdapter` (`rope_standard.py`) |
| **Positional Strategy** | `MROPE` (NeoX on `[0:64)`, NoPE on `[64:256)`, $\theta=10^7$) | `ROPE_PROPORTIONAL` (**`D/2`-stride** pairing, `partial=0.25`, $\theta_{\text{glob}}=10^6$) | `ROPE_NEOX` (`100%` rotated `[0:128)`, smooth Llama-3 scaling) |
| **Sequential State** | `GDN_RECURRENT` (`30` fast-weight matrices) | `NONE` (`0` GDN, `0` short-conv) | `NONE` (`0` recurrent state) |
| **Page Granularity** | `64` tok/page | `128` tok/page | `64` tok/page (default) |
| **KV Bytes / Token** | **`10,880 B/tok`** (FP8 + BF16 `IDX_K`) | Bounded SWA + `10` Global (`global_head_dim=512`) | **`131,072 B/tok`** (`8B` BF16) / **`327,680 B/tok`** (`70B` BF16) |
| **Relative KV Cost vs. Qwen4** | **`1.0×`** | Low at long $L$ (only `10` Global layers grow) | **`12.0×` (`8B` BF16)** / **`30.1×` (`70B` BF16)** |
| **Multi-Brick Compose Law** | `K<=4 → decay_blend`; `K>=8 → jepa_gdn_ortho_sym_norm` | Pure KV concat + `D/2`-stride RoPE shift (`naive_last` no-op) | Pure KV concat + NeoX RoPE shift (`naive_last` no-op) |

> **Critical Portability Warning (`Gemma-4`):** In [kvlink/arch/gemma4_hybrid.py](../../kvlink/arch/gemma4_hybrid.py#L10-L14), Gemma-4 global layers pair `x[p]` with `x[p + D//2]` (`D = 512`), NOT `x[p + R//2]`. Applying `StandardRoPEAdapter` (`[0:2R)`) silently corrupts every global layer! Always dispatch through `KVArchAdapter`.

---

## 3. RAM-PLE vs. Disk-PLE Tradeoffs & Host RAM Hygiene

Modern MoE/hybrid serving stacks (like Flare H7 on `Qwen4-35B-A3B`) can keep Per-Layer Embedding / offloading tables in **Host DDR5 RAM** (`--embedding-table-storage ram`) or **NVMe Disk** (`--embedding-table-storage disk`).

From verified Blackforge presets in [kvlink/studio/config_registry.py](../../kvlink/studio/config_registry.py#L586-L622):

| Preset | PLE Storage | Audited C8 Aggregate Throughput | When to Use |
|---|---|---|---|
| `blackforge_flare_c8_fast` | **`ram`** | **`4,225 tok/s`** | Dedicated inference node with ample Host RAM (`MemAvailable >= 14 GiB` maintained) |
| `blackforge_flare_c8_low_ram` | **`disk`** | **`3,246 tok/s`** (`-23.2%`) | Shared workstation or concurrent CPU/eval jobs where RAM headroom is tight |

### Host RAM & NVMe Guardrails (from `adapters.py` & Blackforge Standing Orders)
1. **Host RAM Safety Floor:** KVDeck keeps 16 % of the computer's memory, at most **`14 GiB`**, available (`kvlink/host_memory.py`); set `MemorySwapMax=0` in `systemd-run --user` so a runaway process OOM-kills cleanly instead of thrashing swap.
2. **CPU Thread Cap:** On high-core-count EPYC hosts (`EPYC 9554` black-screened `3/3` times under uncapped 64-thread BLAS/SVD bursts, `1/1` clean at `8` threads), ALWAYS cap **`OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8`** and route heavy linear algebra (SVD, Ridge, embeddings) to a free GPU first.
3. **NVMe TBW Cap:** KVDeck enforces a rolling 24h NVMe write cap (`DEFAULT_TBW_24H_CAP_BYTES = 20 GiB/day`) and sets `prefix_cache_disk_max_write_gb_per_day = 0` for clean benchmark presets so ephemeral prefix caches never burn SSD endurance or contaminate cold runs.

---

## 4. `MTP=7`, C8 Batching & Flare H7 Preset Anatomy

Why did `blackforge_flare_c8_fast` hit **`4,225 tok/s`** on a single RTX PRO 6000 without sacrificing exact thinking-model accuracy? Every flag in `build_flare_cli_args()` plays a concrete systems role:

| Flag / Setting | Value | Systems Role |
|---|---|---|
| `--max-concurrency` | `8` (**C8**) | Keeps tensor cores saturated across `8` independent reasoning problems in flight; mandatory minimum concurrency for new KVDeck benchmarks (`M00`). |
| `--mtp-draft-tokens` | `7` (**MTP=7**) | Multi-Token Prediction speculative drafting verifies up to `7` tokens per decode forward pass, turning memory-bandwidth-bound decode into high-throughput batched verification. |
| `--memory-limit` | `84G` | Leaves `~12 GiB` headroom on a `96 GiB` Blackwell card for CUDA workspace, activations, and transient `K=8` Löwdin compose buffers. |
| `default_max_tokens` | `262,144` (`256k`) | Standing output allowance (hard floor `65,536`) so reasoning traces never truncate mid-`<think>`. |
| `monitor_entropy` | `False` | Keeps top-20 logprobs extraction off during production/benchmark throughput runs (opt-in via `blackforge_diagnostic_entropy`). |
| `prefix_cache_memory_gb` | `0` | Disables implicit prefix caching so every cold baseline guarantees `cached_tokens == 0` (`L1`). |
| `dpo_scale` | `0.35` | Gate-1 bit-exact query LoRA adapter scale (`0.0` disables cleanly). |
| GPU Serialization | `CUDA_DEVICE_ORDER=PCI_BUS_ID` | Max `1` heavy job per GPU; coordinate via a local GPU slot broker (e.g., `slot_broker.py wrap`). Record GPU temps as telemetry — never invent ad-hoc thermal sleeps/cutoffs unless required by an explicit operator safety policy. |

---

## 5. Zero-Leak `/v1/kv/evict` Hygiene & Arena Lifecycle

Mounted `.kvb` bricks occupy real pages inside the server's KV arena. Failing to evict bricks after a benchmark task or Hive wave silently leaks pages until the arena hits HTTP `507 Insufficient Storage`.

### Mandatory Eviction Lifecycle (Every Wave / Task)

```mermaid
sequenceDiagram
    participant Client as Runner / Hive
    participant Engine as Helios / Flare Arena
    Client->>Engine: POST /v1/kv/extract (body_text sanitized)
    Engine-->>Client: {helios_brick_id, n_tokens, n_pages}
    Client->>Engine: POST /v1/chat/completions (mounted bricks + compose_mode)
    Engine-->>Client: Full response + raw thinking tokens + usage
    Client->>Engine: POST /v1/kv/evict {"brick_ids": handles}
    Engine-->>Client: Evicted confirmation
    Client->>Engine: GET /metrics -> assert kvlink_brick_pages == 0
```

- **Zero-Leak Rule:** Every `extract` MUST be paired with a `try ... finally` block calling `POST /v1/kv/evict` (see [kvlink/studio/adapters.py](../../kvlink/studio/adapters.py#L2215)), followed by verifying `kvlink_brick_pages == 0` between benchmark items or streaming Hive waves!
- **Under Arena Pressure:** Helios's `ManifestViewCache` LRU eviction was stress-tested to **`1.70×` arena oversubscription with `0` HTTP `507` errors** (`M02`), while `HeliosAdapter.vram_map()` separates `flare_snapshot_backing_pages` from `active_inflight_pages` so telemetry never double-counts resident bricks.

---

## 6. Hardware Tier Porting Guide (`24 GB` / `96 GB` / Multi-Node)

| Target Rig | Recommended Models | Preset / Arena Sizing | Recommended KVDeck Workflow |
|---|---|---|---|
| **Single `24 GB` GPU** (RTX 3090 / 4090) | `Qwen3.5-2B`, `Olmicro-2.7B`, `Gemma-4-12B` (4-bit/QAT) | `--memory-limit=20G`, `max_concurrency=4`, `embedding_table_storage=disk`, `peak_pages_cap=4096` (`256k` tok) | Full `L3` Active-KV distillation (`0%` `.kvb` VRAM at query time!), `SIGReg` `256 B/brick` routing, `K<=4` `decay_blend` |
| **Single `96 GB` GPU** (RTX PRO 6000 Blackwell) | **`Qwen4-35B-A3B`** (FP8) or **`Gemma-4-31B`** (QAT) | **`blackforge_flare_c8_fast`** (`84G`, `C8`, `MTP=7`, `RAM-PLE`, `16,384`-page cap = `10.625 GiB`) | Full production stack: Auto-Router v2, `K=8` CUDA Löwdin Super-Scouts (`0.62–1.38 ms`), `4.5M` streaming hives, `.kvcore` MCP loops |
| **`2× 96 GB` / Multi-Node** (`192 GiB+` VRAM) | GPU 0: `Qwen4-35B-A3B` (`84G`) + GPU 1: `Gemma-4-31B` / `12B→31B` `CacheBridge` | Pin each server to one PCI ID (`CUDA_DEVICE_ORDER=PCI_BUS_ID`), `1` heavy job/card via `slot_broker.py` | Cross-model `L3` transfer (`Qwen4 → Gemma-4` `41.3×` compression), cross-scale `CacheBridge` (`12B → 31B` `X4`/`X5`), parallel C8 benchmark waves |

---

*Return to:* [README.md](README.md) · [APPENDIX_MATH_PRIMER.md](APPENDIX_MATH_PRIMER.md) · [M00: Measurement Hygiene](modules/M00_measurement_hygiene.md)
