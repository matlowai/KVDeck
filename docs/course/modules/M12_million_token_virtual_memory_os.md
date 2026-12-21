# Module 12 (`M12`) — The Million-Token Virtual-Memory KV OS: Serving `C=64 @ 1M` Hybrid Agents Inside `1.31 GiB` VRAM

> **Navigation:** [← M11: Execution Loops & Harnesses](M11_execution_loops_and_harnesses.md) · [Course Index](../README.md) · [Blueprint](../COURSE_BLUEPRINT.md) · [Math Primer](../APPENDIX_MATH_PRIMER.md) · [Systems & Hardware](../APPENDIX_SYSTEMS_AND_HARDWARE.md) · [M09: Low-Level Kernels](M09_lowlevel_kernels_and_arch.md) · [M10: KV-OS Coherency](M10_kvos_coherency_and_timemachine.md)  
> **Prerequisites:** `M01` (Hybrid Attention KV vs. GDN), `M02` (Löwdin `sym_norm` & Interference), `M06` (Cross-Scale KV Transport), `M09` (`KVB3` & SM120 Kernels), `M10` (KV-OS Coherency).  
> **Unifying Laws in Action:** **L1 · Honest Measurement** (Loser Forensics + real SM120 `TF32=False` silicon gates), **L2 · Curved Geometry > Flat Euclidean** (`E8P-18b` spherical shells, $s_{\text{EM}}$ radial matching, positive-cone mean centering, $2\times 2$-equivariant RoPE), and **L3 · Boundaries & Local-to-Global Gluing** (`4 KiB` CoW pages, Pre-RoPE canonical bricks, `512`-token `Split-LSE` micro-pages).  
> **Code Anchors:** [`kvlink/kvb_format.py`](../../../kvlink/kvb_format.py), [`kvlink/prokv_e8p.py`](../../../kvlink/prokv_e8p.py), [`kvlink/prokv_e8p_triton.py`](../../../kvlink/prokv_e8p_triton.py), [`kvlink/keystone_kvb.py`](../../../kvlink/keystone_kvb.py), [`tests/fixtures/kvlink_real_contract_fixtures.py`](../../../tests/fixtures/kvlink_real_contract_fixtures.py), [`docs/CONVERGENCE_AND_ATTRIBUTION.md`](../../CONVERGENCE_AND_ATTRIBUTION.md).

> [!NOTE]
> **Alpha / Research Preview Status:** Every kernel measurement in this module was captured on real Blackwell `SM120` (`RTX 5090`, `TF32 = False`, `max_leak_bytes = 0 B` across 20 cycles) and real `Qwen4-35B-A3B-NVFP4` (`30-GDN / 10-QSA`) weights, paired with zero-GPU real-contract CPU suites (`CUDA_VISIBLE_DEVICES="" pytest -W error`). End-to-end multi-tenant production serving integration across community runtimes remains under active proofing.

---

## Learning Objectives

By the end of this capstone module you will be able to:
1. Compute the exact VRAM wall of naive `C=64 @ 1,048,576 (1M)` hybrid `30-GDN / 10-QSA` serving (**`1,288.75 GiB`**, `40.3×` a single `32 GiB` GPU) and explain how a **6-layer Virtual-Memory KV OS** compresses all 64 live agents into **`1.283–1.309 GiB` VRAM (`1,004.3×` actual compression; `0.4445 GiB` / `2,891.1×` compact)** at **`0.565 ms/agent`** (`36.18 ms` full 40-layer step) with **`[0.0] * 63` exact cross-agent isolation** (`Tables 296 & 298`).
2. Derive why **Canonical Pre-RoPE `E8P-18b`** (`q_e8 = m/4` exact in FP16 Tensor Cores) + **`V-Sink-2`** + **`s_EM` radial energy matching** achieves **`0.0` compounding drift** across 20 turns and slashes multi-hop tail `KL_p95` by **`27.6%–31.4%`** (`Tables 250, 255, 259, 271, 284, 290`).
3. Design a **`129 KiB` Query-Blind Farthest-Point Landmark Router (`D2`)** + **2-slot double-buffered PCIe `V4-TC-Stream`** ring (`100.0%` Qwen4 / `98.96%` Igor `1M` needle recall in `40.7 µs`, `75%` PCIe DMA skip, `0.0` bit-exact parity vs. resident) (`Tables 274, 277, 279`).
4. Eliminate the `C=64` `Sparse-V` bottleneck (`49.46% → 19.7%`) via **End-of-Split `512`-token `Split-LSE Adaptive >= 99.5%`** pruning without breaking diffuse flat-entropy attention heads (`Tables 296 & 298`).
5. Virtualize **30 Gated DeltaNet (`GDN`) recurrent layers** via `O(1)` **`GDN-Monoid-Skip`** (`72.60%` free `0`-byte real heads), **`4 KiB` Lazy-Scale CoW pages** (`page_scale *= gamma_chunk`, `7.51×` CoW VRAM savings, `64.84 dB` SNR), an `O(C)` **`max(beta)` stealth-overwrite guard**, and branchless Triton `tl.where` kernels (`Tables 255, 266, 267, 281, 288, 296`).
6. Wire **zero-decode sensors** (`H4+LogVol` `99.89%–99.94%` Core retention, per-head mean-centered `CrossCheck` at `[L15, L19, L23]` defeating real positive-cone anisotropy), **`2×2`-equivariant pre-folded `H_8 KVBridge`** (`6.58×` QK, `32×` VRAM, `KL = 1.51e-14`), and **Pre-RoPE slice-isolated `Hybrid Adaptive-α_t + E8P-18b`** for multimodal video/audio DiTs (`Tables 262, 264, 267, 273, 292`).

---

## Beat 1 · Core Text: The 6-Layer Million-Token Virtual-Memory KV Operating System

### 0. The Big Idea: Why Naive `C=64 @ 1M` Serving Is Physically Impossible Without Virtual Memory

Suppose you want to run a **`C = 64` concurrent multi-agent swarm** over a shared **`1,048,576`-token (`1M`)** repository or world state on a `40`-layer hybrid `Qwen4-35B-A3B` backbone (`10` Full/QSA Attention layers with `H_kv = 2, D = 256, G = 8`, plus `30` Gated DeltaNet recurrent layers with `H_v = 32, D = 128`, plus `4,096` private turn tokens per agent).

Do the raw byte arithmetic first:
- **10 QSA layers (BF16 `K + V` per token):** `10 × 2 (K,V) × 2 (H_kv) × 256 (D) × 2 B = 20,480 B/tok` (`20 KiB/tok`).
- **One agent @ `1,048,576 + 4,096` tokens:** `20.078 GiB` QSA KV + `0.059 GiB` (`60 MiB`) FP32 GDN state = **`20.137 GiB/agent`**.
- **64 unshared agents @ `1M`:** `64 × 20.137 GiB` = **`1,288.75 GiB` of KV + GDN VRAM alone** — before loading a single model weight! That is **`40.3×`** the entire `32 GiB` VRAM of a consumer RTX 5090.

Traditional inference engines treat KV cache like **flat physical RAM**: every session allocates its own full BF16 buffer, pays `O(L)` HBM traffic per agent, and re-prefills recurrent states whenever history changes.

**KVDeck's Core Inversion:** Treat LLM attention caches and SSM recurrent matrices as a **Virtual-Memory Operating System** — complete with canonical immutable backing pages (`KVB3` in pinned host RAM), a VRAM-resident hardware-speed TLB (`129 KiB` `D2` landmarks), a 2-slot double-buffered DMA paging ring (`38 MiB`), per-agent copy-on-write page tables (`4 KiB` GDN matrix pages + `4k` private tails), programmable per-brick protection registers (`RetconShear`, `Keystone`, `H4+LogVol`), and zero-decode hardware telemetry sensors.

```mermaid
flowchart TD
    Host["Pinned Host RAM (2.969 GiB shared 10L K+V KVB3)<br/>Layer 1: Canonical Pre-RoPE E8P-18b + V-Sink-2 + s_EM"]
    TLB["Layer 2a: 129 KiB/layer D2 INT8 FPS-16 Landmark TLB<br/>40.7-49.3 us · 100.0% Qwen4 / 98.96% Igor 1M Needle Recall"]
    DMA["Layer 2b: 2-Slot Async PCIe Ring (38 MiB K+V)<br/>75% Pre-DMA Skip · 0 B transferred for sheared/unselected bricks"]
    QK["Layer 3a: V4-TC-Stream Exact-Lattice FP16 MMA<br/>512-tok End-of-Split Split-LSE · Zero HBM Logit Write"]
    SV["Layer 3b: Adaptive >=99.5% Mass Sparse-V Pruning<br/>8k kept on Peaked/8-Needle · 100% rescue on Diffuse"]
    GDN["Layer 4: 30-GDN Virtual Memory (513.75 MiB @ C=64)<br/>GDN-Monoid-Skip (72.6% 0-B heads) + 4 KiB Lazy-Scale CoW + max(beta)"]
    SENS["Layer 5: Zero-Decode Sensors & H_8 KVBridge<br/>H4+LogVol (99.94% Core) · Centered CrossCheck [L15,19,23] · 2x2-Equiv RoPE"]
    VID["Layer 6 (Multimodal): H3 Video/Audio DiT<br/>Pre-RoPE Slice-Isolated Hybrid Adaptive-alpha_t + E8P-18b"]

    Host -->|"Pre-DMA Filter (4/16 bricks)"| DMA
    TLB -->|"Top-4 Brick Mask"| DMA
    DMA -->|"Overlap DMA || Compute"| QK
    QK -->|"Zero-Extra-Pass 512-tok tile_lse"| SV
    QK -->|"L2-Hot brick_lse (1 KiB)"| SENS
    SENS -->|"Hard-Skip / H4+LogVol Regs"| QK
    GDN -->|"1.125 ms 30L CoW Step"| OUT["40-Layer C=64 @ 1M Step<br/>1.309 GiB VRAM (1,004x) · 36.18 ms (0.565 ms/ag) · [0.0]*63 Isolation"]
    SV --> OUT
    Host -.->|"Same Pre-RoPE Lattice Law"| VID
```

#### Headline End-to-End SM120 Scaling Proof (`Tables 296 & 298`, `Qwen4-35B-A3B`, `40` Layers, `L = 1,048,576`)

| Concurrency `C` | Naive BF16 `40L` VRAM | **KVDeck `40L` VRAM (`4k` + `25%` CoW)** | **Actual VRAM Compression** | Compact Tier (`1k` + `10%` CoW) | `T296 B0` `40L` Wall (`ms` / `ms/ag`) | **`T298 B1` Adaptive `>=99.5%` (`ms` / `ms/ag`)** | Cross-Agent Isolation (`Agents 1..C-1`) |
| :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C = 8`** | `161.09 GiB` | `0.239 GiB` | `731.4×` (`T296` alloc) | `0.115 GiB` (`1,400×`) | `29.79` (`3.724`) | **`25.80` (`3.225`)** | `[0.0] * 7` |
| **`C = 16`** | `322.19 GiB` | `0.392 GiB` | `865.9×` | `0.162 GiB` (`1,985×`) | `36.60` (`2.287`) | **`25.57` (`1.598`)** | `[0.0] * 15` |
| **`C = 32`** | `644.38 GiB` | `0.698 GiB` | `953.6×` | `0.256 GiB` (`2,509×`) | `41.62` (`1.300`) | **`28.09` (`0.878`)** | `[0.0] * 31` |
| **`C = 64`** | **`1,288.75 GiB`** | **`1.309 GiB`** (`1.283 GiB` `T296` alloc) | **`1,004.3×`** | **`0.4445 GiB` (`2,891.1×`)** | `63.11` (`0.986`) | **`36.18` (`0.565 ms/ag`, `1.74×`!)** | **`[0.0] * 63` (10 QSA + 30 GDN)** |

*(Fixed `8k` `B1` reaches **`35.63 ms` / `0.557 ms/ag` (`1.77×`)**, while `B1 Adaptive >= 99.5%` delivers **`36.18 ms` / `0.565 ms/ag`** with zero loss on diffuse flat-entropy heads; cold shared host pinned RAM is **`2.969 GiB`** across all 64 agents; 20-cycle CUDA leak = **`0 B`**.)*

Now let's peel back all **6 architectural layers**, including every naive approach that failed on silicon and the exact mathematical rescue that made each layer work.

---

### Layer 1 — Canonical Pre-RoPE Lattice Storage (`E8P-18b` + `V-Sink-2` + `s_EM` vs. `s_LS`)

*Receipts: `Tables 250, 255, 259, 271, 284, 290`*

#### 1.1 Why `E8P-18b` Is Native to Blackwell FP16 Tensor Cores (`Table 271`)

In `M02` and `M09`, we introduced `PRO-KV` mean subtraction + `Keyed-2R` orthogonal spreading + **`E8P-18b`** (`2.25 bpw` payload, `6.74×–6.92×` KV compression in `Table 250`). At `C = 1`, scalar SIMT decoding works well (`1,197–1,331 GB/s` BF16-eq, `5.050×` Igor / `5.517×` Qwen4 E2E speedup at `1M` tokens, `0.087 ms` cold `KVB3` read, `141.78 dB` RoPE `+262k` phase-shift linearity, `Table 250`).

When we scaled to `C = 8` concurrent agents (`Table 271`), **three naive kernel designs died immediately**:
1. **Naive SIMT broadcast loop (`V1`):** `64` SIMT reductions over `[64, 256]` spilled registers and ran *slower* than `8×` serial (`1.637 ms` vs. `1.437 ms` on Qwen4 `262k`).
2. **Monolithic FP32 `tl.dot(..., input_precision="ieee")` (`V2-C8`):** Staging `[64, 256]` FP32 `Q` + `[64, 256]` FP32 `K` demanded **`131,072 B`** SMEM — crashing SM120's **`101,376 B`** hardware ceiling with `OutOfResources`! Even where it fit (`Igor D=128`), `input_precision="ieee"` compiled to emulated SIMT FFMA (`19.66 ms`, `5.3×` slower than serial).
3. **Split-D64 IEEE (`V2-SplitD64`):** Fixed SMEM OOR (`32 KiB`), but still bypassed Tensor Cores (`1.734 ms`).

**The Algebraic Rescue (`V3-TC-SplitD64`):** Inspect the exact coordinates of every `E8P-18b` (`D8 + 1/2` spherical shell) lattice vector:

$$q_{\text{e8}} \;=\; \frac{m}{4}, \qquad m \in \mathbb{Z}, \quad |m| \le 19.$$

Every single dyadic quarter-integer $m/4$ is **100% bit-exact in IEEE `fp16`** (`0.0` rounding error — `fp16` has 10 mantissa bits and represents all $m/4$ up to $\pm 512$ with zero loss!). Casting `q_ch.to(tl.float16)` and `k_ch.to(tl.float16)` into native SM120 FP16 Tensor-Core MMA with **FP32 accumulation** (`out_dtype=tl.float32`), FP32 per-token scales, and FP32 Dekker Partial-RoPE cut SMEM **`8×` (`131 KiB → 16 KiB`)** and vaulted `C=8 @ 262k` from **`1.637 → 0.456 ms` (`3.59×` rescue on Qwen4)** and **`3.682 → 0.875 ms` (`4.21×` rescue on Igor)** at **`81.2 dB` SNR** vs. IEEE FP32!

#### 1.2 `V-Sink-2`, Norm-Matched `K=8 sym_norm`, Scalar-Register Fusion & `Keystone b*=1.75` (`Tables 255 & 259`)

On real `Qwen4-35B-A3B-NVFP4` (`Table 255`):
- **Attention-Sink Value Spike (`V[0] = 2.115×`):** Keeping just **`n_sink = 2` (`V-Sink-2`)** tokens in unquantized FP16 cuts real-Qwen4 `E8P-18b` attention KL by **`-29.9%`** (`0.26633 → 0.18679`, at `< 0.01%` VRAM overhead @ `262k`). On heavy-tailed correlated bricks (`Table 259`), `K=8 sym_norm + Sink-4 FP16` cuts KL **`46.6×`** (`D=128`) and **`157.0×`** (`D=256`).
- **Per-Head Norm-Matched Löwdin (`Table 255`):** Unnormalized Löwdin inflated GDN norms `2.497×` (`KL = 0.46089`, losing to `decay_blend`'s `0.40776`). Matching per-head Frobenius norm (`0.877×`) slashed KL **`-37.4%` (`0.28834`)** while preserving exact **`1.16e-10`** permutation invariance!
- **Scalar-Register Fusion Rescue (`Table 259`):** Storing per-brick `gamma` and `bias` in vectorized per-token arrays spilled registers (`+67.16%` overhead at `D=256`). Promoting them to **2 pure scalar registers** (`scale_eff = scale_qk * gamma`) + decoupling the 4-token Sink bypass into a 1-block epilogue collapsed overhead from **`+67.16% → +7.69%`** (`150.5 µs`, **`1,783.7 GB/s`** BF16-eq, **`0.0` bit-exact diff**).
- **Additive `+log(b)` vs. Raw Key-Norm Scaling (`Tables 255 & 259`):** Scaling `K * b` multiplies intra-brick logit variance by $b^2$, collapsing `V`-mixing entropy by `0.418` nats (`48×` worse). Additive `+log(b)` is an exact Bayes prior reweighting with `0.0000` temperature distortion; on real `Qwen4` repo noise (`5,106` tok), **`Keystone b* = 1.75`** is the Pareto sweet spot (`+15.7%` pinned `ev_mass` at `0.03405` `ot_KL`, whereas `b = 2.00` nearly doubles `ot_KL` to `0.06275`).

#### 1.3 Why Pre-RoPE Canonical Immutable `KVB3` Beats Post-RoPE & `EmbedKV`, and When to Use $s_{\text{EM}}$ vs. $s_{\text{LS}}$ (`Tables 284 & 290`)

Evaluating two frontier quantization proposals directly on SM120 exposed two sharp geometric laws:

1. **Pre-RoPE Immutable `KVB3` Eliminates Compounding Rollout Drift (`Table 290`, falsifying `arXiv:2612.29741`):**
   - Repeatedly re-encoding **Post-RoPE** bricks across `20` position shifts (`+4,096`/hop) destroys `E8P-18b` by **`-10.32 dB`** (`20.56×` KL inflation) and even 16D Barnes-Wall `Λ_16` by **`-11.78 dB`** (`27.16×` KL).
   - KVDeck's shipped **Pre-RoPE Canonical Immutable `KVB3`** quantizes every brick **once** at `t = 0` and rotates queries/keys on the fly: **`compounding_max_abs = 0.0`**, **`KL_20 / KL_1 == 1.0000×`** across all 20 turns!
   - Why not swap `E8P-18b` for 16D `Λ_16`? While `Λ_16` is FP16-exact and gains `+1.06–1.10 dB`, its 32-coset `RM(1,4)` encoder is **`16.15×–21.05×` slower** and its SM120 decode-QK kernel is **`1.46×–2.34×` slower** than `E8P-18b`.
2. **Radial Energy-Matching ($s_{\text{EM}}$) vs. Least-Squares ($s_{\text{LS}}$) (`Tables 290 & 296`):**
   - When a brick *must* undergo multi-hop cross-brain re-projection (`KVBridge`), standard least-squares scaling $s_{\text{LS}} = \langle y, q\rangle / \|q\|_2^2$ shrinks vector norm by $\cos\theta$ at every hop ($0.965^{20} \approx 0.500$, collapsing softmax temperature).
   - **Exact Radial Energy Matching** $s_{\text{EM}} = \|y\|_2 / \|q\|_2$ locks `norm_ratio = 0.9991–1.0004` across all `20` turns and slashes worst-case tail **`KL_p95` by `-27.6%`** (`4.454 → 3.225`, `Table 290`) and **`-31.4%`** (`6.017 → 4.128`, `Table 296`).
   - *Honest Trade-Off:* Rescaling `q = signal + noise` also amplifies accumulated orthogonal noise by $1/\cos\theta$, trading `-1.05 to -1.71 dB` mean L2 SNR at `t=20`. **Production Rule:** Keep `s_LS` for single-pass immutable `KVB3` storage; enable `s_EM` specifically on multi-hop bridged chains to cap tail `KL_p95`.
3. **Why `EmbedKV` (`arXiv:2612.30841`) Was Strictly Killed (`Table 284`):**
   - `K=8 sym_norm + E8P-18b + V-Sink-2` beat KLT-based `EmbedKV` at `2.25 bpw` on **all 4 axes**: `+3.72 dB` Qwen4 / `+4.90 dB` Igor SNR (`3.00× / 4.28×` lower KL), `3.06×–4.40×` faster SM120 QK vs. unfolded KLT (`1.07×–2.13×` even vs. query-folded KLT), `3.12×–3.43×` faster `1M` cold PCIe hydration, and exact Partial-RoPE commutativity (full-D KLT breaks RoPE with **`0.8207`** relative commutator error!).

---

### Layer 2 — `129 KiB` Query-Blind Farthest-Point Landmarks (`D2`) + Double-Buffered PCIe `V4-TC-Stream`

*Receipts: `Tables 274, 277, 279`*

#### 2.1 Zero-Logit-HBM `V4-TC-Stream` (`Table 274`)

Once `V3-TC-SplitD64` unlocked Tensor Cores at `C=8`, scaling to `C = 32 @ 262k` hit a completely different wall: **writing materialized FP32 logits `[C, H_kv, G, L]` back to HBM** consumed **`512 MiB/layer`** on Qwen4 (**`13.5×` larger than reading the entire `38 MiB` `E8P-18b` K-cache!**) and **`2.0 GiB/layer`** on Igor (`25.6×` larger than the `80 MiB` K-cache!).

**Rescue (`V4-TC-Stream-QK`):** Fusing online `split_lse` reduction inside SRAM eliminated 100% of `[C, H_kv, G, L]` logit HBM writes (**`16,384×` write reduction at `262k`, `32,768×` at `524k`**, `max_diff = 1.0e-6`), delivering:
- **`3.15×` rescue over `V3`** on Igor `C=32 @ 262k` (`3.524 → 1.120 ms`, `5.19×` vs. `32×` serial),
- **`1.66×` rescue** on Qwen4 `C=32 @ 262k` (`1.571 → 0.946 ms`, `4.74×` vs. `32×` serial),
- Full 40-layer `C=32 @ 262k` in **`16.531 ms` (`0.517 ms/agent`)** inside **`2.094 GiB`** VRAM (**`78.50×`** savings vs. `164.38 GiB` BF16), exploiting Blackwell's `m16` MMA tile amortization (`C=1 → C=4` adds only `1.34×` latency for `4×` agents!).

#### 2.2 Double-Buffered PCIe Gen5 Ring: `1M` Cold `KVB3` Inside `< 1 GiB` VRAM (`Table 277`)

To break `1,048,576` tokens without storing `1M` tokens in VRAM, `Table 277` streams cold `E8P-18b` bricks from **`2.969 GiB` pinned host RAM** through a **2-slot async DMA ring (`9.5 MiB` at `chunk=32,768`; `19.0 MiB` at `chunk=65,536`)** overlapped with `V4-TC-Stream-QK`:
- **PCIe Gen5 ×8 throughput:** **`27.96 GB/s`** (Qwen4, **`95.4%`** compute hidden) and **`28.36 GB/s`** (Igor, **`96.0%`** compute hidden), beating unpinned pageable serial by **`1.86×` (`C=16`) / `2.33×` (`C=32`)**.
- **Exact parity:** Bit-exact **`0.00e+00`** online-LSE diff vs. full-VRAM resident across all 4 chunk sizes (`32k, 64k, 128k, 256k`) and both architectures! *(Forensic systems catch: Gate 3 caught a real cross-stream race where default-stream `.clone()` read `brick_lse` before `compute_stream` finished — fixed cleanly with `cur_stream.wait_stream(compute_stream)` + `copy_stream.wait_stream(compute_stream)`.)*
- **Two Hidden Wins:**
  1. **99% Free `2×` Concurrency (`C=16 → C=32`):** Because PCIe H2D (`5.60 ms`) dominates QK compute (`2.09 → 4.08 ms`), doubling agents `C=16 → C=32` adds only **`+0.077 ms` (`1.014×`)** — halving per-agent `1M` latency (`0.356 → 0.181 ms/ag` Qwen4; `0.739 → 0.372 ms/ag` Igor)!
  2. **Pre-DMA `RetconShear` Hard Page-Table Skip:** Dropping sheared bricks *before* scheduling H2D transfers **`0` PCIe bytes**, turning `25% / 50%` sheared bricks into linear **`1.32× / 1.93×–1.96×`** wall-clock speedups!

#### 2.3 The `129 KiB` Query-Blind Farthest-Point Landmark TLB (`Table 279`)

Streaming all `16 × 64k = 1M` bricks over PCIe still transfers `152 MiB/layer` (Qwen4) / `320 MiB/layer` (Igor). Can a tiny VRAM-resident TLB skip `75%` of bricks (`12/16`) *before* DMA without missing a `32`-token needle buried inside `1,048,576` tokens?

`Table 279` tested 8 offline, 100% query-blind indexers across `64` queries on `1M`-token positive-cone bricks:

| Router (`Top-4` = `75%` PCIe Skip) | VRAM FP16 / INT8 | Qwen4 Needle Recall | Igor Needle Recall | SM120 Latency (`C=64`) | Verdict / Forensic Root Cause |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`A` Mean-Centroid (`1`/brick)** | `16 / 8.1 KiB` | `21.88%` | `25.00%` | `32.6 µs` | **LOSER:** `65,536`-tok mean dilutes a `32`-tok needle `2,048×` |
| **`B1` Contiguous Sub-Page Mean (`K=16`)** | `256 / 129 KiB` | `22.92%` | `33.33%` | `41.5 µs` | **LOSER:** `4,096`-tok averages still dilute needles `128×` |
| **`D1` Exact `PCA-16` Subspace BBox** | `148 / 74 KiB` | `42.71%` | `60.42%` | `130.2 µs` | **SURPRISE LOSER (`0.0%` FN yet bad rank!):** `0.05%`-mass needle lives in orthogonal complement $k_\perp$, where isotropic $\|q_\perp\| r_\perp$ loses direction! |
| **`C2` Exact Sub-Brick BBox (`1,024` tok/box)** | `2048 / 1024 KiB` | **`100.00%`** | **`98.96%`** | `103.2 µs` | **EXACT UB (`0.0%` FN):** $q\cdot\text{mid} + |q|\cdot\text{half}$ catches every coordinate excursion |
| **`D2` Query-Blind FPS-16 Landmarks** | **`256 / 129 KiB`** | **`100.00%` (`64/64`)** | **`98.96%`** | **`41.0 µs`** | **HIDDEN WIN:** Farthest-Point Selection over `32`-tok micro-pages auto-promotes rare/anomalous needles at ingest (`0` query leakage!), highest Exact Top-100 Token Recall (`67.85% / 65.70%`) |

Skipping `12/16` unselected bricks **before DMA** (`152 → 38 MiB` Qwen4; `320 → 80 MiB` Igor) cuts `1`-layer `1M` latency by **`3.31×–3.71×`** (`5.742 → 1.633 ms` `C=16`, `8.685 → 2.518 ms` `C=64` on Qwen4; `11.867 → 3.196 ms` `C=16`, `12.303 → 3.627 ms` `C=64` on Igor)!

---

### Layer 3 — End-of-Split `512`-Tok `Split-LSE Adaptive >= 99.5% Sparse-V`

*Receipts: `Tables 296 & 298`*

When `Table 296` assembled all 40 layers into one unified `C=64 @ 1M` step (`64.12 ms` = `1.002 ms/ag`), profiling exposed a dramatic **regime crossover**:
- At `C = 8..32`, `1M` serving is **PCIe-bound** (`54%–73%` in `QSA-QK` DMA+Stream).
- At **`C = 64`**, **`V4-TC-SparseV` overtakes `QSA-QK` to become the `#1` bottleneck (`31.72 ms`, `49.46%` of total time!)**, because `Sparse-V` re-scans and decodes both `K` and `V` over all `131,072` tokens of the Top-2 bricks per layer!

`Table 298` crushed this bottleneck (`31.72 → 7.36 ms`, **`4.27×` faster `Sparse-V`**) while uncovering **three classic GPU systems lessons**:

1. **Inner-Loop `64`-Tok `tile_lse` vs. End-of-Split `512`-Tok `split_lse` (`-13.78 ms` Swing!):**
   - *V1 Loser:* Emitting `tile_lse` (`tl.log` + global store) every 64 tokens inside the `V4-TC-Stream-QK` inner loop added **`+1,014.4 µs/layer` (`+10.14 ms` across 10L!)**, stalling 40-layer `B2 Adaptive` at `47.91 ms` (`0.749 ms/ag`).
   - *V2 Rescue:* Setting **`PAGES_PER_SPLIT = 8` (`512`-token micro-pages)** with preloaded `q0..q3` registers turned the existing end-of-split `split_lse` buffer itself into the exact `512`-token micro-page map with **ZERO inner-loop stores** — **speeding up `QSA-QK` compute by `-364.1 µs/layer` (`-3.64 ms` across 10L: `2.556 → 2.192 ms/L`)** and dropping 40-layer latency to **`36.18 ms` (`0.565 ms/ag`)**!
2. **Why Fixed `8k / 16k / 32k` Pruning Is Unsafe — And How `Adaptive >= 99.5%` Wins Every Regime:**

| Attention Regime (`131,072` tok, `512`-tok tiles) | Method | Mean Kept Tokens | Mass Captured | Output Cosine | Rel L2 Err | Next-Token Logit KL | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Peaked Needle-in-1M** | **Adaptive `>= 99.5%`** | **`8,192` (`16.0×`)** | `99.9956%` | **`1.000000`** | `0.000044` | **`0.000000`** | **WINNER** |
| **8-Way Multi-Needle** | **Adaptive `>= 99.5%`** | **`8,192` (`16.0×`)** | `99.9924%` | **`1.000000`** | `0.000076` | **`0.000000`** | **WINNER** |
| **Diffuse Flat-Entropy** | Fixed `8k` *(Loser)* | `8,192` (`16.0×`) | `6.25%` | `0.249335` | `3.885051` | `0.000015` | **KILLED** |
| **Diffuse Flat-Entropy** | Fixed `32k` *(Loser)* | `32,768` (`4.0×`) | `25.00%` | `0.494643` | `1.708480` | `0.000003` | **KILLED** |
| **Diffuse Flat-Entropy** | **Adaptive `>= 99.5%`** | **`131,072` (`1.0×`)** | **`100.0000%`** | **`1.000000`** | **`0.000000`** | **`0.000000`** | **RESCUED** |

   Because per-`(c, h_kv)` cumulative-mass routing checks **all `G = 8` GQA heads** with exact surviving-denominator (`Z_kept`) renormalization (plus `V-Sink-2` tile `0` and `1,024`-token local tail pinned), peaked/multi-needle heads prune `16.0×` to `8k` tokens while flat-entropy heads automatically keep `100%` with `0.0` distortion!
3. **Honest `B1` vs. `B2` Inter-Layer L2 Forensics:** Once V2 accelerated `QK` to `2.192 ms/L` (still `> 1.914 ms/L` Top-4 DMA), 2-slot intra-layer double-buffering (`B1`) already hid PCIe DMA cleanly; adding a 4-slot inter-layer `QK[L+1] || Sparse-V[L]` ping-pong ring (`B2`: `78 MiB` contending inside RTX 5090's `96 MiB` L2) added `+0.29–1.20 ms` (`37.38` vs. `36.18 ms`). **Production Winner:** Ship **`B1`** (`2`-slot intra-layer ring + `512`-tok `Split-LSE Adaptive >= 99.5%`) — lowest latency (**`36.18 ms` / `0.565 ms/ag`**) AND lowest L2 footprint!

---

### Layer 4 — `30-GDN` Virtual Memory (`GDN-Monoid-Skip` + `4 KiB` Lazy-Scale CoW + `max(beta)` Guard)

*Receipts: `Tables 255, 266, 267, 268, 281, 288, 293, 296`*

Hybrid models like `Qwen4-35B-A3B` spend `30/40` layers in **Gated DeltaNet (`GDN`)** recurrent matrices $S_t \in \mathbb{R}^{128 \times 128}$:

$$S_t \;=\; g_t \bigl(I - \beta_t k_t k_t^\top\bigr) S_{t-1} + \beta_t k_t v_t^\top.$$

In `Table 255`, excising a wrong opinion from QSA attention *alone* (`-inf` mask) left **`93.6%` of total KL contamination intact** (`KL = 0.75561` vs. `0.00000` with `ReplaySSM` rollback) — the **GDN Recurrent Ghost Wall**. Blindly zeroing GDN (`KL = 0.87952`) was even worse because it wiped valid evidence too. Four SM120 + real-weight breakthroughs solved GDN virtualization cleanly:

1. **`O(1)` Associative `GDN-Monoid-Skip` & `72.60%` Free Zero-Byte Real Heads (`Tables 266, 267, 268`):**
   - Any contiguous suffix brick compiled from $S_0 = 0$ defines an exact associative affine transition monoid $(A_{\text{brick}}, B_{\text{brick}})$ such that $S_{\text{final}} = A_{\text{brick}} S_{t_0} + B_{\text{brick}}$ (`5.25e-6` exact match to real 2048-tok Qwen4 GDN!).
   - Because rank-1 Householder projections $(I - \beta_t k_t k_t^\top)$ compound multiplicatively on top of scalar decay $g_t$ (**`3,500×` extra contraction** on `g = 0.9998` at `16k`!), **`72.60%` (`697/960`)** of real `Qwen4-35B-A3B` GDN heads decay below $\|A_{\text{brick}}\|_F < 10^{-3}$ over `L = 2,048` tokens — requiring **ZERO `A_brick` storage and ZERO matrix multiply** (`S_end = B_brick` directly!), leaving only **`11.46%` (`110/960`)** slow-memory heads (`sigma_max >= 0.5`)!
   - Full `30`-layer SM120 stitch runs in **`0.0879 ms` BF16 / `0.204 ms` FP32** (**`25,801×` speedup** vs. `2,268.87 ms` sequential replay at `32k`). Tightening `GDN_PRUNE_TAU` from `1e-4 → 1e-5` (`Table 268`) cut borderline ghost leak `2.3×` to **`5.35e-7` (`125.43 dB` SNR)**.
   - *Loser Forensics (`Table 266`):* Naive low-rank SVD of $A_{\text{brick}}$ at `L = 256` fails (`cos = 0.8406`) because $A = \gamma I - R$ contains a full-rank $\gamma I$ identity term (`erank = 118.2/128`); **Identity-Residual SVD** ($A = \gamma I - U_r V_r^\top$) rescues `cos` to `0.9936–0.9970` (`+12.25` to `+14.57 dB`).
2. **Defeating the "Cannot Forget" Stall (`Tables 281, 288 & 293`):**
   - **BF16 RTN `< 0.5 ULP` Freeze — Silicon + Real 35B Weights Proof (`Tables 281 & 293`, `arXiv:2612.29580`):** In quiet slow-memory heads (`g = 0.9995, L = 16k`, `Table 281`), naive BF16 round-to-nearest cannot represent sub-0.5-ULP decay steps — retaining **`0.6084` (`2,203×` frozen ghost energy!)** when true energy is `0.000276`! Stochastic Rounding (`Arm C`) injects `4.30%` RNG variance and *hurts* active-write SNR (`28.50 vs. 28.73 dB`), whereas deterministic **FP32-Acc + BF16 Ckpt (`Arm E`: `55.59 dB`, `1.32×` faster, `0.0%` RNG)** and **Deterministic Kahan BF16 (`Arm D`: `85.67 dB`, `0.11%` `RetconShear` err)** cure it cleanly. **`Table 293` confirmed this exact stall end-to-end on real `Qwen4-35B-A3B-NVFP4` weights across `4,096 → 8,192`-token workspace prompts:** across `~30%` (`277–286/960`) real slow-memory heads (`mean exp(g) > 0.995`), per-step `BF16 RTN` blew up end-to-end 64-position continuation logit KL **`2.24×`** (`0.00420 → 0.00941`, worst slow head `7.66 dB` / `41.4%` Frobenius error) and dropped Top-1 argmax match from **`98.44% → 93.75%`** (4 flips), while **`T266` FP32-Acc + `4 KiB`-Aligned BF16 Ckpt** stayed completely flat (**`+9.25 dB`** slow / **`+10.43 dB`** ultra-slow `g > 0.998`, **`2.03×` lower `8k` KL `0.00463`**, rock-solid **`98.44%`** Top-1 match)!
   - **Naive Chunk-Skip Freeze & Lazy-Scale Rescue (`Table 288`, `arXiv:2612.30355`):** Skipping a low-residual chunk *without* applying $\gamma_{\text{chunk}} = \prod_{t \in c} g_t$ causes the exact same stall — **`466.8×` to `218,380×` frozen ghost energy**, `0.65–9.86 dB` SNR, and **`2,203.3%`** `RetconShear` error! Folding $\gamma_{\text{chunk}}$ into a lazy FP32 per-page scalar **`page_scale[branch, page] *= gamma_chunk`** costs `O(1)` (`1` scalar FMA, `0` matrix writes!) and rescues SNR **`+60.7 to +66.8 dB`** (`62.1–76.7 dB`; **`64.84 dB`** over 20 turns in `Table 296`) at **`1.33×–5.68×`** SM120 speedup!
3. **`4 KiB` Column-Tiled Matrix-Page CoW + `O(C)` `max(beta)` Stealth Guard (`Table 288`):**
   - Because GDN's update is 100% column-independent across $v_t$, `4 KiB` column tiles (`[128, 16]` BF16 = `4,096 B`; `[128, 8]` FP32 = `4,096 B`) are mathematically closed under GDN recurrence. Without lazy `page_scale`, scalar decay $g_t S$ would fault 100% of CoW pages on step 1 (`0%` savings); **with lazy `page_scale`**, `75%–90%` of pages stay physically CoW-shared across all agents — delivering **`3.53×–7.51×` GDN VRAM compression** (`960 → 127.88 MiB` at `C=32`, `0.0` cross-agent drift) and **`1.125 ms`** total across all `30` GDN layers × `64` agents (`1.75%` of total step time in `Table 296`)!
   - *Adversarial Stealth Catch:* A blind stride-16 live probe misses a 1-token `RetconShear` overwrite at `t = c_start + 7` (`cos = -1.000`, stale fact retained!). Gating every chunk with an `O(C)` **exact `max(beta)` guard** (`max_t beta_t >= tau_beta`) catches 100% of 1-token overwrites (`cos = 1.000000`, `0.0008%` rel err).
4. **Real Triton `3.7.1` SM120 Warp-Divergence Compiler Catch (`Table 296`):**
   - An initial `_gdn_cow_lazy_scale_decode_step_kernel` wrapping `tl.sum` + `tl.store` inside a data-dependent `if do_update:` exhibited non-deterministic intra-CTA warp-lane register divergence (`0.022–0.086` drift). Rewriting the kernel **100% branchless** (`tl.where` + masked `tl.load`/`tl.store` + `int64` offsets) eliminated the bug completely, locking **`[0.0] * 63`** bit-exact isolation across all `30` GDN layers!

---

### Layer 5 — Zero-Decode Sensors (`H4+LogVol`, Centered `CrossCheck`) & `2×2`-Equivariant `H_8 KVBridge`

*Receipts: `Tables 262, 264, 267, 268, 273, 274, 296`*

1. **L2-Hot `brick_lse` Telemetry & `H4 + LogVol` Bloat-Cliff Auto-Guard (`Tables 262, 267, 268, 296`):**
   - Naive in-kernel `V1-LSE` injected 16 `__syncthreads()` barriers (`+37.5%` overhead). Because `262k` logits (`16 MiB`) sit **100% hot inside RTX 5090's `96 MiB` L2 cache**, a dedicated L2-hot reduction kernel computes `brick_lse[16, 16]` (`1 KiB`) in **`+11.26 µs` (`+7.63%`)**, and fusing `Z_noise` into 1 Triton CTA cuts eager PyTorch `nonzero()` D2H syncs **`7.1×` (`61.3 → 8.58 µs`)**.
   - Under `16` distractor policy bricks (`Z_noise = 73.6%`), `H4 Only` (`gamma = 0.65`) fails (`61.63%` Core recovery) because zero-mean bulk tokens satisfy $\exp(0.65 \cdot 0) = 1.0$, leaving $O(N_{\text{dist}})$ volume dilution! Meanwhile `Keystone Only` (`+log b` on Core) crushes `Sink-4` by `99.71%`.
   - **Rescued QSA-Only `H4 + LogVol`** applies `gamma_irrel = 0.65` plus a closed-loop volume bias on irrelevant bricks ONLY (`GDN = 1.0`, `V-Sink-2` immune):
     $$\text{bias}_{\text{irrel}} \;=\; -\log\!\left(\frac{Z_{\text{irrel}}}{\tau_{\text{target}} \cdot Z_{\text{core}}}\right).$$
     This holds **`99.89%–99.94%` Core retention** (`0.11%` Sink drift, `0.0` clean-session diff, `Tables 262 & 296`) and on real `Qwen4-35B-A3B` (`Table 267`) crushes `irrel_mass` **`355×`** (`19.91% → 0.056%`) while halving off-topic KL (`-49.6%`)!
2. **Real V-Space Positive-Cone Anisotropy & Centered-Cone `CrossCheck` (`Tables 262 → 267 → 273 → 274`):**
   - On synthetic isotropic KV (`Table 262`), `H_agree · Top4(dual_h · relu(-cos_h))` hit **`1.0000` AUROC**.
   - **Real-Weight Reality Check (`Table 267`):** On real `Qwen4-35B-A3B`, *every head in every QSA layer* lives inside a tight positive cone (`cos_h_min ∈ [+0.25, +0.83]`) — making `relu(-cos_h) == 0.0` identically (**`AUROC = 0.5000`, `TRUE_KILL`!**). Even worse, `T267`'s shallow `L03 1B` (`0.9531` on `T267-16`) collapsed to **`0.4375`** on `8` harder subtle real-git pairs (`Table 273`) because `L03` tracks lexical overlap rather than semantic truth!
   - **Rescued Mid-Semantic Centered-Cone `CrossCheck` (`Tables 273 & 274`):** Leave-One-Out per-head mean centering $v_c = (O_b - \mu_{\text{head}}) / \|O_b - \mu_{\text{head}}\|_2$ at Mid-Semantic QSA layers **`[L15, L19, L23]`** flips contradicting bricks back to genuinely negative cosines (`cos_c < 0`), achieving **`0.9097` AUROC** across all `24` real pairs (`0.9844` on `T267-16`, **`0.9375` on `Subtle-8`**, **`1.0000` single-layer `L23` on `T267-16`**) and **`1.0000` AUROC in `11.49 µs`** across `C=16` agents on SM120 (`Table 274`)!
3. **Offline Pre-Folded `H_8` + `2×2`-Equivariant Partial-RoPE `KVBridge` (`Tables 264 & 268`):**
   - Instead of materializing `K_dst = K_src @ W_K` across `L = 131k` tokens (`320.5 MiB`), **Dual-Space Folded Transfer** absorbs static `H_8` and `W_K` offline into $W_{K,\text{rot}} = (H_8 W_K)^\top$, transforming ONLY the single query token in `1` `torch.bmm` (`~4 µs`, `3.85×` faster than runtime eager `H_8` butterflies!). Result at `131k` (`Igor 128 → Qwen4 256`): **`6.58×` QK (`55.49 µs`)**, **`5.22×` E2E Sparse-V (`149.98 µs`)**, **`32.0×` VRAM savings**, **`131.68 dB` SNR (`KL = 1.18e-12`)**, and exact **`0.0` KL at `gate = 0.0`**.
   - **Equivariant Partial-RoPE Rescue:** Both naive dense $W_{\text{full}}$ (`max_abs = 3.99`) and unconstrained block-diagonal $W_{\text{rope}} \in \mathbb{R}^{64\times 64}$ (`max_abs = 3.49`) fail query folding because arbitrary matrices do not commute with 2D RoPE rotations $R(p_k)$. Constraining $W_{\text{rope}}$ to $2 \times 2$ conformal blocks $\begin{pmatrix} a_i & -b_i \\ b_i & a_i \end{pmatrix}$ per RoPE frequency pair guarantees exact $R(\theta) W_{\text{rope}} = W_{\text{rope}} R(\theta)$ for all $\theta$ — rescuing shift invariance to **`max_abs = 1.43e-6`, `KL = 1.51e-14`, `cos = 1.000000`** (`0.0` exact shift drift for `Igor NoPE → Qwen4 NoPE-only`)!

---

### Layer 6 — Video / Multimodal Extension: Pre-RoPE Slice-Isolated `Hybrid Adaptive-α_t + E8P-18b`

*Receipts: `Tables 292 & 249`*

Does the exact same Pre-RoPE canonical lattice physics extend to 50-block multimodal Audio-Video DiTs (`MiniMax-H3`, `H = 56, D = 128, S = 22,525`: `22,176` video + `93` 4D stereo `(1,32,2,93)` audio + `256` text)?

`Table 292` falsified predictive temporal quantization (`TempoKV`, `arXiv:2610.15324`) against `T232b` Direct `H3ProKvE8pBrick` (`18.43 dB` SNR) across 4 motion regimes (Static, Pan, Punch Head-Snap, Hard Scene Cut):
- **Four Naive Kills:**
  1. *Open-Loop `α=1.0`:* Quantization noise random-walks across 22 latent frames (`6.16–10.68 dB`, `4.2×–9.0×` worse KL).
  2. *Closed-Loop Fixed `α=1.0` on Hard Scene Cut:* Doubles residual variance (`1.90×`) at cut frame `t = 11`, collapsing SNR to **`11.83 dB` (`-6.58 dB` below Direct `E8P-18b`!)**.
  3. *Post-3D-RoPE Temporal Delta:* H3's `16t` temporal RoPE rotates $K_t$ relative to $K_{t-1}$ ($\omega_0 = 1.0\text{ rad/frame}$), destroying inter-frame coherence by **`-6.66 to -6.85 dB`** (`5.21×–5.55×` KL inflation!).
  4. *Unisolated Cross-Slice Delta:* Corrupts the `93`-token 4D stereo audio slice by **`-2.95 to -3.03 dB`**.
- **Rescued Architecture (`Pre-RoPE Slice-Isolated Hybrid Adaptive-α_t [τ_kf = 0.50] + E8P-18b`):** Automatically snaps $\alpha_t = 0.0$ (keyframe reset) on hard scene cuts (`t = 11`) and punch head-snaps (`t ∈ {11, 12, 13}`), runs strictly Pre-3D-RoPE inside the video slice ONLY (`0.0` audio/text cross-contamination), and achieves:
  - **`+4.61 to +9.01 dB` higher SNR** (`23.04–27.44 dB` vs. `18.43 dB` Direct `E8P-18b`) and **`2.76×–7.47×` lower 3D-RoPE Attention KL** across ALL 4 motion regimes,
  - **`0.986×` full-clip decode parity** (`43.56 ms` vs. `44.20 ms` across all 50 H3 blocks `K+V`) via a fused in-register SM120 prefix-scan Triton kernel!
  - *Honest Trade-Off:* Closed-loop encode costs `1.530×` (`147.87` vs. `96.67 ms`) and sacrifices `O(1)` single-frame random access (where Direct `E8P-18b` stays `17.02×` faster). Use Direct `E8P-18b` for random-access interactive scrubbing and `Hybrid Adaptive-α_t + E8P-18b` for sequential cinema playback / room bricks!
- **Complementary Compute-Plane Synergy (`Table 249`):** On the compute side of H3 `720p` (`S = 22,525`), `T246` Phase-2 Active-Token FFN Packing and Stock-Core `Spark 25%` stack **super-multiplicatively (`1.158×–1.274×` Amdahl synergy → `2.22×–2.73×` vs. Dense / `1.47×–1.81×` vs. `Spark 25%`)** with `0.0` outside-mask and 4D-stereo drift — once `Arm E2` (Scout-then-Branch) rescues the `shift = 12.0` trap where naive forward `σ <= 0.50` didn't fire until Step 24/25 (`201.54 s → 80.70 s`)!

---

### Loser Forensics Hall of Fame (`Tables 249–298`)

Every layer of the `C=64 @ 1M` Virtual-Memory OS exists because a clean, intuitive naive idea **failed quantitatively on silicon** and forced a deeper algebraic rescue:

| # | Naive Idea That Died | Table | Exact Failure Receipt | Exact Mechanism That Rescued It |
|---:|---|:---:|---|---|
| **1** | Vectorized per-token `gamma/bias` + inline Sink tile | `T259` | SM120 register spill (`+67.16%`, `233.6 µs`) | 2 scalar registers + 1-block Sink epilogue (**`+7.69%`, `150.5 µs`, `0.0` diff**) |
| **2** | Monolithic FP32 `tl.dot(..., "ieee")` at `C=8` | `T271` | `131 KiB > 101 KiB` SMEM OOR; `19.66 ms` SIMT | `q_e8 = m/4` exact in FP16 TC MMA + Split-D64 (**`16 KiB` SMEM, `3.59×–4.77×` rescue**) |
| **3** | Materializing `[C, H, G, L]` logits to HBM at `C=32` | `T274` | `512 MiB–2.0 GiB/layer` write wall (`13.5×–25.6×` K!) | SRAM online `V4-TC-Stream` (**`16,384×` write cut, `3.15×` Igor / `1.66×` Qwen4 rescue**) |
| **4** | `Mean-Centroid` / `PCA-16` BBox `1M` Pre-DMA router | `T279` | `21.9%` (mean) / `42.7%` (`PCA-16`: needle in $k_\perp$) | `129 KiB` Query-Blind FPS-16 `32`-tok landmarks (**`100.0%` Qwen4 / `98.96%` Igor, `40.7 µs`**) |
| **5** | Inner-loop `64`-tok `tile_lse` + Fixed `8k` `Sparse-V` | `T298` | `+10.14 ms` inner-loop tax; Fixed `8k` `Cos 0.249` on Diffuse | End-of-split `512`-tok `split_lse` (**`-13.78 ms` swing**) + **`Adaptive >= 99.5%` (`Cos 1.0000`)** |
| **6** | QSA-only `RetconShear` on hybrid `30-GDN / 10-QSA` | `T255` | `KL = 0.75561` (`93.6%` GDN ghost leakage wall) | `O(1)` `GDN-Monoid-Skip` (`0.088 ms`, `72.6%` 0-B real heads, `5.35e-7` ghost, `T266–268`) |
| **7** | BF16 RTN / Stochastic Rounding / Naive Chunk-Skip GDN | `T281/288/293` | `2,203×` (RTN) / `467×–218k×` (Skip) freeze; real 35B `2.24×` KL blowup (`98.4→93.8%`) | Deterministic FP32-Acc (`+10.43 dB` real ultra-slow, `2.03×` lower KL) + **`page_scale *= gamma_chunk` (`64.84 dB`, `7.51×` `4 KiB` CoW)** |
| **8** | Blind stride-16 GDN probe + `if do_update:` Triton branch | `T288/296` | Missed 1-tok stealth overwrite (`cos=-1.0`); `0.022–0.086` warp drift | `O(C)` **`max(beta)` guard (`cos=1.0000`)** + **branchless `tl.where` + `int64` (`[0.0]*63`)** |
| **9** | `H4 Only` (`gamma=0.65`) / `Keystone Only` under bloat | `T262/267` | `61.63%` Core recovery (`exp(0)=1`); `99.7%` Sink crush | QSA-only **`H4 + LogVol`** (`GDN=1.0`, `V-Sink-2` immune → **`99.89%–99.94%` Core, `355×` cut**) |
| **10** | Raw `relu(-cos_h)` `CrossCheck` on real Qwen4 V-space | `T267/273` | `AUROC = 0.5000` (all real heads in positive cone `cos >= +0.25`) | Per-head mean centering at **`[L15, L19, L23]` (`0.9097–1.0000` AUROC, `11.49 µs`)** |
| **11** | Unconstrained `W_rope` + runtime eager `H_8` `KVBridge` | `T264` | `max_abs = 3.49–3.99` shift break; `70 µs` launch tax | Offline $W_{K,\text{rot}} = (H_8 W_K)^\top$ + **`2×2` conformal $W_{\text{rope}}$ (`KL = 1.51e-14`, `6.58×`)** |
| **12** | Post-RoPE `KVB3` / `EmbedKV` / Fixed-`α=1` `TempoKV` | `T284/290/292` | `-10.3 dB` 20-hop; `0.82` KLT-RoPE break; `-6.6 dB` cut / `-3.0 dB` audio | **Pre-RoPE Immutable `KVB3`** (`0.0` drift) + **`s_EM`** (`-31.4%` tail KL) + **Slice-Isolated `Adaptive-α_t` (`+9.0 dB`)** |

---

## Beat 2 · Zero-GPU Verification Exercises & Public-Hygiene Check

Every single law in `M12` can be verified deterministically in `< 2 s` on CPU (`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8`, zero GPU, zero model weights) before ever touching a Blackwell card:

1. **Exercise 1 — FP16 Exactness of `E8P-18b` & $s_{\text{EM}}$ vs. $s_{\text{LS}}$ 20-Hop Rollout:**
   - Generate all valid quarter-integers `m / 4` for `|m| <= 19` in FP32, cast to FP16 and back, and assert `max_abs_diff == 0.0`.
   - Simulate 20 orthogonal hops with 8D lattice quantization comparing `s_LS = <y,q>/<q,q>` against `s_EM = ||y|| / ||q||`; verify `s_LS` shrinks norm to `~0.50` while `s_EM` holds `norm_ratio ≈ 1.000` and cuts `KL_p95` while honestly checking the mean-L2 trade-off.
2. **Exercise 2 — Why `PCA-16` Loses Needles & Why `D2` FPS-16 Finds Them:**
   - Build 16 synthetic `4,096`-token positive-cone bricks with a single `32`-token orthogonal needle in Brick `7`. Verify `Mean-Centroid` and `PCA-16` miss Brick `7` while Farthest-Point `32`-token micro-page landmarks (`K=16`) select Brick `7` at `100%` recall with zero query knowledge at build time.
3. **Exercise 3 — `4 KiB` Lazy-Scale GDN CoW & 1-Token Stealth Overwrite Guard:**
   - Run a 2-branch `128 × 128` GDN recurrence with `g = 0.9995` over `16,384` quiet tokens plus a 1-token opposite-fact overwrite at `t = 8,199`. Confirm: (i) naive BF16 RTN and naive chunk-skip freeze stale ghost energy (`> 400×`), (ii) `page_scale *= gamma_chunk` restores exact decay (`abs_err < 1e-6`) with `0` CoW faults on untouched columns, and (iii) blind stride-16 probing misses `t = 8,199` while `max(beta) >= tau_beta` catches it at `cos = 1.0000`.
4. **Exercise 4 — `2×2`-Equivariant RoPE Commutator & Positive-Cone `CrossCheck`:**
   - Construct a random `64 × 64` `W_rope` vs. a `2×2` conformal block-diagonal `W_rope`, measure $\|R(\Delta p) W - W R(\Delta p)\|_F$ at $\Delta p = 32,768$, and confirm `< 1e-6` only for the `2×2` conformal matrix.
   - Add a positive-cone shift $\mu_{\text{head}}$ (`cos_min > +0.5`) to opposing value vectors; verify raw `relu(-cos_h)` outputs `0.0` (`AUROC = 0.50`) while per-head mean centering restores `AUROC = 1.00`.

### Public-Hygiene Check (Before Publishing Any Virtual-Memory Receipt)
- Confirm **zero private filesystem paths**, **zero internal LAN IPs**, **zero raw thinking traces**, and **zero unverified/extrapolated numbers** (report measured `40L` VRAM alongside compact-tier projections, and always report `MeanGen / MaxGen / Cutoffs` on every live generation benchmark).

---

## Beat 3 · Go Deeper & Open Rabbit Holes

### Advanced Research Threads
- **Fusing the `Split-LSE Adaptive Router` (`Table 298` Next Step):** Post-`T298`, the remaining breakdown at `C=64 @ 1M` is `QSA-QK` (`58.6%`, `21.92 ms`), `Split-LSE Sparse-V` (`19.7%`, `7.36 ms`), `Split-LSE Adaptive Router` (`5.6%`, `2.10 ms`), `30-GDN CoW` (`3.0%`, `1.13 ms`), and `D2 INT8 Router` (`1.2%`, `0.455 ms`). Fusing the `209.6 µs/layer` PyTorch adaptive router into a single Triton CTA kernel cuts its cost to `< 0.3 ms`!
- **Swarm Union Dilution (`Table 279`):** When `64` agents work on the same codebase, `Top-4` union is `4/16` (`36.18 ms`); when `64` heterogeneous agents scatter across `8/16` distinct bricks (`Union-8`), PCIe traffic doubles (`89.98 ms` pre-`T298`). Grouping agents by `D2` brick affinity (locality-aware swarm batching!) preserves focused `Top-4` DMA even in heterogeneous multi-repo fleets.
- **FP8/NVFP4 `V4-TC-Stream-QK` (`< 0.35 ms/agent`):** Now that `QSA-QK` (`58.6%`) is once again the #1 bottleneck after `T298`, Blackwell `m16n8k32` FP8 / micro-scaled `E8P` MMA on the `NoPE` subspace (`192/256` dims on Qwen4, `128/128` on Igor) is the direct path from `0.565 ms/ag` toward `< 0.35 ms/ag`!

### Mini-16-Mode Check (Pause Before Proceeding!)
1. **Counterfactual:** Suppose a systems engineer removes `page_scale[branch, page] *= gamma_chunk` from the `4 KiB` GDN CoW page table and instead applies scalar decay $g_t S$ directly in-place to every column tile at each step. What happens to (a) GDN forgetting accuracy, and (b) the `7.51×` multi-agent CoW VRAM compression?
2. **Adversarial Near-Match:** You benchmark `Split-LSE Sparse-V` with Fixed `8k` pruning on 100 Needle-in-a-Haystack prompts and observe `Cos = 1.000000`, `KL = 0.000000`, and `35.63 ms` wall time. Why is shipping Fixed `8k` without the `Adaptive >= 99.5%` mass guard still a silent production bug, and which real attention head pattern exposes it immediately?
3. **Inversion:** On `Table 298`, inter-layer pipelining `B2` (`QK-DMA[L+1] || Sparse-V[L]`) beat `B1` by `2.3 ms` on the slow v1 kernel (`QK = 3.565 ms/L`), yet *lost* to `B1` by `1.2 ms` on the fast v2 kernel (`QK = 2.192 ms/L`). Explain from first principles (DMA hiding inequality + `96 MiB` L2 working set) why a genuine optimization inverted when an upstream stage got faster!
