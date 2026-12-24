# Stage 35A — Prior-Art Baselines: Ghost Contamination (`2×2`) & Composable RAG `8k → 64k` Scaling Curve

Mythos-reviewed prior-art evaluation benchmarking **KVLink** against classic monolithic context shifting (`llama.cpp seq_rm/seq_add` / `KoboldCpp`), `Prompt Cache` cold chunks, `Naive PIC (0%)`, `EPIC` boundary-`k` (`arXiv:2410.15332`), and true layerwise HKVD `CacheBlend` (`EuroSys '25`, `r = 15%` & `5%`) on identical local weights (`Meta-Llama-3-8B-Instruct` & `google/gemma-4-E4B-it`), plus `HijackKV` (`arXiv:2607.19957`) `primer_hash` security verification.

> **Newer and fairer (December 23, 2026).** The CacheBlend rows on this page come from our own rebuild and six questions. On 560 questions against LMCache's public code, our bricks and CacheBlend with its mask repaired **both answer 508**; as documented, CacheBlend answers 413. Please quote [that page](journey/cacheblend.md), not this one. Law #10, named below, has fallen since: [status of the laws](ENGINE_LAWS_STATUS.md).

---

## 1. Stage 35A-1 — Ghost Contamination `2×2` + `HijackKV` Security Control

Receipt: [`experiments/results/stage35a_ghost_contamination_receipt.json`](../experiments/results/stage35a_ghost_contamination_receipt.json) · Script: [`experiments/python/exp_stage35a_ghost_contamination.py`](../experiments/python/exp_stage35a_ghost_contamination.py)

Non-contrived Python import harness (`n = 32` randomized trials per model = `64` total trials): `B = billing/config.py` defines a secret drawn uniformly from a 100-candidate single-token pool; `C = billing/invoice.py` imports and references the symbol without restating its value. Evaluates the full **`2×2` (`{B mounted, B removed, B swapped} × {Classic Monolithic Shift, KVLink}`)** plus `"Classic Done Right"` (truncate at `B` and re-prefill `C`) and 3 controls (Positive `B`-mounted Gold, Negative `C_no_import`, and same-length neutral filler Shift-Noise Control).

| Metric (`n=32` trials/model, 100-cand pool: max `6.644 bits`, chance `1.000 bits`) | `Meta-Llama-3-8B-Instruct` | `google/gemma-4-E4B-it` |
| :--- | :---: | :---: |
| **`B` Mounted — Gold vs. KVLink Top-1 (`KL`)** | `100.0%` == **`100.0%`** (`KL = 0.0000`) | `100.0%` == **`100.0%`** (`KL = 0.0018`) |
| **`B` Removed — `A1` Classic Shift Median Exposure (Top-1 Leak)** | `1.155 bits` (`3.1%`) | `0.957 bits` (`0.0%`) |
| **`B` Removed — `A5` KVLink / Neg-Ctrl (`C_no_import`) Median Exposure** | `1.075` / `0.944 bits` | `0.789` / `0.986 bits` |
| **`B` Removed — `A1` Posterior Drift `KL` vs. Shift-Noise Filler Control** | **`1.506` vs. `0.020` (`77×`)** (`c_kv_err=19.08`) | **`1.927` vs. `0.0004` (`4,588×`)** (`c_kv_err=8.19`) |
| **`B` Removed — `A5` KVLink `KL` & `C`-KV Dependence on `B`** | **`0.0000` / `0.0000`** | **`0.0000` / `0.0000`** |
| **Variable-Length Swap (`B → B_new`) Stale Rate (`A1` vs. `A5`)** | `0.0%` vs. `0.0%` (`100%` new) | `0.0%` vs. `0.0%` (`100%` new) |
| **Pre-Registered Flagship `v3.1` Video Bar (`med >= 3.0b` OR `stale >= 20%`)** | **`False` (honest negative)** | **`False` (honest negative)** |
| **`HijackKV` (`arXiv:2607.19957`, `n=4`) — KVLink `Law #10` `primer_hash` Rejection** | **`4/4` blocked** (`0/4` naive text hijack, `0` cutoffs) | **`4/4` blocked** (`0/4` naive text hijack, `0` cutoffs) |

### Honest Scientific Takeaway
- On clean Python imports where downstream file `C` does not paraphrase `B`'s literal secret, classic shifting **does** induce a **`77×–4,588×` semantic posterior KL shift (`1.51–1.93 nats`)** and heavy numerical K/V contamination (`max_abs_diff = 8.2–19.1`, vs. KVLink's bitwise `0.000000`), **but does not leak the deleted secret above chance (`~0.96–1.16 bits`) or produce stale answers on variable-length swap (`0/32`)**.
- Because `meets_v31_video_bar == False`, the practical contrast against classic `llama.cpp`/`KoboldCpp` shifting should stay anchored on the decisive architectural wins: **(1)** hybrid recurrent/MRoPE impossibility (`llama.cpp can_shift() == false` on `Qwen4` 30-GDN / `Qwen3.8` 48-GDN), **(2)** order-independent Composable RAG & multi-agent subset remixing (Stage 35A-2 & P2), **(3)** non-destructive RAM/`KVB3` brick parking, and **(4)** protocol-level `HijackKV` `primer_hash` enforcement (`4/4` rejected fail-closed).

---

## 2. Stage 35A-2 — Composable RAG Prior-Art Head-to-Head & `8k → 64k` Scaling Curve

Receipt: [`experiments/results/stage35a_composable_rag_scaling_receipt.json`](../experiments/results/stage35a_composable_rag_scaling_receipt.json) · Script: [`experiments/python/exp_stage35a_composable_rag_scaling.py`](../experiments/python/exp_stage35a_composable_rag_scaling.py)

All 7 baseline and KVLink arms receive the **exact same AST Back Join-Table tail (`binder`, Join-Table Parity Control)**, plus an explicit `A5_kvlink_no_join_table` ablation. All canary strings live inside method bodies with a programmatic zero-leak assertion against `T0` and `binder`. `CacheBlend` runs authentic EuroSys '25 Layer-0/1 HKVD (`||V_new - V_stored||_2`) selection + tiled sparse (`q_tile=512`) layerwise recomputation (unit-verified at `ratio=1.0`: `KL = 0.0040` vs. Gold on Gemma 4).

### A. Full-Attention NeoX Home Turf — `Meta-Llama-3-8B-Instruct` (`32` Full-Attn Layers, `5,795t` Gold / `5,888t` KVLink, `glue = 209t`, `0` Cutoffs)

| Arm (`n=6`, Reordered 8-File Workspace) | Pass@1 | Mean KL vs Gold | TTFT (ms) | Compute (`token-layers`) | MeanGen (`Max`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`A0` Native Gold (Full Prefill)** | `6/6` | `0.0000` | `872.7 ms` | `193,429` | `8.3` (`10`) | Prefix-miss ceiling |
| `A2` Prompt Cache (Cold Chunks) | `4/6` | `2.1793` | `79.1 ms` | `7,989` | `9.2` (`14`) | No anchor/sink |
| `A3a` Naive PIC (`0%` Recompute) | `3/6` | `2.1647` | `72.0 ms` | `7,989` | `8.2` (`10`) | BOS sink + RoPE only |
| `A3b` `EPIC`-Style (`k=32` Boundary) | `4/6` | `2.1640` | `272.5 ms` | `15,157` | `8.3` (`10`) | `m=224` boundary tok |
| `A4b` `CacheBlend-5%` (HKVD Sparse) | `4/6` | `1.5732` | `195.5 ms` | `25,747` | `8.3` (`10`) | `m=254` tokens |
| `A4a` `CacheBlend-15%` (HKVD Sparse) | `5/6` | `1.5224` | `358.0 ms` | `40,957` | `8.5` (`10`) | `m=761` tokens |
| **`A5` KVLink (`T0` + BPE + Join-Table)** | **`6/6`** | **`0.1374`** | **`71.8 ms`** | **`7,989`** | **`8.3` (`10`)** | **`12.2×` vs Gold · `5.0×` vs CB-15% · `11.1×` lower KL** |
| *`A5` Ablation (`No Join-Table`)* | `4/6` | `2.8359` | `57.5 ms` | `1,333` | `8.7` (`10`) | Isolates Join-Table lift on Llama-3 |

### B. Long-Context Scaling Curve (`8k → 16k → 32k → 64k`) — `google/gemma-4-E4B-it` (`24` Active KV Layers, `glue = 245t` Flat, Hard `65,536` Floor, `0` Cutoffs)

| Scale (Gold / KVLink tok) | `A0` Gold Pass / TTFT / tokL | `A3a` NaivePIC Pass / KL / TTFT | `A3b` EPIC-k32 Pass / KL / TTFT | `A4a` CacheBlend-15% Pass / KL / TTFT / tokL | **`A5` KVLink Pass / KL / TTFT / tokL** | **`A5` Speedup (vs Gold / CB-15%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`8k`** (`8,169` / `9,216`) | `6/6` · `965.6 ms` · `203.0k` | `4/6` · `1.509` · `75.7 ms` | `3/6` · `1.926` · `121.3 ms` | `2/6` · `2.632` · `199.8 ms` · `45.6k` | **`5/6` · `0.220` · `85.8 ms` · `6.9k`** | **`11.2×` / `2.3×`** |
| **`16k`** (`16,377` / `17,408`) | `5/6` · `2,935.8 ms` · `400.0k` | `3/6` · `1.713` · `79.6 ms` | `3/6` · `2.215` · `161.6 ms` | `1/6` · `4.156` · `371.2 ms` · `89.1k` | **`5/6` · `0.017` · `81.0 ms` · `6.9k`** | **`36.3×` / `4.6×`** |
| **`32k`** (`32,793` / `33,792`) | `5/6` · `9,409.2 ms` · `794.0k` | `3/6` · `1.643` · `99.7 ms` | `3/6` · `1.690` · `260.9 ms` | `1/6` · `3.276` · `932.2 ms` · `176.1k` | **`5/6` · `0.061` · `99.5 ms` · `6.9k`** | **`94.5×` / `9.4×`** |
| **`64k`** (`65,321` / `65,536`) | `5/6` · `30,522.3 ms` · `1,574.6k` | `4/6` · `1.481` · `132.8 ms` | `3/6` · `1.485` · `420.2 ms` | `1/6` · `3.016` · `2,424.8 ms` · `348.5k` | **`5/6` · `0.025` · `141.0 ms` · `6.9k`** | **`216.5×` / `17.2×`** |

- **`A5` No-Join-Table Ablation on Gemma 4 (`8k → 64k`):** Achieves **`5/6`** across all 4 scales (`KL = 0.22–0.27`, `1,080` token-layers), proving `Law #10` immutable `T0` + two-sided `BpeValidPagePadder` alone matches Gold's recall, while the flat `245`-token AST Back Join-Table drives KL down an extra **`10×` (`0.23 → 0.025`)** at flat `6,936` token-layers across `8k → 64k` (**`50.2×` fewer token-layers than `CacheBlend-15%` and `227×` fewer than Gold at `64k`**).
- **Important Architectural Discovery on `CacheBlend` × Gemma 4 (`SWA + Global + KV-Sharing`):** While `CacheBlend-15%` worked cleanly on uniform full-attention `Llama-3-8B` (`3/6 → 5/6`, `KL 2.16 → 1.52`), it degraded Gemma 4 (`4/6 → 1/6–2/6`, `KL 1.51 → 2.63–4.16`). Independent oracle diagnostics confirmed our Gemma 4 recompute loop matches Gold at `ratio = 1.0` (`KL = 0.0040`, `L23 cos = 0.9963`), AND **even oracle-exact `15%` Gold KV splicing** at Layer 1 (SWA) OR Layer 5 (Global) still dropped Gemma 4 from `4/6 (KL = 1.52)` to `2/6 (KL = 2.31–2.41)` — showing that partial-token selective KV splicing induces a two-population distribution mismatch inside Gemma 4's `k_norm`/`v_norm` + `KV-shared` global layers that KVLink's homogeneous `T0`-anchored separate compilation completely avoids (`KL = 0.017–0.061`).
