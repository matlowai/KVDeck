# Reproducing & Verifying the KVDeck Flagship Launch Video

Every chart, token count, latency bar, and pass rate in the **`2:14` KVDeck Flagship Composable Memory video** (`docs/assets/kvlink_flagship_composable_memory_1080p.mp4`) comes straight from real hardware JSON receipts committed in `experiments/results/`.

> **The video is from December 10 and 11, 2026.** The numbers are those of the saved results, but the files were stored in a way that [we have since replaced](../docs/journey/how-a-perfect-law-fell.md). The comparison with CacheBlend uses our own rebuild. When we tested its public code, it was behind at first (413 of 560, KVDeck 508). We repaired a fault in its attention mask, which others had reported before us, and since then [both are level at 508](../docs/journey/cacheblend.md).

This guide is written so **either a human developer OR an AI coding agent** (Claude Code, Codex, Cursor, Antigravity, etc.) can:
1. **Audit every number in the video** directly against the committed JSON receipts in seconds.
2. **Re-run the experiments locally** on whatever hardware is available (from **0 GPU / Linux NVMe**, to a **free Colab T4 / 16 GB GPU**, up to a **local Helios SM120 / `llama.cpp` server**).
3. **Explore live mid-context edits, RAM-warm eviction, and Arena replays interactively inside KVDeck Studio.**

---

## Quick-Start By Hardware Tier (Copy-Paste for Humans & Agents)

### Tier 0 — Zero GPU (10 Seconds): Benchmark Your Own SSD + Audit Receipts

```bash
git clone https://github.com/matlowai/KVDeck.git
cd KVDeck

# 1. Verify the 24-file (~300k token) multi-agent pool manifest without needing a GPU server
python3 experiments/python/bench_fleet_blast_radius.py --dry-run-manifest

# 2. Benchmark KVB3 O_DIRECT (CRC-verified & raw) vs naive std::ifstream on YOUR Linux NVMe/SSD
#    Auto-compiles backends/llama_cpp/drivers/kvb_io_bench.cpp via g++ -O3 and cleans up scratch files.
python3 experiments/python/bench_kvb_ssd_single_nvme.py \
  --dir /var/tmp/kvb_io_test \
  --out my_ssd_receipt.json
# (Pass --allow-any-disk if testing SATA, RAID, or cloud block volumes.)
```

> **Interactive Browser Replay (Zero Install):** Open `docs/demo/kv_os_arena_replay.html` (or [online on GitHub Pages](https://matlowai.github.io/KVDeck/demo/kv_os_arena_replay.html)) to scrub turn-by-turn through the real 3-issue SymPy coding race (`114,951` vs. `21,440` active tokens, `3/3` real `pytest` PASS).

---

### Tier 1 — Free Colab T4 (15 GB) or Any 16 GB Consumer GPU (~3–5 Minutes)

#### Option 1A: Launch **KVDeck Studio** Interactively (Pure PyTorch, Zero C++ Build)

```bash
pip install -e .
pip install torch transformers accelerate

# Boots KVDeck Studio on http://127.0.0.1:8765 using ungated Qwen2.5-3B-Instruct
# Switch between "Archmage Dark" and "Sage Light" themes in the top bar!
kvlink-studio \
  --adapter transformers \
  --model Qwen/Qwen2.5-3B-Instruct \
  --port 8765
```

Once Studio opens in your browser (`http://127.0.0.1:8765`), you can:
- Mount multiple files as separate KV bricks behind immutable warm `T0`.
- **Edit or swap a middle file in place** without re-prefilling downstream files.
- **Evict (`Yoink`) a brick to Host RAM** and verify zero ghost leaks on follow-up questions, then reload it verbatim with zero re-prefill.

#### Option 1B: Re-Run the Act 4 Prior-Art Head-to-Head (`CacheBlend-15%` / `EPIC k=32` / `Naive 0%` / `KVDeck`)

```bash
# Scaled for 15-16 GB VRAM (Free Colab T4 / RTX 4060 Ti / 4080) using ungated Qwen2.5-3B-Instruct:
python3 experiments/python/bench_prior_art_pure_rope.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --scales 8192 16384 \
  --out my_prior_art_q25_3b.json
```

Or open any of the **6 Colab Notebooks** directly from `examples/` (4 run end-to-end on Free Colab T4; #5 and #6 include Free T4/CPU paths alongside Blackwell receipts):
- [`examples/kvlink_midbus_yoink_playground.ipynb`](../examples/kvlink_midbus_yoink_playground.ipynb) — 6-cell Mid-Bus Edit / Swap / Evict / Reload playground
- [`examples/why_naive_kv_breaks_llama_vs_kvlink.ipynb`](../examples/why_naive_kv_breaks_llama_vs_kvlink.ipynb) — Live KL divergence proof of why naive KV stitching breaks vs. KVDeck
- [`examples/kvlink_olmicro_nope_zero_rotation.ipynb`](../examples/kvlink_olmicro_nope_zero_rotation.ipynb) — Zero-rotation `100%` NoPE + GDN (`5.0 GiB` VRAM)

---

### Tier 2 — 32+ GB GPU (~12 Minutes): Exact Act 4 `30k` Pure-RoPE Reproduction

Reproduces the exact `Qwen/Qwen2.5-14B-Instruct` `8k -> 16k -> 30k` (`n = 24` probes/scale = `72` probes/arm) butterfly chart and scaling curve shown at **`1:13–1:37`** of the video:

```bash
python3 experiments/python/bench_prior_art_pure_rope.py \
  --model Qwen/Qwen2.5-14B-Instruct \
  --dtype bf16 \
  --scales 8192 16384 30720 \
  --out my_stage35a_q25_14b_n24.json
```

> **Out of date as a comparison.** The CacheBlend and EPIC rows are our own rebuilds. LMCache's public CacheBlend, with its mask repaired, is level with KVDeck: 508 of 560 each. See [the comparison](../docs/journey/cacheblend.md).

**Expected Reference Results** (compare against [`experiments/results/stage35a_pure_rope_30k_n24_receipt.json`](results/stage35a_pure_rope_30k_n24_receipt.json)):

| Arm (Identical Weights + Same Join-Table) | `8k` Pass (`n=24`) | `16k` Pass (`n=24`) | `30k` Pass (`n=24`) | Pooled (`n=72`) | `30k` Setup Time | `30k` Median KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0_gold_full_prefill` (Prefix Miss) | `24/24` | `23/24` | `24/24` | `71/72` | `9,746 ms` | `0.0000` |
| `A4a_cacheblend_15pct` (reimpl.) | `17/24` | `20/24` | `18/24` | `55/72` | `3,042 ms` | `0.0289` |
| `A3b_epic_boundary_k32` (reimpl.) | `23/24` | `18/24` | `17/24` | `58/72` | `230 ms` | `0.0063` |
| `A3a_naive_pic_0pct` (0% recompute) | `19/24` | `19/24` | `17/24` | `55/72` | `60 ms` | `0.0226` |
| **`A5_kvlink_full` (T0 + BPE + Join-Table)** | **`23/24`** | **`23/24`** | **`23/24`** | **`69/72`** | **`48 ms`** | **`0.0000`** |

> **Honest Scope Notes:** (1) Probes are synthetic multi-file Python modules with planted string/int/2-hop-sum canaries (`0` canary leakage in `T0`/binder); (2) `CacheBlend-15%` and `EPIC k=32` are clean in-harness PyTorch reimplementations sharing the exact same AST Join-Table tail so the comparison isolates KV assembly; (3) `Qwen2.5-14B-Instruct` was chosen specifically because it is a native `32k` pure-RoPE dense-GQA model where CacheBlend/EPIC are well-defined (unlike hybrid GDN recurrent layers in Qwen4).

---

### Tier 3 — Local Helios SM120 (or KVDeck Server with `--max-concurrency 8`): Exact Act 1–2 `26.0×` 8-Agent Blast Radius

Reproduces the exact **`0:07–0:52`** 8-agent concurrency & single-file edit blast-radius race (`317,632`-token pool across `24` real `KVDeck` Python files, `8` concurrent agents mounting overlapping `8`-file subsets, hot edit to shared file `F_02`):

```bash
# 1. Start your Helios SM120 FP8 server with --max-concurrency 8 on :8010
#    (or connect KVDeck Studio to it via:
#     kvlink-studio --adapter helios --backend http://127.0.0.1:8010 --port 8765)

# 2. Run all 3 arms back-to-back on the IDENTICAL running engine (stock_arrival, stock_steelman, kvlink):
python3 experiments/python/bench_fleet_blast_radius.py \
  --url http://127.0.0.1:8010 \
  --repo-root . \
  --out my_fleet_blast_radius_receipt.json \
  --summary-out my_fleet_blast_radius_summary.json
```

**Expected Reference Results** (compare against [`experiments/results/stage35_p2_concurrency_blast_radius_receipt.json`](results/stage35_p2_concurrency_blast_radius_receipt.json)):
- **One-time pool compile:** `24` files (`317,632` tok) in `12.56 s` (`4.94 GiB` VRAM pool).
- **Cold `C=8` sorted prefix reuse:** `432 / 842,789` tokens (`0.05%`).
- **Warm unchanged `C=8` concession:** Standard sorted prefix caching ties or wins (`205.8 ms` vs `198.7 ms` median TTFT; `6.04 s` vs `6.82 s` wave wall).
- **Mid-pool single-file edit (`F_02`, `14,400` tok) at `C=8`:**
  - **Standard Prefix Cache (Measured Sorted Steelman):** `426,529` hardware prefill tokens recomputed across the 4 affected lanes (`A0–A3`, TTFT `21.4–23.5 s`; `A4–A7` unaffected get `0.4 s` warm cache hits; wave wall `27.6 s`, `8/8 PASS`).
  - **Best-Case Sorted Block-Prefix Lower Bound (computed):** `348,032` tokens (`21.2×` more than KVDeck).
  - **KVDeck (`F_02` patch + 8 query tails):** `14,401` (`0.55 s`) + `2,031` = **`16,432` hardware prefill tokens (`26.0×` less recompute)** · all 8 agents TTFT `0.08–0.83 s` · wave+patch `10.3 s` (all 8 finish `>11 s` before `A0–A3` even emit their first token) · `8/8 PASS` · `0/8` old-value leaks · `4/4` unaffected agents (`A4–A7`) bit-identical SHA-256 at `T=0.0` (`b=1`).

---

## Timestamp-to-Receipt Audit Table (For Agents & Skeptics)

Every claim in the `2:14` video maps directly to a committed file in this repository:

| Video Time | Scene | Script / Interactive Tool | Committed JSON Receipt / Notebook | Key Verification Fields |
| :---: | :--- | :--- | :--- | :--- |
| `0:07–0:52` | **8-Agent Concurrency & Blast Radius** (`317.6k` pool, `26.0×` less recompute, warm concession) | [`bench_fleet_blast_radius.py`](python/bench_fleet_blast_radius.py) | [`stage35_p2_concurrency_blast_radius_receipt.json`](results/stage35_p2_concurrency_blast_radius_receipt.json) | `headline.invalidation_blast_radius_c8`, `arms.stock_steelman.edit_blast_c8`, `arms.kvlink.edit_blast_c8` |
| `0:53–1:12` | **3-Issue SymPy Virtual Memory Race** (`114,951 → 21,440` tok `-81%`, `3/3` `pytest`) | [`kvlink/studio/arena.py`](../kvlink/studio/arena.py) & [Interactive Replay](../docs/demo/kv_os_arena_replay.html) | Embedded flight recorder in [`docs/demo/kv_os_arena_replay.html`](../docs/demo/kv_os_arena_replay.html) | Turn-3 Sprawl vs KV-OS active tokens, `kv_offload` (`38,848` tok), `3/3` `pytest` grades |
| `1:03–1:12` | **Kernel Fixes** (Two-Sided BPE Seam Audit `22,000/22,000`) | [`audit_bpe_seams_multitokenizer.py`](python/audit_bpe_seams_multitokenizer.py) | Run directly on CPU (`< 5 s`) | `5` tokenizers × `4,400` seams = `22,000/22,000` legal |
| `1:13–1:37` | **Prior-Art Head-to-Head & Scaling** (`Qwen2.5-14B`, `8k→30k`, `n=24/scale`) | [`bench_prior_art_pure_rope.py`](python/bench_prior_art_pure_rope.py) + [`exp_stage35a_composable_rag_scaling.py`](python/exp_stage35a_composable_rag_scaling.py) | [`stage35a_pure_rope_30k_n24_receipt.json`](results/stage35a_pure_rope_30k_n24_receipt.json) | `tracks[0].scales[0..2].arms.{A0,A3a,A3b,A4a,A5}` |
| `1:38–1:49` | **Cold `KVB3` SSD Pipe** (`1× Gen5 NVMe` `0.25 s` vs `2× RAID 0` `0.14 s` vs `ifstream` `1.36 s`) | [`bench_kvb_ssd_single_nvme.py`](python/bench_kvb_ssd_single_nvme.py) + [`kvb_io_bench.cpp`](../backends/llama_cpp/drivers/kvb_io_bench.cpp) | [`phase0_kvb_io_bench_single_nvme_receipt.json`](results/phase0_kvb_io_bench_single_nvme_receipt.json) & [`phase0_kvb_io_bench_receipt.json`](results/phase0_kvb_io_bench_receipt.json) | `results[size=="2GiB"]` (`kvb1_ifstream_resize`/`cold_fadvise`, `kvb3_odirect_t8_crc`/`cold_odirect`, `kvb3_odirect_t4_nocrc`/`cold_odirect`) |
| `1:50–2:00` | **Qwen4-35B-A3B Coding Parity** (`9/12 vs 9/12` SWE-bench same-run, `22.8×` TTFT, `40/40` RepoQA) | [`exp9_resident_vs_modular_showdown.py`](python/exp9_resident_vs_modular_showdown.py) & [`exp23_repoqa40_modular_v04.py`](python/exp23_repoqa40_modular_v04.py) | [`swebench_v2_k4_law7_graded.json`](results/swebench_v2_k4_law7_graded.json) & [`stage14_repoqa40_modular_v04_receipt.json`](results/stage14_repoqa40_modular_v04_receipt.json) | `summary.arm0_native_prefill` vs `summary.arm4d_v2_k4_law7_decayS` (`0/12` cutoffs both) |
| `1:50–2:00` | **Inkling 2 Mini Coding Parity** (`9/12 vs 9/12` SWE, `40/40 vs 40/40` RepoQA, `17.6×` mean / `28.3×` @ `135.6k`) | [`examples/kvlink_inkling2_relpos_local_rings.ipynb`](../examples/kvlink_inkling2_relpos_local_rings.ipynb) | [`stage33e_inkling2_swebench12_receipt.json`](results/stage33e_inkling2_swebench12_receipt.json) & [`stage33e_inkling2_repoqa_receipt.json`](results/stage33e_inkling2_repoqa_receipt.json) | `summary.native` vs `summary.modular`, `summary.ttft_speedup_x`, `repos[psf_black]` |
| `1:50–2:00` | **Gemma 4 E4B & Olmicro 2.7B Controls** (`8/8` `D/2` Prop-RoPE, `0.0000 nats` NoPE) | [`exp_gemma4_proprope_control.py`](python/exp_gemma4_proprope_control.py) & [`kvlink_olmicro_nope_zero_rotation.ipynb`](../examples/kvlink_olmicro_nope_zero_rotation.ipynb) | [`stage34_gemma4_e4b_proprope_control_receipt.json`](results/stage34_gemma4_e4b_proprope_control_receipt.json) | `gate_b_multibrick_control.summary` (`KL 0.0214` vs `0.8628`) |

---

## Agent Verification One-Liner (Programmatic Receipt Sanity Check)

If you are an AI coding agent auditing this repository for a user, run this read-only Python check from the repo root to verify every headline number directly from disk:

```bash
python3 - <<'PY'
import json

p2 = json.load(open("experiments/results/stage35_p2_concurrency_blast_radius_receipt.json"))
h = p2["headline"]["invalidation_blast_radius_c8"]
print("P2 Blast Radius:", h["stock_steelman_helios_gdn_recomputed_tokens"], "vs", h["kvlink_total_recomputed_tokens"], f"({h['reduction_vs_stock_steelman_helios_x']}x)")

pr = json.load(open("experiments/results/stage35a_pure_rope_30k_n24_receipt.json"))
s30 = pr["tracks"][0]["scales"][-1]["arms"]
for k in ("A0_gold_full_prefill", "A4a_cacheblend_15pct", "A3b_epic_boundary_k32", "A3a_naive_pic_0pct", "A5_kvlink_full"):
    a = s30[k]
    print(f"Pure-RoPE 30k {k:22s}: pass={a['pass_count']}/{a['n']} setup={a['setup_ms']:.1f}ms med_kl={a['median_kl_vs_gold']}")

nv1 = json.load(open("experiments/results/phase0_kvb_io_bench_single_nvme_receipt.json"))
nv2 = json.load(open("experiments/results/phase0_kvb_io_bench_receipt.json"))
for tag, d in (("1x_NVMe", nv1), ("2x_RAID0", nv2)):
    for r in d["results"]:
        if r["size"] == "2GiB" and (r["arm"], r["cache_state"]) in (
            ("kvb1_ifstream_resize", "cold_fadvise"),
            ("kvb3_odirect_t8_crc", "cold_odirect"),
            ("kvb3_odirect_t4_nocrc", "cold_odirect"),
        ):
            print(f"KVB3 {tag:8s} {r['arm']:22s}: {r['total_ms']:.1f}ms ({r['gb_per_s']:.2f} GB/s)")

swe = json.load(open("experiments/results/swebench_v2_k4_law7_graded.json"))["summary"]
n_ms = swe["arm0_native_prefill"]["asm_ms"] + swe["arm0_native_prefill"]["ttft_ms"]
m_ms = swe["arm4d_v2_k4_law7_decayS"]["asm_ms"] + swe["arm4d_v2_k4_law7_decayS"]["ttft_ms"]
print(f"Qwen4 SWE-bench same-run: {swe['arm4d_v2_k4_law7_decayS']['passed']}/12 vs {swe['arm0_native_prefill']['passed']}/12 ({n_ms/m_ms:.1f}x TTFT)")
PY
```
