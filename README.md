# KVLink

**KVLink** is a dynamic linker, Split-Plane Workspace Engine, and Relational Attention Database runtime for LLM KV caches. Instead of re-prefilling static or evolving workspaces from scratch on an append-only turn tape, KVLink compiles files into pre-warmed **KVBricks (`.kvb`)** or **L1 Checkpointed Resident Slots**, links or hot-patches them directly into GPU KV memory in milliseconds, and feeds the model a live **AST-Symbol + Cross-File Import Back Join-Table** right before `<think>` begins.

- **KVLink** — the engine, Split-Plane ECS kernel, OpenAI-compatible HTTP server (`kvlink/server.py`), and dynamic linker across inference backends.
- **KVBricks (`.kvb` / `KVB2-FP8`)** — compact, warm-canonical `Q8_0` (`14.10 KB/tok`) or split-precision `BF16+FP8` KV object modules compiled once and linked on demand.
- **Backends** — backend-agnostic architecture:
  - [`backends/llama_cpp/`](backends/llama_cpp/) — reference `llama.cpp` dual-context daemon (`kvlink_daemon.cpp`, `Qwen4-35B-A3B UD-Q6_K_XL`, `Q8_0` KV).
  - [`docs/FLARE_BACKEND_AND_CROSS_POLLINATION_BLUEPRINT.md`](docs/FLARE_BACKEND_AND_CROSS_POLLINATION_BLUEPRINT.md) — **KVLink × Flare (Helios / Hyperflare)** SM120 Rust/CUDA backend blueprint (`WARMIND-Qwen4-35B-A3B-DUO v2`, `NVFP4 + MXFP8 + FP8 PLE + DFlash2`, `533 tok/s` avg / `804 tok/s` peak decode).

---

## Headline Verified Benchmarks (`Qwen4-35B-A3B`, Hard `>= 65,536` (`64k`) Output Floor)

All benchmarks below enforce **`max_new >= 65,536`**, official `Qwen4-35B-A3B` Thinking Mode sampling (`temp=1.0, top_p=0.95, top_k=20, pres_pen=0.0`), and default-ON full raw `<think>` trace capture on `blackforge` (`2× RTX PRO 6000 Blackwell 96 GiB`).

### 1. External Uncontrolled GitHub CodeBench Trifecta

| Benchmark & Scale | Engine / Tier | Accuracy / Real `pytest` Pass@1 | `64k` Cutoffs | MeanGen | Prefill / Link Speedup | **Full E2E Wall Clock** | Receipt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SWE-bench Verified** (`12` `sympy`+`django` bugs) | `llama.cpp` Native *(Gold)* | `9/12` (`75%`) · `12/12` apply | `0/12` | `16,476` | `1.0×` (`3.84 s`) | `111.9 s` mean · `91.1 s` med | [`swebench_v2_k4_law7_graded.json`](experiments/results/swebench_v2_k4_law7_graded.json) |
| **SWE-bench Verified** (`12` real bugs) | **KVLink Modular `.kvb` `arm4d_v2`** *(`H4` `DECAY_BLEND` + Laws #1–#9)* | **`9/12` (`75%` TIE! `6/6` `sympy`, `12/12` apply!)** | **`0/12`** | **`15,715`** *(`-761t` vs Native)* | **`44.2×` asm / `23.3×` TTFT** (`168.5 ms`) | **`103.6 s` (`1.08×` mean) · `74.4 s` (`1.22×` med!)** | [`swebench_v2_k4_law7_graded.json`](experiments/results/swebench_v2_k4_law7_graded.json) |
| **SWE-bench Verified** (`12` real bugs) | **Flare `WARMIND v2` + KVLink Laws #7/#8/#9** *(`DFlash2` `533 tok/s`!)* | **`9/12` (`75%` TIE! `6/6` `sympy`, `11/12` apply!)** | `1/12` *(down from `3/12`)* | **`16,735`** *(`-29%` vs stock Flare)* | **`4.0×` cold PF** *(`~1.1 s` pre-`.kvb`)* | **`38.0 s` (`2.95×` mean!) · `27.3 s` (`3.33×` med!!)** | [`swebench_flare_p0_graded.json`](experiments/results/swebench_flare_p0_graded.json) |
| **SWE-bench Verified** (`12` real bugs) | **KVLink Tier-1 L1 Resident v0.4.3** *(`BpeValidPagePadder` + `H2` + Laws #6–#8)* | **`9/12` (`75%` EXACT TIE! `6/6` `sympy`, `12/12` apply!!)** | **`0/12`** | **`11,984` (`1.37×`↓) · `7,652` Med (`1.71×`↓ vs Gold!!)** | **`29.1×` e2e** (`223k tok/s`, `167.5 ms` TTFT) | **`103.6 s` mean · `64.0 s` med** *(BEATS 450 W Gold on 250 W GPU 1!)* | [`stage23_swebench12_resident_bpe_valid_graded.json`](experiments/results/stage23_swebench12_resident_bpe_valid_graded.json) |
| **RepoQA Python** (`40Q`, `4` repos up to `117.5k` tok) | **KVLink Modular `.kvb` v0.4** *(`H3` `kpool=4` + `H2` + `H6` Cohesive)* | **`40/40` (`100%` exact · `39/40` strict — BEATS Native `39/40`!)** | **`0/40`** *(Native `1/40`)* | **`1,027.1`** *(`2.25×` shorter than Native `2,312`!)* | **`22.4×` e2e** (`168k tok/s`; `244k` on `black`) | **`473.7 s`** *(4 compiles + 40Q)* | [`stage14_repoqa40_modular_v04_receipt.json`](experiments/results/stage14_repoqa40_modular_v04_receipt.json) |
| **RepoQA Python** (`40Q`, up to `117.5k` tok) | **KVLink Tier-1 L1 Resident + Law #6** | **`39/40` (`97.5%` strict; `10/10` on `117.5k` `black`!)** | **`0/40`** | **`536.9`** *(`1.40×` shorter than Native `750`!)* | **`65.4×` e2e** (`476k tok/s`; **`118×` on `black`!**) | **`294.2 s`** *(4 repos + 40Q)* | [`stage9_external_repoqa_40q_showdown.json`](experiments/results/stage9_external_repoqa_40q_showdown.json) |
| **LongBench v2 Code** (`12Q`, up to `116.6k` tok) | **KVLink Modular `.kvb` v0.4.2** *(`H4` `DECAY_BLEND` + Laws #8/#9 + `H6`/`H3`)* | **`10/12` (`83.3%`!! BEATS Native `9/12`! `6/7` Hard, `4/5` Easy!)** | **`0/12`** | **`4,854.8`** *(shorter than Native `5,188`; `1.68×` lower MaxGen)* | **`24.8×` e2e** (`172k tok/s`, `183.5 ms` compose) | **`544.4 s` warm (`1.45×`) · `660.4 s` cold (`1.20×` faster even cold!!)** | [`stage20_lbv2_12q_modular_v042_receipt.json`](experiments/results/stage20_lbv2_12q_modular_v042_receipt.json) |
| **LongBench v2 Code** (`12Q`, up to `116.6k` tok) | **KVLink Tier-1 L1 Resident + Law #6** | **`9/12` (`75%` tie; `6/7` Hard BEATS Native `5/7`!)** | **`0/12`** | **`3,866`** *(`1.34×` shorter than Native `5,188`!)* | **`93.5×` e2e** (`648k tok/s`; peak **`1.18M`**!) | **`654.1 s` vs `790.7 s` (`1.21×` faster even cold!)** | [`stage11_lbv2_12q_showdown.json`](experiments/results/stage11_lbv2_12q_showdown.json) |

### 2. Live Coding-Workspace, Scale (`128k`), Multi-Branch & Resilience Receipts

| Milestone | Engine Configuration | Result | Speedup / Latency | Gate-1 Bit-Exact | Receipt |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Stage 6 (`128.4k` Python+C++ Monorepo + GROW/SHRINK + LoRA)** | Tier-1 L1 Resident + Law #6 | **`6/6` (`100%`)**, `0` leaks, `0` cutoffs | **`135.2×` query PF** (`56–78 ms` TTFT) · **`2.55×` faster full wall** (`53.2 s` vs `135.7 s`) · `1.03×` Native MeanGen | YES (`0xf4e50c60e583c61b`) | [`stage6_124k_crown_showdown.json`](experiments/results/stage6_124k_crown_showdown.json) |
| **Stage 3 v2 (`124k` Monorepo `pytest` + Spec Shift)** | Tier-2 Modular `.kvb` Paged `24k` + Law #5 | **`3/3` (1-shot!)**, `0` leaks, `4.6×` less VRAM | **`50.3×` PF** · **`2.65×` faster full wall** (`34.1 s` vs `90.5 s`) | YES | [`stage3_monorepo_100k_scoreboard.json`](experiments/results/stage3_monorepo_100k_scoreboard.json) |
| **Stage 7A (`10`-Wave Stress + `slot_overflow` Auto-Compaction)** | `kvlink/server.py v0.3` HTTP | **`10/10` (`100%`)**, `2` transparent compactions, `0` leaks | `58.5 ms` mean TTFT · `638 ms` mean fast patch | YES (`0x97d85e04b53577d5`) | [`stage7a_10wave_compaction_receipt.json`](experiments/results/stage7a_10wave_compaction_receipt.json) |
| **Stage 7B (8-Turn Stateful `S2` OpenAI Chat + Mid-Chat Patch)** | `POST /v1/chat/completions` + L1 Resident | **`8/8` (`100%`)** *(Native `4/8`)*, `0` cutoffs | **`31.9×` PF** · **`2.07×` faster wall** (`45.7 s` vs `94.5 s`) · `1.55×` shorter MeanGen | YES | [`stage7b_multiturn_s2_receipt.json`](experiments/results/stage7b_multiturn_s2_receipt.json) |
| **Stage 5B (`WorkspaceFileWatcher` + `O(1)` Multi-Branch Fork)** | Tier-2 Modular `.kvb` + Watcher | Watcher **PASS** · `5/6` turns · `0` cross-branch leaks | **`62.0 ms` branch switch** · `0` shared re-prefills | YES (`0x9f8daf82b3011d1d`) | [`stage5b_multibranch_watcher_receipt.json`](experiments/results/stage5b_multibranch_watcher_receipt.json) |
| **Stage 8 & 8B (Online C++ `<think>` Loop-Breaker)** | Live 10-gram`×4` detector in `kvlink_daemon.cpp` | **`4/4` normal (`0` FP) · `4/4` live rescues!** (`8/9` vs `2/9` control) | Caught at **token `48`** (`677 ms` = **`~930×` faster** than `65,536` cutoff!) | YES | [`stage8b_online_loop_breaker_receipt.json`](experiments/results/stage8b_online_loop_breaker_receipt.json) |
| **Stage 17A/17B/19 (Zero-Leakage OOD No-MoE Glue DPO LoRA)** | `36.91 MiB` `r=8` No-MoE adapter (`41` RepoQA+LBv2 pairs) | **`6/6` (`100%`)** OOD SWE-bench A/B at `s=0.75` (`-16.8%` MedGen); `MaxGen -20.9k` on full `12/12` (`6/12` → `s=0.35` sweep live!) | **`13.6 ms` preload**, zero KV drift | YES (`18/18` + `12/12`) | [`stage17b_glue_lora_ood_ab_receipt.json`](experiments/results/stage17b_glue_lora_ood_ab_receipt.json) |
| **Stage 18 (`kvlink-daemon` v0.4.2 Modular `.kvb` `H4+Law #9`)** | `H4` `DECAY_BLEND` + Law #9 Balanced B0 in daemon | **`7/12` T1 (`+33.3 pts` vs Stage 16) · `8/12` w/ `~134 ms` 1-retry (ties Native!)** | **`100.1 ms` compose** · **`7,358.5` MedGen** (`117k tok/s`) | YES | [`stage18_swebench12_modular_decay_blend_law9_graded.json`](experiments/results/stage18_swebench12_modular_decay_blend_law9_graded.json) |

---

## The 9 Empirical KVLink Engine Laws (+ 3 Low-Level Guards)

1. **Law #1 (Warm-Manifold Floor `>= 512t`):** Compile `.kvb` bricks against an in-domain `>= 512t` Brick 0 (never cold `pos = 0`, never off-domain prose inside live visible Brick 0) to clear Qwen4's `L35–L39` QSA cold-start cliff.
2. **Law #2 (Whole-File / Cohesive `4k–8k` Bricks, `H6`):** Preserve intra-file Gated DeltaNet `S` (`30/40` layers); pack small sibling files into cohesive `4k–8k` package bricks (`pack_cohesive_files`), never split mid-AST.
3. **Law #3 (Rich AST-Symbol + Import Back Join-Table Binder + `[STALE]` Flags, `H2`):** Decode a compact `~300–600t` Join-Table right before `<think>` to pre-fetch cross-file symbol anchors via QSA into DeltaNet `S` (paired with `H4` `DECAY_BLEND` `γ = 0.65` on multi-file modular assembly).
4. **Law #4 (`Schema-in-Tail`):** Keep active output/tool contracts in `S3`/tail with positive phrasing, never only at `pos = 0`.
5. **Law #5 (`min_brick_tokens = 256`):** Route `< 256t` / `< 1,024`-char hot micro-files to the causally-fresh `S2` Inline Tail (`0 ms` edit latency, zero newline-void islands).
6. **Law #6 (Patchable Slot-0 `__repo_map__`):** Never freeze mutable symbol maps in immutable `T0`; patch Slot 0 in-place (`~95 ms`) on every edit or auto-compaction.
7. **Law #7 (Single-File Guard `n_files <= 1`, `H5`):** Skip Slot-0 `__repo_map__`, multi-file Brick 0, and Cross-File Back Join-Table on single-file contexts (`sympy-24562` dropped **`6.35×`**: `52,822 → 8,317` tok!).
8. **Law #8 (Earned-Signal "Open-Tab Last" Ordering, Zero Oracle):** Rank mounted files strictly by lexical/symbol overlap with the prompt or open tabs (`rank_files_by_prompt_overlap`) and mount the hottest `1–2` intact files LAST (`2/4 → 4/4` apply on edge cases, `-28%` Pass MeanGen on SWE-bench!).
9. **Law #9 (Referential Integrity & Balanced Brick-0 / Anti-Contradiction Guard):** Every path, symbol, and import in Brick 0 & Back Binder must derive strictly from the *exact* currently mounted brick set, evenly balanced across all files (tight `~550–680t` Brick 0, zero phantom claims).
- **Low-Level Guards A–C:** (A) Explicit `llama_synchronize(ctx)` / CUDA fence before every brick snapshot (eliminates Blackwell async `L31–L39` stream bleed); (B) **`H3` `kpool = 4` (`len % 4 == 0`, `64`-tok page alignment on Flare)** (`2.38×` shorter thinking at `0 ms` cost); (C) **`parse_special = false`** on all repo source files & binders (prevents literal `<|im_end|>`/`<think>` strings in code from hijacking the KV plane).

---

## Repository Map & Deep-Dive Docs

- **[`ROADMAP.md`](ROADMAP.md)** — **Public Roadmap, Contributor Tracks ("Help Wanted"), & Moonshots:** Tier-3 Optane/NVMe QSA demand paging (`64 B/tok` VRAM + TBW guardrail), Speculative Shadow Golden Rebase, Inline `<think>` `<kv_fetch>` & Dead-Branch Rewind, `KVDelivery` subagent IPC, `vLLM`/`SGLang`/`MLX` ports, precompiled `.kvb` registries, and Architecture #2 validation.
- **[`docs/CROSS_BACKEND_CONTRACT.md`](docs/CROSS_BACKEND_CONTRACT.md)** — **Cross-Backend Interface & Coordination Contract (`llama.cpp` ↔ `Flare/Helios`):** shared Python/HTTP/RPC contract, 9-Law parity, reporting standard, and append-only changelog.
- **[`docs/KVLINK_ENGINEERING_JOURNEY.md`](docs/KVLINK_ENGINEERING_JOURNEY.md)** — Full chronological arXiv research narrative: all 9 Laws, forensic failure autopsies, Tier-3 QSA Optane/NVMe Block Paging (`64 B/tok` VRAM indexer + SSD TBW endurance guardrail), Shadow Golden Rebase, and Mid-`<think>` KV Surgery/Rewind.
- **[`docs/FLARE_BACKEND_AND_CROSS_POLLINATION_BLUEPRINT.md`](docs/FLARE_BACKEND_AND_CROSS_POLLINATION_BLUEPRINT.md)** — Complete `KVLink × Flare (Helios/Hyperflare)` backend blueprint (`KVB2-FP8` split-precision `.kvb`, `88×` smaller `GDNRecords` Dead-Branch Rewind, `~46 ms` Shadow Golden Rebase, `WARMIND DUO` `core_parameters`, `G0–G5` verification gates).
- **[`docs/MODULAR_KVBRICKS_GENTIME_ANALYSIS.md`](docs/MODULAR_KVBRICKS_GENTIME_ANALYSIS.md)** — Deep `qwen4exp.cpp` mechanistic audit (`H1–H6`), `arm4d_v2` `DECAY_BLEND` `9/12` (`75%`) modular breakthrough, and Flare Phase 0 `2.95×/3.33×` E2E proof.
- **[`docs/SCOREBOARD.md`](docs/SCOREBOARD.md)** & **[`docs/lab_notes/`](docs/lab_notes/)** — Permanent per-stage A/B telemetry tables & archived raw Dec 5–6 sprint lab notebooks (`OVERNIGHT_LOG.md`, `MORNING_BRIEFING_2026-12-06.md`).
- **[`docs/RFC_SPLIT_PLANE_ENGINE.md`](docs/RFC_SPLIT_PLANE_ENGINE.md)** & **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Split-Plane ECS architecture, `.kvb` contract, and backend adapter spec.
- **[`kvlink/`](kvlink/)** — Production Python runtime (`ecs.py`, `systems.py`, `join_table.py` [all 9 Laws + `CuratorPolicy`], `client.py`, `watcher.py`, `server.py` OpenAI `/v1/chat/completions` + `/kvlink/resident/{open,open_dir,sync_dir,patch,step}` + `/kvlink/workspace/*`) + zero-GPU unit tests ([`tests/test_kvlink_unit.py`](tests/test_kvlink_unit.py) — `8/8` PASS).
- **[`backends/llama_cpp/`](backends/llama_cpp/)** — Reference `llama.cpp` backend patch, engine, and stateful dual-context daemon (`daemon/kvlink_daemon.cpp` with `H4 DECAY_BLEND` + `H3 kpool=4` + `BpeValidPagePadder` + online `severe_only` loop-breaker).
- **[`experiments/`](experiments/)** — Reproducible Python benchmark harnesses (`exp1`–`exp36`, `build_kvlink_glue_dpo_v3_dataset.py`) and verified JSON receipts (`experiments/results/`).
- **[`docs/index.html`](docs/index.html)** — Self-contained GitHub Pages technical report & interactive benchmark showcase (`https://matlowai.github.io/KVLink/`).

---

## License & Citation

- **Code:** Dual-licensed under **[Apache License 2.0](LICENSE-APACHE)** or **[MIT License](LICENSE-MIT)**, at your option. See [NOTICE](NOTICE) and [CONTRIBUTING.md](CONTRIBUTING.md).
- **Technical Writeups, Reports & Figures (`docs/`):** Licensed under **CC-BY-4.0**.

If you use KVLink, KVBricks (`.kvb` / `KVB2-FP8`), the 9 Empirical Engine Laws, or the `[198, 198]` BPE-valid page/slack padding discovery in your work, please cite:

```bibtex
@software{matlowai2026kvlink,
  author       = {Dylan (matlowai)},
  title        = {{KVLink: Dynamic Linking, Split-Plane Workspace Memory, and BPE-Valid Modular KV Bricks for Hybrid Linear-Sparse LLMs}},
  year         = {2026},
  version      = {0.4.3},
  url          = {https://github.com/matlowai/KVLink},
  note         = {Technical Report: https://matlowai.github.io/KVLink/}
}
```
