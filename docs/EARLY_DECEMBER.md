# The record of December 2026

> **This is a record, not a description of KVDeck today.** It stood in the README until December 25, 2026. The numbers are from early and middle December. They used older set-ups, and most of them the old rule for storing files (law 10), which [was wrong](journey/how-a-perfect-law-fell.md). Most questions could be answered from one file. A "speedup" here compares stored files with reading everything anew, without an ordinary prompt cache, and leaves out the time for storing the files. We moved the text as it was, with notes where we knew it to be wrong, and did not check every number again. For today's results see [real codebases](journey/real-codebases.md).

Contents: [notes of the tables](#notes-of-the-tables) · [why we built it](#why-kvdeck) · [videos](#videos) · [model families](#model-families) · [benchmarks](#verified-benchmarks) · [the ten laws](#architecture--empirical-engine-laws) · [research update of December 12](#research-update--december-12-2026)

**Codes used below.** `A12d-5M` and the like are names of experiments. *Table 62e* and the like are numbered results in the [technical report](https://matlowai.github.io/KVDeck/). `T0` is the opening text that files were stored behind. `RetconShear` (B10) means replacing or removing loaded text so that the model stops seeing the old version. *Flare* and *Helios* are the same server. *SM120* is NVIDIA's Blackwell generation of workstation and desktop cards.

## Notes of the tables

- **Tables 77 / 85 / 89 (Triple-Crown `.kvcore/` `RetconShear` *(B10)* PI Depth-200 · `605` Events):** **`48/48` (`100.0%`) Strict EM & `0.0%` stale bleed** across `605` events (`601` tombstoned) on `Qwen4-35B-A3B` (**`7.05×`** wave speedup `42.85 → 6.08 s`, `56.85×↓` prompt), Pure Apache-2.0 `google/gemma-4-31B` (**`23.02×`** wave speedup `711.7 → 30.9 s`, **`80/80`** across `D=10..200`, `p = 1.65e-24`), and `google/gemma-4-12B` (**`120.54×`** wave speedup **`3,183.5 → 26.4 s`**, stopping a `216,817`-tok append-only thinking spiral & `25%` bleed; `16/16` Wilcoxon `p = 3.05e-5` on all 3).
- **Tables 76b–c / 81–83 / 88 / 90–92 (Persistent Multi-Room Video World Memory `MiniMax-H3` & `ComfyUI-MAINodes`):** **`70.5 s` 12-clip zero-decay rollout** (`SSIM 0.797 → 0.811`, `+0.558` vs. sliding, `4/4` dual-ghost cleared), **bidirectional `ADD → DELETE` `100%` pass**, **`N = 5` diverse worlds `-99.1%` ghost reduction vs. Full Official `Geiru Best`** (`0.010` vs. `1.045`, `p = 0.000081`, `dz = -7.33`, `5/5` Doorway `p = 0.0208`), and shipped `ComfyUI-MAINodes` hitting **`3.40×`** `Mode 2A` @ `4,096t` (`cos = 0.99944`) + **`Top-8` `1.29×`** Selective DiT Dual-Keystone Pareto sweet spot.
- **Tables 74 / 78 / 84 / 87 / 64 (`Chimera-Qwen4` Audio Immunity, Click-Free `p302` Cure & `441 KB` Self-Gating QSA):** **`Exp X5-v2`** holds **`0.00 pp` bridge degradation through `+6 dB` fan noise** (`93.75%` C1 / `83.33%` C2 SA / `75.0%` unseen VCTK QA == `12B` Oracle, `0.00000000` `gate=0` KL); **`StatefulCausalStreamDecoder`** (`+116.6 dB` SNR, `0` clicks) + **single-speaker `p302` `10.74 dB` expressive cure** (`p = 3.05e-5`, speaker ID `p = 6.28e-7`) + real-room `RT60` reverb (`D10-v3` `93.8%`, `Duplex-JEPA >= 96.26%` Calm `α=0`) + `CH1` `299 ms` (`5.22×`) speculative listening; and **`CH3-v2` `441 KB` Full-Rank Self-Gating QSA `[L15, L19, L23]` Adapter** (**`0.000000` Base-KV KL** across `5,037` unseen tokens, **`G2 = ∞`**, **`+56.0 pp`** untagged steering, **`0` external hooks**).
- **Table 56 (`Hippo-v3` Scattered Micro-Brick Rescue) & `Keystone-KVB`:** `Hippo-v3` hits **`65.62%`** on Prospective v2 — beating `Qwen3-Embedding` Dense-RAG (`62.50%`) at **`-86.89%`** less query prefill (`margin_mode="top_m_vs_median"`, `jepa_gdn_ortho_sym_norm`); `Keystone-KVB` delivers **`0.247 ms`** @ `131k` 3-way FlashDecoding and **`100%` (`16/16`)** zero-shot paraphrase recovery ([`docs/KEYSTONE_KVB_FLASHDECODING_SPEC.md`](KEYSTONE_KVB_FLASHDECODING_SPEC.md)).
- **Interactive CPU Course (12 modules then; [14 lessons](course/README.md) today), `pi-kvdeck` & `$0` HF CPU Space Presets:** Hands-on lessons refreshed to full Tables 62e–92 parity + 12 executable `.ipynb` permutation labs (`<5s` each on CPU, zero `torch`, [`docs/course/README.md`](course/README.md)), zero-npm `pi 1.9.0` extension over loopback HTTP/MCP (`127.0.0.1:18740`, [`pi_extension/README.md`](../pi_extension/README.md); it works with text, stored files are joined in Studio and `kvdeck chat`), 1-env-var Pure Apache-2.0 presets in [`hf_space/`](../hf_space/) for GPU (`olmicro-2.7b-base`) and `$0` Free CPU Spaces (`olmicro-810m/275m`, `Qwen3.5-0.8B`, `Qwen2.5-0.5B`), and standing **`262,144` (`256k`)** thinking-model output allowance (`65,536` hard floor).

## Why KVDeck

Standard LLM serving engines treat the KV cache as a strictly **append-only prefix stream**. Every time an LLM generates a token it draws on that cached context, so editing or removing earlier context invalidates everything after it and forces the GPU to slowly re-ingest the entire suffix. For coding agents and multi-turn workspaces, that creates three structural walls:

1. **Middle edits invalidate everything downstream.** Modifying one file in a `30k–128k`-token workspace forces a full re-prefill of every file after it, or leaves stale old file versions sitting earlier in the transcript where the model still attends to them.
2. **Off-topic turns force lossy compaction.** Removing irrelevant context normally requires summarizing the whole history (`/compact`), losing exact symbols and verbatim details — whereas **KVDeck enables non-destructive context compaction**, selectively evicting unused KV blocks from VRAM to RAM/NVMe while keeping their original cached tensors intact for instant verbatim reload.
3. **Prefix caching breaks when file order changes.** Two agents or branches assembling overlapping subsets of a repo in different orders drop linear prefix-cache hit rate to `0%`.

**KVDeck makes cached context composable rather than append-only.** Source files and conversation episodes are compiled into **KVBricks** (`.kvb` / `KVB2-FP8`) or **L1 Checkpointed Resident Slots**, then linked, moved, patched in place, evicted, or shared across agents of the same workspace (`76–87 ms` host→GPU link / `168 ms` TTFT vs. `3,838 ms` native on the open `llama.cpp` daemon included in this repo; `1.17–1.22 ms` GPU-to-GPU link on the public Flare/Helios SM120 fork) followed by a compact AST/import join-table right before generation. A new file must be compiled behind the files that are already loaded, or look-alike files can hide each other, so a brick belongs to its workspace ([why](journey/how-a-perfect-law-fell.md)). These times are for joining and for the first word, without compiling beforehand.

> **Honest scope:** Separate compilation is *not* mathematically bit-identical to monolithic causal prefill — naive stitching fails badly. In early December KVDeck matched native on `Qwen4-35B-A3B` on small coding sets with 10 empirical laws, of which [one has since fallen](ENGINE_LAWS_STATUS.md), + two-sided `BpeValidPagePadder` (`22,000/22,000 = 100.0%` legal seam-remainder cases across `400` pairs × `11` remainders × `5` tokenizers, [`docs/BPE_SEAM_AUDIT.md`](BPE_SEAM_AUDIT.md)). Link speed is not total end-to-end speedup (single-shot `<think>` generation still dominates; multi-turn edit loops run `2.1×–2.7×` faster end-to-end). Open `llama.cpp` shares compiled bricks in host RAM and copies into VRAM per view (`10–13.5 GB/s`, with an optional `0.947 ms` `sm_120a` CUDA K-shift fast-path on `f16` KV and transparent bit-exact generic fallback on `q8_0`/other GPUs); the public Flare/Helios fork ([`matlowai/hyperflare-inference`](https://github.com/matlowai/hyperflare-inference/tree/archive/kvlink-phase3-v071)) shares physical VRAM pages copy-on-write on `/v1/kv/patch` and copies + MRoPE-shifts ephemeral pages on reordered `/v1/kv/mount` (reclaimed via RAII with `0` leaked pages across multi-brick and overlapping single-brick views, `49/49` Rust tests). Pluggable multi-architecture adapters (`kvlink/arch/`: `RoPE`, `NoPE+GDN`, `RelPos+Local`, `Gemma4`, `Qwen3.5/4`), dense `Qwen3.8-27B` (`6/12`), **`Inkling 2 Mini` (`0` RoPE, `0` GDN, `0` LoRA: `23/23` surgery + exact `9/12 == 9/12` SWE-bench `eval12` at `16.8×` TTFT + `40/40` strict RepoQA up to `135.6k`t at `28.3×` TTFT, [`docs/STAGE33E_INKLING2_CODING.md`](STAGE33E_INKLING2_CODING.md))**, `Olmicro 2.7B` (`0.000000 nats` NoPE), **`Gemma 4 E4B` (`8/8 == 8/8` `D/2` Prop-RoPE control vs `40.3×` NeoX collapse, [`docs/STAGE34_GEMMA4_PROPROPE_CONTROL.md`](STAGE34_GEMMA4_PROPROPE_CONTROL.md))**, and 9 live Colab notebooks are now shipped; broader non-Qwen architectures (DeepSeek MLA+DSA, full SWE-bench-500 scale) remain open tracks ([Issue #3](https://github.com/matlowai/KVDeck/issues/3)).

```text
  [ T0: Warm Anchor (>=512t) ]  ──▶  [ T1: Mounted File / Episode Bricks ]  ──▶  [ T2: Hot Open-Tab ]  ──▶  [ AST Join-Table + Query Tail ]
           pos = 0                          relocated via RoPE in VRAM                 in-place CoW               fresh causal decode
                                                       ▲  │
                                            mount /    │  │  evict
                                            splice     │  ▼  (/v1/kv/evict)
                                            [ Archived Vault (RAM / NVMe) ]
                                            verbatim KVB2-FP8 / .kvb modules
```

## Videos

They were recorded in early December with the old rule. They show how it looks, not how well it answers.

| 1. Flagship Overview (`2:15` · `26.0×` 8-Agent Edit · Pure-RoPE & SSD Receipts) | 2. Whole-Codebase Swap (`1:00` · `Mini-Tetris ↔ Mini-Snake` in `86.2 ms`) |
| :---: | :---: |
| [![Watch KVDeck Flagship Composable Memory Overview](assets/kvlink_flagship_composable_memory_poster.jpg)](https://matlowai.github.io/KVDeck/#hero-race-video) | [![Watch Whole-Codebase Mini-Tetris to Mini-Snake Swap](assets/kvlink_tetris_snake_swap_poster.jpg)](https://matlowai.github.io/KVDeck/#hero-race-video) |
| [▶ Watch in Browser (`1080p`, 9.9 MB)](https://matlowai.github.io/KVDeck/#hero-race-video) · [Direct MP4](https://matlowai.github.io/KVDeck/assets/kvlink_flagship_composable_memory_1080p.mp4) · [Reproduce Every Number](../experiments/REPRODUCE_FLAGSHIP_VIDEO.md) | [▶ Watch in Browser (`1080p`, 5.6 MB)](https://matlowai.github.io/KVDeck/#hero-race-video) · [Direct MP4](https://matlowai.github.io/KVDeck/assets/kvlink_tetris_snake_swap_1080p.mp4) |

## Model families

What was tried on which kind of model, all with the old rule. Which of them work today: [engines](ENGINES.md).

| Architecture | Positional | K-Rot | Layer / State Geometry | KV Brick Weight | KVDeck Fit & Live Receipt Status |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **`Qwen4-35B-A3B`** (`qwen4_gdn_mrope`) | MRoPE (`rot=64`) | Yes | `10` QSA Sparse + `30` GDN | **`10.6 KiB/tok`** FP8 (`10.9` padded) | **Tier-1 Production Reference** — `9/12` SWE-bench, `40/40` RepoQA, live pure-PyTorch & Helios |
| **`Inkling 2 Mini`** (`inkling2_local_relpos`) | Learned RelPos | **No** | `8` Global + `40` Local SWA-1024 (`0` GDN) | **`16.0 KiB/tok`** global FP8 (`~20.5` incl. state) | **Tier-1 Bounded-Local (`0` LoRA)** — **`23/23` (`100%`)** surgery, **exact `9/12 == 9/12` SWE-bench (`16.8×` TTFT; wall/gen mixed)** & **`40/40` strict RepoQA up to `135.6k`t (`28.3×` TTFT)** ([Stage 33E](STAGE33E_INKLING2_CODING.md), [Helios `72381527`](https://github.com/matlowai/hyperflare-inference/tree/archive/feat/arch3-inkling2-arch-profile)) |
| **`Olmicro 2.7B`** (`olmicro_nope_gdn`) | **100% NoPE** | **No** | `6` Global + `24` GDN | **`24.0 KiB/tok`** BF16 (`12.0` FP8) | **Tier-1 Free Colab T4 / HF Space** — `0.000000 nats` NoPE shift, `decay_blend` `0.0053` vs. `3.601 nats` `naive_zero` |
| **`Llama-3-8B` / `Qwen2.5`** (`rope_standard`) | NeoX RoPE | Yes | `32`–`36` Dense Global (`0` GDN) | `128.0 KiB/tok` BF16 (Llama-3) | **Tier-2 Classic RoPE Baseline** — Live 4-failure-mode + 6-lane Rule-Remix notebooks |
| **`Gemma 4` (`E4B` / `12B` / `26B-A4B` / `31B`, Pure Apache-2.0)** (`gemma4_hybrid_prop_rope`) | `D/2`-Stride Prop-RoPE | Yes | Pure SWA + Global + KV-Sharing (`0` GDN, no QSA) | `8.0 KiB` FP8-eq marginal (`E4B`) · **`112.6–450.6 KiB/tok`** (`26B/31B`) | **Live Tier-3 Pure-Attention Control & Triple-Crown `.kvcore/` `RetconShear` *(B10)*** — **`8/8 == 8/8`** on live `gemma-4-E4B-it` (`KL=0.021` vs `0.863` **`40.3×` NeoX collapse**; [`Stage 34`](STAGE34_GEMMA4_PROPROPE_CONTROL.md)) + **`100.0%` EM / `0.0%` stale bleed through `PI Depth 200` (`605` events)** on `google/gemma-4-{12B,31B}` (**`120.54×`** `12B` / **`23.02×`** `31B` wave speedups, `80/80` `D=10..200`, `p=1.65e-24`) + **`A12c-v3` `2M` (`8.0×` beyond `256k` native, `100%` Oracle retention)** ([Apache-2.0](https://gemma.ai/resources/apache-2/)) |

## Verified Benchmarks

*Added December 25, 2026: the llama.cpp and the Flare rows below are different set-ups (other weights, Flare with draft tokens, llama.cpp apparently without). Compare rows of one engine only.*

All benchmarks target **`Qwen4-35B-A3B`** (`30` Gated DeltaNet recurrent layers + `10` QSA sparse attention layers) on `2× RTX PRO 6000 Blackwell 96 GiB`, enforcing a standing **`262,144` (`256k`)** output allowance (**`65,536`** hard floor on all thinking models), official Qwen4 Thinking Mode sampling (`temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`), and full raw `<think>` trace capture. Full per-stage tables and receipts live in [`docs/SCOREBOARD.md`](SCOREBOARD.md).

### Flagship Scale, Memory & Cross-Modal Receipts (December 2026 · Tables 62e–92)

| Track / Table | Workload & Scale | Headline Verified Result | Key Baseline / Control & Exact Stats |
| :--- | :--- | :--- | :--- |
| **`A12d-5M` Ph1** *(T79)* | `18` coupled 3–4-file tasks @ `5,013,504` tok (`4.78×` > `1M`) | **`17/18` (`94.44%`)**, `9/9` Chained, `0.562 ms` Stage-1 | vs. Hop-1 `10/18` (`p = 0.0391`), Blind/Shuf `0/18` (`p = 1.53e-5`), `0/108` cutoffs |
| **`A12d-5M` Ph2** *(T79)* | Live mid-session `.kvcore/` `RetconShear` edit @ `5M` (`0` re-prefill) | **`6/6` (`100.0%`) `v2` pass, `0/6` bleed in `0.867 ms`** | vs. Untombstoned `0/6` pass (`66.7%` stale `v1` bleed, `p = 0.03125`) |
| **`A12c-v3` 3-Seed** *(T62e, T86)* | Cross-family `Qwen4-35B` (`2M+5M`) + `Gemma-4-31B` (`2M`) | **`41/54` (`100.0%` Oracle retention)** across `3` seeds | **`+9/-0`** vs. Hop-1 (`p = 0.00391`), `41/0` vs. Blind/Shuf (`p = 9.09e-13`) |
| **Triple-Crown `RetconShear` D200** *(B10 · T77, T85, T89)* | `PI Depth 200` (`605` events, `601` tombstoned) × `3` models | **`48/48` (`100.0%`) Strict EM & `0.0%` bleed** | `7.05×` `Qwen4-35B` · `23.02×` `Gemma-4-31B` (`80/80` `D=10..200`, `p=1.65e-24`) · **`120.54×`** `Gemma-4-12B` (`3,183.5→26.4 s`, `p=3.05e-5`) |
| **`MiniMax-H3` Video Memory** *(T76b–c, T81–83, T88, T90–92)* | `70.5 s` 12-clip rollout, `ADD→DELETE`, `N=5` worlds + `MAINodes` | **`SSIM 0.797→0.811`**, `100%` `ADD→DELETE`, **`3.40×`** @ `4,096t`, `Top-8` `1.29×` | **`-99.1%` ghost cut vs. Full Official `Geiru Best`** (`0.010` vs. `1.045`, `p = 0.000081, dz = -7.33`, `5/5` Doorway `p = 0.0208`) |
| **`Exp X5-v2` + `CH4` `p302` + `RT60`** *(T74, T84, T87)* | `+6 dB` fan noise, click-free audio out & `RT60` reverb | **`0.00 pp`** fan loss to `+6 dB`, **`+116.6 dB` SNR (`0` clicks)**, **`10.74 dB` `p302` span** | `p302` Wilcoxon `p = 3.05e-5` & ID `p = 6.28e-7`; `D10-v3` `93.8%` clean `RT60`; `Duplex-JEPA >= 96.26%` Calm `α=0` |
| **`CH3-v2` `441 KB` QSA** *(T78)* | Full-rank `[L15, L19, L23]` self-gating adapter on `Qwen4-35B` | **`0.000000` Base-KV KL** (`5,037` unseen tok), **`G2 = ∞`**, **`+56.0 pp`** | `0` external hooks, `0` SGD (FP64 Cholesky), exposes Sparse-MoE discrete router floor (`0.0701` un-gated) |

### External CodeBench Suites

> **What the SWE-bench rows are.** Always the same 12 tasks, six from sympy and six from django. One answer for each, no agent and no tools. The model got the text of the issue and 1 to 13 whole files that we had chosen beforehand. The file to repair was always among them; in 11 tasks it was one file. It did not have to find anything in the project. These are not scores for the SWE-bench leaderboard. Eight or nine of 12 is also a small sample: the differences between the rows can be chance.

| Benchmark | Engine / Configuration | Pass / Exact | Cutoffs | Mean Gen | Prefill / Link | Wall Clock |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SWE-bench Verified** (12 tasks) | `llama.cpp` Native baseline | `9/12` (75%) | `0/12` | `16,476` | `3,838 ms` (1.0×) | `111.9 s` mean · `91.1 s` med |
| **SWE-bench Verified** (12 tasks) | KVDeck L1 Resident v0.4.3 | `9/12` (75%) | `0/12` | `11,984` | `167.5 ms` (22.9×) | `103.6 s` mean · `64.0 s` med |
| **SWE-bench Verified** (12 tasks) | KVDeck Modular `.kvb` (`arm4d_v2`) | `9/12` (75%) | `0/12` | `15,715` | `168.5 ms` (22.8×; `87 ms` link) | `103.6 s` mean · `74.4 s` med |
| **SWE-bench Verified** (12 tasks) | KVDeck Modular v0.4.3 daemon (strict T1) | `8/12` (67%) | `2/12` | `22,835` | `101 ms` compose | `6/6` sympy · `11/12` apply |
| **SWE-bench Verified** (12 tasks) | Flare `WARMIND v2` + Laws #7–#9 *(SM120 fork)* | `9/12` (75%) | `1/12` | `16,735` | `1.1 s` cold PF | `38.0 s` mean · `27.3 s` med |
| **RepoQA Python** (40Q, ≤117.5k) | KVDeck Modular `.kvb` v0.4 | `40/40` exact | `0/40` | `1,027` | `22.4×` (168k t/s) | `473.7 s` (4 compiles + 40Q) |
| **RepoQA Python** (40Q, ≤117.5k) | KVDeck L1 Resident + Law #6 | `39/40` strict | `0/40` | `537` | `65.4×` (476k t/s) | `294.2 s` (4 repos + 40Q) |
| **LongBench v2 Code** (12Q, ≤116.6k) | KVDeck Modular `.kvb` v0.4.2 | `10/12` (83%) | `0/12` | `4,855` | `24.8×` (172k t/s) | `544.4 s` warm · `660.4 s` cold |
| **LongBench v2 Code** (12Q, ≤116.6k) | KVDeck L1 Resident + Law #6 | `9/12` (75%) | `0/12` | `3,866` | `93.5×` (648k t/s) | `654.1 s` vs `790.7 s` Native |

<details>
<summary>Receipt files for External CodeBench table</summary>

- SWE-bench Native & Modular `arm4d_v2`: [`experiments/results/swebench_v2_k4_law7_graded.json`](../experiments/results/swebench_v2_k4_law7_graded.json)
- SWE-bench L1 Resident v0.4.3 (`BpeValidPagePadder`): [`experiments/results/stage23_swebench12_resident_bpe_valid_graded.json`](../experiments/results/stage23_swebench12_resident_bpe_valid_graded.json)
- SWE-bench Modular v0.4.3 daemon: [`experiments/results/stage24_swebench12_modular_v043_bpe_valid_graded.json`](../experiments/results/stage24_swebench12_modular_v043_bpe_valid_graded.json)
- SWE-bench Flare `WARMIND v2`: [`experiments/results/swebench_flare_p0_graded.json`](../experiments/results/swebench_flare_p0_graded.json)
- RepoQA Modular v0.4 & L1 Resident: [`stage14_repoqa40_modular_v04_receipt.json`](../experiments/results/stage14_repoqa40_modular_v04_receipt.json), [`stage9_external_repoqa_40q_showdown.json`](../experiments/results/stage9_external_repoqa_40q_showdown.json)
- LongBench v2 Code Modular v0.4.2 & L1 Resident: [`stage20_lbv2_12q_modular_v042_receipt.json`](../experiments/results/stage20_lbv2_12q_modular_v042_receipt.json), [`stage11_lbv2_12q_showdown.json`](../experiments/results/stage11_lbv2_12q_showdown.json)

</details>

### Scale (`124k–128k`), Live Edits & Resilience

| Workload | Tier / Mechanism | Outcome | Link / Switch Latency | Wall Clock vs. Append-Only | Receipt |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **128.4k Monorepo** (grow/shrink + LoRA) | L1 Resident + Law #6 | `6/6` · `0` leaks | `56–78 ms` (`135.2×`) | `53.2 s` vs `135.7 s` (2.55×) | [`stage6`](../experiments/results/stage6_124k_crown_showdown.json) |
| **124k Monorepo** (`24k` VRAM budget) | Modular `.kvb` Paged + Law #5 | `3/3` · `4.6×` less VRAM | `50.3×` prefill | `34.1 s` vs `90.5 s` (2.65×) | [`stage3`](../experiments/results/stage3_monorepo_100k_scoreboard.json) |
| **8-Turn Stateful OpenAI Chat** (mid-chat edit) | `kvlink/server.py` + L1 Resident | `8/8` (Native `4/8`) | `31.9×` prefill | `45.7 s` vs `94.5 s` (2.07×) | [`stage7b`](../experiments/results/stage7b_multiturn_s2_receipt.json) |
| **10-Wave Edit Stress + Auto-Compaction** | `kvlink/server.py` HTTP | `10/10` · `0` leaks | `58.5 ms` mean TTFT | `638 ms` fast patch | [`stage7a`](../experiments/results/stage7a_10wave_compaction_receipt.json) |
| **Multi-Branch Fork + File Watcher** | Modular `.kvb` + `inotify` | `5/6` · `0` branch leaks | `62.0 ms` switch | `0` shared re-prefills | [`stage5b`](../experiments/results/stage5b_multibranch_watcher_receipt.json) |
| **Online `<think>` Loop-Breaker** | Live `kvlink_daemon.cpp` guard | `4/4` rescues · `0` FP | Caught at tok `48` | `677 ms` vs `65,536t` cutoff | [`stage8b`](../experiments/results/stage8b_online_loop_breaker_receipt.json) |

### Head-to-Head vs. OG UCSB `KVLink5` (Yang et al., NeurIPS 2025 `arXiv:2502.16002`) on `Llama-3.2-3B-Instruct`

*Added December 25, 2026: KVLink5 was trained for at most 10 documents and about 4,000 tokens. The rows with 12 and 24 slots and with 8,000 to 32,000 tokens are outside of that, and each row has only 12 to 50 cases.*

To compare directly on the **exact 3B pure-attention model** Yang et al. trained [`Shiyu-Lab/Llama3B-KVLink5`](https://huggingface.co/Shiyu-Lab/Llama3B-KVLink5) on (pre-flight single-pass vs. cached-reuse exactness verified at **`KL = 1.787e-5 < 1e-3`**), we ran a 4-axis head-to-head against frozen-backbone **KVDeck** ([script](../experiments/python/bench_og_kvlink5_vs_kvdeck.py), [receipt](../experiments/results/stage35b_og_kvlink5_vs_kvdeck_3b_receipt.json), full table in [`docs/SCOREBOARD.md`](SCOREBOARD.md#stage-35b--head-to-head-vs-og-ucsb-kvlink5-yang-et-al-neurips-2025-arxiv250216002-on-llama-32-3b-instruct-gpu-0-pytorch-bf16)):

| Workload (`Llama-3.2-3B-Instruct`, BF16) | Frozen Gold | **KVDeck (Frozen Backbone)** | OG `KVLink5` (Full SFT) | Honest Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **HotpotQA (`N=30`, `M=5`, `<=3.4k`)** | `17/30` (`56.7%`) | **`18/30` (`60.0%`, `31.4 ms`)** | `16/30` (`53.3%`, `33.6 ms`) | Frozen KVDeck beats SFT `KVLink5` (`+6.7 pp`) on its own `<=4k` home turf with zero model training. |
| **5-Doc Code NIAH + 2-Hop (`3.2k`)** | `13/15` (`86.7%`) | **`15/15` (`100.0%`, `34.4 ms`)** | `9/15` (`60.0%`, `34.2 ms`) | **`+40.0 pp`** higher accuracy (`0` cutoffs, beats Gold!) with `0` online link tokens (vs. `25`). |
| **Mid-Bus Edit (`M=5` / `M=20`, `+48t`)** | `10/12` / `11/12` | **`9/12` / `9/12`** (`0` cascaded) | `6/12` / `3/12` (`20` / `95` cascaded) | **`+25.0 pp`** (`M=5`) and **`+50.0 pp`** (`M=20`, `3.0×` accuracy) with zero cascading link-token recompute. |
| **Slot Scaling (`M=12` / `M=24` @ `8k`)** | `12/12` / `11/12` | **`9/12` / `11/12`** *(ties Gold!)* | `5/12` / `4/12` (`60` / `120` link tok) | **`+33.3 pp` / `+58.4 pp`** past `qa_document_num=10`; OG hits hard `M=49` collision & `M=50` vocab OOB crash (`>=128256`). |
| **Context Scaling (`8k` / `16k` / `32k`, `M=8`)** | `16/16` all | **`13/16` / `13/16` / `10/16`** (`0` cutoffs!) | `9/16` / `9/16` / `10/16` | **`+25.0 pp`** at `8k` & `16k` (`10.4×` faster than Gold), and **ties** SFT `KVLink5` at `32k` (`10/16`, `14.8×` faster, `0` cutoffs) after passive Join-Table footer fix (`PR #25`). Across all 10 composable axes: **`110/153` (`71.9%`) vs. `73/153` (`47.7%`, `+24.2 pp`, `9W / 1T / 0L`)**. |
| **General Retention (GSM8K)** | `24/50` *(ours)* | Frozen (`0.0 pp` weight drift) | `30/50` *(ours, `p=0.18`)* · `-6.7 pp` *(paper)* | Single-turn `N=50` was non-significant (`p=0.18`); Yang et al.'s full `1,319`-item Table 2 shows `-6.7 pp` (3B) / `-9.4 pp` (8B) SFT drift. |

## Architecture & Empirical Engine Laws

Naive KV stitching degrades rapidly, on hybrid linear-sparse architectures (such as Qwen4's `30` Gated DeltaNet recurrent layers + `10` QSA sparse attention layers) and, as we know since December 25, [on a model with attention only](journey/other-models.md#december-25-real-files-and-a-wrong-guess). Through controlled ablations documented in [`docs/KVLINK_ENGINEERING_JOURNEY.md`](KVLINK_ENGINEERING_JOURNEY.md) and [`docs/MODULAR_KVBRICKS_GENTIME_ANALYSIS.md`](MODULAR_KVBRICKS_GENTIME_ANALYSIS.md), we wrote down **10 empirical laws** and **4 low-level guards**. Most were measured on one model. Law 10 has since fallen, and the others are waiting to be checked again [model by model](ENGINE_LAWS_STATUS.md):

1. **Warm-Manifold Floor (`>= 512t`, Law #1):** Compile `.kvb` bricks against an in-domain `>= 512`-token Brick 0 rather than cold `pos = 0` to clear Qwen4's `L35–L39` cold-start attention-sink cliff.
2. **Cohesive Whole-File Packing (`4k–8k` bricks, Law #2):** Keep intra-file DeltaNet recurrent state intact; pack small sibling files into cohesive package bricks (`pack_cohesive_files`) rather than splitting mid-AST.
3. **AST + Import Back Join-Table (`~300–600t`, Law #3):** Append a live symbol/import join-table right before `<think>` so QSA pre-fetches cross-file anchors into DeltaNet state, paired with `DECAY_BLEND` (`γ = 0.65`) on modular assembly.
4. **Schema-in-Tail (Law #4):** Place active tool and output schemas in the causal query tail (`S3`), never solely at `pos = 0`.
5. **Micro-File Inline Threshold (`min_brick_tokens = 256`, Law #5):** Route tiny `< 256`-token mutable files directly into the causally fresh `S2` inline tail (`0 ms` edit cost).
6. **Patchable Slot-0 Repo Map (Law #6):** Keep the structural index in a patchable slot (`~95 ms` in-place update) rather than freezing mutable symbols in immutable `T0`.
7. **Single-File Guard (`n_files <= 1`, Law #7):** Omit multi-file repo maps and cross-file join-tables on single-file contexts (`sympy-24562` generation dropped `6.35×`: `52,822 → 8,317` tokens).
8. **Earned-Signal Open-Tab Last Ordering (Law #8):** Rank mounted files strictly by prompt/symbol overlap (`rank_files_by_prompt_overlap`) and mount the hottest `1–2` intact files last before the join-table.
9. **Referential Integrity & Balanced Brick-0 (Law #9):** Derive every path, symbol, and import in Brick 0 and the join-table strictly from the exact mounted brick set, with zero phantom claims.
10. **Immutable `T0` Anchor == Extraction Primer (Law #10):** Compile every independent brick behind the exact immutable Slot-0 workspace anchor (`primer == T0`), guaranteeing zero cascading drift on mid-bus edits, evictions, and variable-length whole-file swaps across `llama.cpp`, Flare/Helios, and PyTorch/`transformers`.
    - **⚠️ Fell on December 22, 2026, on Qwen4-35B-A3B, and since then on the four other models that got the same kind of questions:** Inkling 2 Mini, Muse Glimmer 1.5 30B (a small run), Qwen3.5-4B, and Qwen3-8B, which has [attention only](journey/other-models.md). We keep it here as a record. Bricks compiled behind the same text can hide each other. Studio now compiles each new file behind the files already loaded. [How a law with a perfect score fell](ENGINE_LAWS_STATUS.md).

**Low-Level Guards (A–D):**
- **Explicit CUDA Snapshot Fencing (`llama_synchronize`):** Eliminates async Blackwell stream bleed across `L31–L39` before snapshotting bricks (`4/10 → 9/10` on Stage 4B).
- **Page / Pool Alignment (`kpool = 4`, `64`-tok FP8 pages on Flare):** Align brick lengths to sparse-indexer pooling boundaries (`2.38×` shorter thinking at zero latency cost).
- **BPE-Valid Seam Padding (`BpeValidPagePadder`):** Replaces unmerged `[198, 198]` newline padding with seam-verified tokens (`47×` KL drop; lifted L1 Resident to `9/12` SWE-bench at `1.37×` shorter `MeanGen` than Gold Native).
- **`parse_special = false`:** Prevents literal `<|im_end|>` or `<think>` substrings inside source code from hijacking the KV stream.

## Research update · December 12, 2026

[Can a writer keep working while a file changes?](lab_notes/RELINKING_2026-12-12.md) The [sampling study](../experiments/relink/CONTINUITY.md) found that resuming a request can change an emitted choice even when its recorded scores match. A separate [revision prototype](../experiments/memory_research/direct_edits/PLAN.md) tested recovery of committed file bytes. Preparing reusable KV for a fresh reader while an edit is written remains an open experiment.

[New recall measurements and offline scorer](../experiments/relink/RECALL.md) · [Research priorities and sources](lab_notes/REVISION_RESEARCH_2026-12-12.md)

## Name and attributions

> **Naming & Provenance Note:** Originally published **December 5, 2026** as [`matlowai/KVLink`](https://github.com/matlowai/KVDeck/commit/3962776133bfb1e4ebb04baaed14ed70161b9917) (GitHub Repo ID `1485377239`); renamed **in place** to **`matlowai/KVDeck`** (preserving full commit history, original creation timestamp, and automatic GitHub redirects) to avoid naming collision with Yang et al., *KVLink: Accelerating Large Language Models via Efficient KV Cache Reuse* (NeurIPS 2025, `arXiv:2502.16002`). Internal Python package (`kvlink`), CLI commands (`kvlink-studio`), and C++/CUDA identifiers remain `kvlink` for 100% backward compatibility.

- **Launch Video Attributions:** Voiceover reference: **CSTR VCTK Corpus `p302`** (**CC BY 4.0**). Archmage Penguin bookend cutaways steered locally with [**ComfyUI-Dials**](https://github.com/matlowai/ComfyUI-Dials) + **Pika H3 Flex**. Display HUD accents use **Type Light Sans** (CC0 1.0).
