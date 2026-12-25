# KVDeck

**Composable, random-access virtual memory for LLM context — editable, relocatable KV-cache blocks with non-destructive context compaction.**

**To try it you need a model server that is already running** (llama.cpp, Ollama, vLLM, ...). KVDeck is not a model and does not include one. You also need Python 3.11 or newer.

**I have no server** (Linux x86-64, CPU is enough, about 0.5 GB of downloads):

```bash
# Terminal 1: llama.cpp's prebuilt server (25 MB). The first start also downloads a small model (400 MB).
curl -LO https://github.com/ggml-org/llama.cpp/releases/download/b13642/llama-b13642-bin-ubuntu-x64.tar.gz
tar xzf llama-b13642-bin-ubuntu-x64.tar.gz
./llama-b13642/llama-server -hf bartowski/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M --port 8080

# Terminal 2
python3 -m venv .venv && . .venv/bin/activate     # Debian/Ubuntu: apt install python3-venv
pip install "git+https://github.com/matlowai/KVDeck.git"
echo "The code word is MARIGOLD." > notes.txt
kvdeck chat --no-tools -p @notes.txt "What is the code word?"
```

A model this small only shows that the pieces work. Other systems: take the matching file from [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases).

**I have a server:** install as above, then

```bash
kvdeck chat                                   # looks on the usual ports (llama.cpp 8080, Ollama 11434, vLLM 8000, ...)
kvdeck chat --backend http://127.0.0.1:8080   # or say where it is; `-p @file "question"` asks once
kvlink-studio --adapter openai --backend http://127.0.0.1:8080 --workspace .   # web page on http://127.0.0.1:8770
```

`--no-tools` above stops the model from reading, editing or running anything; without it `kvdeck chat` can do all three in the current folder. More commands: [Quickstart](docs/QUICKSTART_PI_AND_CHIMERA.md).

**With a Qwen 4 model of your own, switch on its draft tokens (MTP).** It writes several tokens at a time with them, and most servers need to be told. From the servers' own pages for Qwen4-35B-A3B (December 24, 2026): [vLLM](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) `--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'`; [SGLang](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) `--speculative-algorithm NEXTN` with 3 steps and 4 draft tokens (or DFlash2). For llama.cpp, [Unsloth](https://unsloth.ai/docs/models/qwen4) names `--spec-type draft-mtp --spec-draft-n-max 2`. Flare uses the ones in its model file unless you start it with `--mtp-draft-tokens 0`.

[![Open In Colab — Mid-Bus Yoink](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matlowai/KVDeck/blob/main/examples/kvlink_midbus_yoink_playground.ipynb)
[![Technical Report & Videos](https://img.shields.io/badge/Live_Showcase_%26_Videos-matlowai.github.io%2FKVDeck-2563eb?logo=githubpages)](https://matlowai.github.io/KVDeck/)
[![Technical Report Preview PDF](https://img.shields.io/badge/Technical_Report_(Preview_Draft)-PDF_(38pp)-059669?logo=adobeacrobatreader)](docs/papers/kvdeck_technical_report_preview.pdf)
[![Hugging Face Adapters](https://img.shields.io/badge/Hugging_Face-MATLOWAI%2FKVDeck-f59e0b?logo=huggingface)](https://huggingface.co/MATLOWAI/kvlink-glue-dpo-qwen4-35b-a3b)

[Quickstart: `kvdeck chat` & Chimera Chat](docs/QUICKSTART_PI_AND_CHIMERA.md) · [Modular Seam Packs RFC](docs/SEAM_PACKS_RFC.md) · [Convergence Timeline](docs/CONVERGENCE_AND_ATTRIBUTION.md) · [Clean-Room & Licensing](docs/CLEAN_ROOM_AND_LICENSING.md) · [12-Module CPU Course (`M00–M11`)](docs/course/README.md) · [`pi-kvdeck` + `kvdeckd`](pi_extension/README.md) · [`Keystone-KVB`](kvlink/keystone_kvb.py) · [HF Space (`$0` CPU / ZeroGPU)](hf_space/README.md) · [Watch Launch Videos & Technical Report](https://matlowai.github.io/KVDeck/) · [Read Technical Report Preview PDF (`38 pp`, seeking review)](docs/papers/kvdeck_technical_report_preview.pdf) · [6-Cell Colab Playground](examples/kvlink_midbus_yoink_playground.ipynb) · [KVDeck Studio](studio/) · [Multi-Arch `kvlink/arch/`](kvlink/arch/) · [Roadmap](ROADMAP.md) · [Architecture](docs/ARCHITECTURE.md) · [Scoreboard](docs/SCOREBOARD.md)

## Our journey so far

We compile each file into a **memory brick**, a stored piece of the model's KV cache, and join bricks in place of rereading everything. It was fast from the start. On December 22, 2026 we found that our tenth law, the one with a perfect score, was wrong: bricks that all start from the same text can hide each other. Four look-alike files, 1,600 tokens each, Qwen4-35B-A3B, thinking off, one run over 8 sets: the old law got 8 of 32 values right, normal reading 32 of 32. Compiling each new file behind the files already loaded brought it back to 32 of 32. It also ties a brick to its workspace. Bricks that need nothing from their neighbours are still open.

**[Read the short story (5 minutes)](docs/journey/README.md)**, or go deeper:

- [How a perfect law fell](docs/journey/how-a-perfect-law-fell.md), and the wrong suspect we announced first
- [How to test memory bricks](docs/journey/how-to-test-memory-bricks.md): 15 rules, useful for any system that reuses a KV cache
- [Inside a brick](docs/journey/inside-a-brick.md): the content stays, the file's name gets lost
- [Other models](docs/journey/other-models.md): Muse and Inkling show the same fault
- [Bricks on real codebases](docs/journey/real-codebases.md): seven whole projects, files swapped in from RAM and edited. KVDeck now 996 of 1,080, normal reading 1,008 (at most 24,000 tokens loaded, the server asked directly by our test script)
- [The echo chain](docs/journey/echo-chain.md): how little a brick must know of its neighbours (work in progress)
- [Our bricks and LMCache's CacheBlend](docs/journey/cacheblend.md): 508 and 413 of 560, normal reading 529. With a known problem of its mask repaired, CacheBlend gets 508 too
- [What did not work](docs/journey/what-did-not-work.md)
- [KV cache as RAM](docs/journey/kv-cache-as-ram.md): what is open, and earlier work by others

Most numbers and recordings further down are from early December. They used the old law and mostly questions that one file could answer.

## Words used below

- **KV cache:** what a model has already worked out about the text it read. A **brick** is that, stored for one file (`.kvb` is its file format). **Hydration** is loading bricks from disk back into GPU memory.
- **T0:** the opening text bricks are compiled behind. **Law:** a measured rule for joining bricks. **Table 62e** and the like: numbered results in the technical report.
- **RetconShear (B10):** replacing or removing text that is already loaded, so that the model stops seeing the old version.
- **Chimera:** our voice and audio add-ons. Its **organs** are small extra parts attached to a model without retraining it ([stack map](#project-chimera-end-to-end-stack-map-active-research-alpha)).
- **Flare / Helios** ([`hyperflare-inference`](https://github.com/matlowai/hyperflare-inference)): our server fork that can mount bricks directly. **SM120 / Blackwell:** NVIDIA's current workstation GPUs.
- Codes such as `A12d-5M` are our experiment names.

## What's New (December 2026 · `v0.5.2`)

- **`kvdeck chat` no longer mixes up similar files (December 23).** Until then it kept every file as a memory brick of its own, and files of the same kind could hide each other; Studio did not have this fault. Now each file is compiled behind the files already loaded, as in Studio. Asked through the chat on Qwen4 with [our Flare fork](https://github.com/matlowai/hyperflare-inference): of 60 questions on real settings files the old chat had 25 right, the new one 59, normal reading 58. [More numbers](docs/journey/real-codebases.md#the-terminal-chat). A file that no longer fits beside the loaded ones is now simply not loaded, with one line that says so, and a file that was set aside with `/yoink` comes back without an error. A line that you delete also leaves the stored beginnings of the other loaded files, a few seconds later while the chat waits for you, and similar files that never read each other are then compiled again, as in Studio.
- **Please update (December 22):** until then, Studio's chat sent every message to the model as one line. Line breaks and indentation were lost, so questions about pasted code, tracebacks or YAML got poor answers. In a small test with pasted code (24 questions, Qwen4), 3 were right before the repair and 21 after it. The same day brought [repairs for quoting after a file leaves](docs/journey/how-a-perfect-law-fell.md#when-a-file-leaves). It also brought a repair for [files that never met](docs/journey/how-a-perfect-law-fell.md#files-that-never-met): look-alike settings files that were loaded at different times could be mixed up. And Forget now also holds when it is pressed while another file is still being read. Before, the forgotten text could stay behind in that file's stored front. If you may have done that (not with Flare as the server), update, load the file once more and press Forget again. The newest repair is about edits: when a file and a part of it were loaded, or a file was taken out, changed and put back, the model could still get the old text. And saving, committing, splitting or undoing in Studio rewrote every line of a file with Windows line ends or bytes that are not UTF-8. Now lines that nobody changed stay exactly as they were. The terminal program does not have this repair yet. And a second cut from an editor could hit the wrong place and still say ok. Now nothing is cut unless the marked text stands there. If you cut more than one passage out of a file before this update, load the file again and make the cuts once more.
- **Cutting a passage out of a loaded file** (`excise`) now holds: models do not get it when the file is loaded again, edited here or in another program, restored from a saved set, or when you switch conversations. If the cut lines themselves are edited, the changed lines stay out too, and Memory Lab says so with a button to take the cut back. The cut also goes along when the file or its folder gets another name, or is copied, outside KVDeck. Cuts belong to the project folder: if you rename the folder, make them again. A cut hides the passage and its changed lines, not the same thing said elsewhere, and the text is still in the file: a command that a coding run starts can print it. For something that a model must never see, take it out of the file or block the whole file with a deny rule under Guardrails. `kvdeck chat` and `kvdeckd` keep cuts and deny rules too. If the place of a cut cannot be found there, the file is not loaded, and you decide in Studio.
- **A line you delete leaves the stored beginnings of other files too.** Files are compiled one behind the other, so the old text of an edited file used to stay in the store of the files behind it until three changes had come together. Now the next answer comes as before, and right after it those files are compiled again quietly, one at a time, so a question that comes meanwhile waits for one file at most; if you close KVDeck before that, the old text stays in its state folder until you open it again. Undo keeps the old text of a file in memory, at most until you close KVDeck; Forget removes it there too.
- **Tables 79 / 62e / 86 (`A12d-5M-DynamicEdit` & Cross-Family `A12c-v3` — `4.78×` Beyond `1M` Native):** **`17/18` (`94.44%`)** across 18 coupled 3–4-file reasoning tasks at **`5,013,504` tokens** (`9/9` Chained Multi-Hop, `0.562 ms` blind Stage-1, `1,719.9 tok/s`, `0/108` cutoffs, `p = 0.0391` vs. Hop-1) + **`0.867 ms` live mid-session `.kvcore/` `RetconShear` *(B10)* contract edit at `5M` with ZERO `5M` re-prefill** (**`6/6 = 100%` `v2` pass & `0/6` bleed** vs. `0/6` untombstoned `66.7%` bleed, `p = 0.03125`) + **Cross-Family 3-Seed `A12c-v3` (`Qwen4-35B` + `Gemma-4-31B`)**: **`41/54` (`100.0%` Oracle retention)**, `+9/-0` vs. Hop-1 (`p = 0.00391`, `0/270` cutoffs; building on `10/10 = 100%` `A11c-Code5M` verbatim recall).
- **Tables 77 / 85 / 89 (Triple-Crown `.kvcore/` `RetconShear` *(B10)* PI Depth-200 · `605` Events):** **`48/48` (`100.0%`) Strict EM & `0.0%` stale bleed** across `605` events (`601` tombstoned) on `Qwen4-35B-A3B` (**`7.05×`** wave speedup `42.85 → 6.08 s`, `56.85×↓` prompt), Pure Apache-2.0 `google/gemma-4-31B` (**`23.02×`** wave speedup `711.7 → 30.9 s`, **`80/80`** across `D=10..200`, `p = 1.65e-24`), and `google/gemma-4-12B` (**`120.54×`** wave speedup **`3,183.5 → 26.4 s`**, stopping a `216,817`-tok append-only thinking spiral & `25%` bleed; `16/16` Wilcoxon `p = 3.05e-5` on all 3).
- **Tables 76b–c / 81–83 / 88 / 90–92 (Persistent Multi-Room Video World Memory `MiniMax-H3` & `ComfyUI-MAINodes`):** **`70.5 s` 12-clip zero-decay rollout** (`SSIM 0.797 → 0.811`, `+0.558` vs. sliding, `4/4` dual-ghost cleared), **bidirectional `ADD → DELETE` `100%` pass**, **`N = 5` diverse worlds `-99.1%` ghost reduction vs. Full Official `Geiru Best`** (`0.010` vs. `1.045`, `p = 0.000081`, `dz = -7.33`, `5/5` Doorway `p = 0.0208`), and shipped `ComfyUI-MAINodes` hitting **`3.40×`** `Mode 2A` @ `4,096t` (`cos = 0.99944`) + **`Top-8` `1.29×`** Selective DiT Dual-Keystone Pareto sweet spot.
- **Tables 74 / 78 / 84 / 87 / 64 (`Chimera-Qwen4` Audio Immunity, Click-Free `p302` Cure & `441 KB` Self-Gating QSA):** **`Exp X5-v2`** holds **`0.00 pp` bridge degradation through `+6 dB` fan noise** (`93.75%` C1 / `83.33%` C2 SA / `75.0%` unseen VCTK QA == `12B` Oracle, `0.00000000` `gate=0` KL); **`StatefulCausalStreamDecoder`** (`+116.6 dB` SNR, `0` clicks) + **single-speaker `p302` `10.74 dB` expressive cure** (`p = 3.05e-5`, speaker ID `p = 6.28e-7`) + real-room `RT60` reverb (`D10-v3` `93.8%`, `Duplex-JEPA >= 96.26%` Calm `α=0`) + `CH1` `299 ms` (`5.22×`) speculative listening; and **`CH3-v2` `441 KB` Full-Rank Self-Gating QSA `[L15, L19, L23]` Adapter** (**`0.000000` Base-KV KL** across `5,037` unseen tokens, **`G2 = ∞`**, **`+56.0 pp`** untagged steering, **`0` external hooks**).
- **Table 56 (`Hippo-v3` Scattered Micro-Brick Rescue) & `Keystone-KVB`:** `Hippo-v3` hits **`65.62%`** on Prospective v2 — beating `Qwen3-Embedding` Dense-RAG (`62.50%`) at **`-86.89%`** less query prefill (`margin_mode="top_m_vs_median"`, `jepa_gdn_ortho_sym_norm`); `Keystone-KVB` delivers **`0.247 ms`** @ `131k` 3-way FlashDecoding and **`100%` (`16/16`)** zero-shot paraphrase recovery ([`docs/KEYSTONE_KVB_FLASHDECODING_SPEC.md`](docs/KEYSTONE_KVB_FLASHDECODING_SPEC.md)).
- **12-Module Interactive CPU Course (`M00–M11`), `pi-kvdeck` & `$0` HF CPU Space Presets:** Hands-on lessons refreshed to full Tables 62e–92 parity + 12 executable `.ipynb` permutation labs (`<5s` each on CPU, zero `torch`, [`docs/course/README.md`](docs/course/README.md)), zero-npm `pi 1.9.0` extension over loopback HTTP/MCP (`127.0.0.1:18740`, [`pi_extension/README.md`](pi_extension/README.md); it works with text, stored files are joined in Studio and `kvdeck chat`), 1-env-var Pure Apache-2.0 presets in [`hf_space/`](hf_space/) for GPU (`olmicro-2.7b-base`) and `$0` Free CPU Spaces (`olmicro-810m/275m`, `Qwen3.5-0.8B`, `Qwen2.5-0.5B`), and standing **`262,144` (`256k`)** thinking-model output allowance (`65,536` hard floor).

## Watch & Try KVDeck in 60 Seconds

| 1. Flagship Overview (`2:15` · `26.0×` 8-Agent Edit · Pure-RoPE & SSD Receipts) | 2. Whole-Codebase Swap (`1:00` · `Mini-Tetris ↔ Mini-Snake` in `86.2 ms`) |
| :---: | :---: |
| [![Watch KVDeck Flagship Composable Memory Overview](docs/assets/kvlink_flagship_composable_memory_poster.jpg)](https://matlowai.github.io/KVDeck/#hero-race-video) | [![Watch Whole-Codebase Mini-Tetris to Mini-Snake Swap](docs/assets/kvlink_tetris_snake_swap_poster.jpg)](https://matlowai.github.io/KVDeck/#hero-race-video) |
| [▶ Watch in Browser (`1080p`, 9.9 MB)](https://matlowai.github.io/KVDeck/#hero-race-video) · [Direct MP4](https://matlowai.github.io/KVDeck/assets/kvlink_flagship_composable_memory_1080p.mp4) · [Reproduce Every Number](experiments/REPRODUCE_FLAGSHIP_VIDEO.md) | [▶ Watch in Browser (`1080p`, 5.6 MB)](https://matlowai.github.io/KVDeck/#hero-race-video) · [Direct MP4](https://matlowai.github.io/KVDeck/assets/kvlink_tetris_snake_swap_1080p.mp4) |

### Try It Live Right Now — 9 Multi-Model & KV-OS Concept Notebooks (Zero Custom C++ Required)

> These notebooks are from early December and use the old recipe, every brick behind the same `T0`. They work with the files they come with. With look-alike files, bricks made this way [can hide each other](docs/journey/how-a-perfect-law-fell.md).

All 9 notebooks include verified embedded outputs and auto-bootstrap `KVDeck` in Google Colab. Each notebook is badged by **visitor hardware tier** so free-tier `$0` Colab CPU/T4 (`15 GB`) users never hit an OOM:

| # | Notebook & Architecture | Visitor Hardware Tier | What You Run & Embedded Receipt | Launch |
| :-: | :--- | :--- | :--- | :---: |
| **1** | [**Mid-Bus Yoink Playground**](examples/kvlink_midbus_yoink_playground.ipynb)<br/><sub>Dense RoPE (`Qwen2.5-3B` / `Llama-3-8B`)</sub> | **Free Colab T4** (`15 GB`, ungated) | Mount 4 bricks behind `T0`, edit Slot #2 (`SPRING20 → FLASH50`), **yoink to CPU RAM** (*"NOT MOUNTED"*), DMA-reload (`0` prefill), Ugly-Twin RoPE KL check. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matlowai/KVDeck/blob/main/examples/kvlink_midbus_yoink_playground.ipynb) |
| **2** | [**Parallel KV-Remix Rule Classifiers**](examples/kvlink_parallel_rule_classifier_remix.ipynb)<br/><sub>Zero-Prefill Agentic Supervision</sub> | **Free Colab T4** (`15 GB`, ungated) | Precompile rule packs + codebase bricks once behind `T0`, remix arbitrary subsets across 6 supervision lanes (`0` re-prefill). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matlowai/KVDeck/blob/main/examples/kvlink_parallel_rule_classifier_remix.ipynb) |
| **3** | [**Why Naive KV Breaks on Llama-3 vs. KVDeck**](examples/why_naive_kv_breaks_llama_vs_kvlink.ipynb)<br/><sub>4 Canonical Dense-RoPE Failure Modes</sub> | **Free Colab T4** (`15 GB`, ungated; `Llama-3-8B` receipts embedded) | Reproduces Missing BOS Sink, No-RoPE concat, Cold Independent compile, and Reorder drift — side-by-side Gold vs. Broken vs. Fixed KL. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matlowai/KVDeck/blob/main/examples/why_naive_kv_breaks_llama_vs_kvlink.ipynb) |
| **4** | [**Olmicro 2.7B — 100% NoPE Zero-Rotation**](examples/kvlink_olmicro_nope_zero_rotation.ipynb)<br/><sub>Arch #4: `allenai/olmicro-2.7b-base` (`6` Global + `24` GDN)</sub> | **Free Colab T4 / HF ZeroGPU** (`~5.0 GiB` VRAM, ungated) | Live **`0.000000 nats`** NoPE invariance (`0` key rotation across 3 orders), `decay_blend` (`0.0053 nats`) vs. `naive_zero` (`3.601 nats`) GDN shootout, live Mid-Bus Edit/Yoink/Reload (`13.8s`). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matlowai/KVDeck/blob/main/examples/kvlink_olmicro_nope_zero_rotation.ipynb) |
| **5** | [**Inkling 2 Mini — Bounded-Local `mod 1152` Rings**](examples/kvlink_inkling2_relpos_local_rings.ipynb)<br/><sub>Arch #3: `0` GDN · `0` RoPE Shift · `40` SWA-1024 + `8` Global RelPos</sub> | **Free Colab CPU/T4** (Adapter & Ring Math) · **Blackwell SM120** (Live Helios Receipts) | Verifies exact `mod 1152` ring remapping + 5-arch table on any CPU/T4; embeds live GPU 1 Helios Arch #3 receipts (**`23/23 = 100%`**, `1.25–1.83 ms`, `0` leaks, `0/6` cutoffs @ `64k` floor; Helios [`archive/feat/arch3-inkling2-arch-profile @ 72381527`](https://github.com/matlowai/hyperflare-inference/tree/archive/feat/arch3-inkling2-arch-profile)). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matlowai/KVDeck/blob/main/examples/kvlink_inkling2_relpos_local_rings.ipynb) |
| **6** | [**Qwen4-35B-A3B-FP8 (Pure PyTorch) & Live `KV-OS v2`**](examples/kvlink_qwen4_qsa_and_kvos_watcher.ipynb)<br/><sub>Arch #1: `10` QSA Sparse + `30` GDN + Pi-Inspired `ConstitutionalWatcher`</sub> | **Blackwell 96 GiB** (`55.2 GiB` VRAM live) · **Free Colab T4 Auto-Fallback** (`Qwen2.5-3B`) | Live `Qwen4-35B-A3B-FP8` (`MeanGen=174.6t`, `0/10` cutoffs @ `64k`): Mid-Bus Edit/Yoink/Bit-Identical Reload (`0` leaks), `3/3` Rule-Remix, and live `KV-OS v2` CoW branch + `enforce` veto (`disk_intact=True`). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matlowai/KVDeck/blob/main/examples/kvlink_qwen4_qsa_and_kvos_watcher.ipynb) |
| **7** | [**Multi-Agent Blast Radius Lab (8 Parallel Agents)**](examples/kvlink_multi_agent_blast_radius.ipynb)<br/><sub>Object Files + Linker · Arbitrary Subset/Order Reuse</sub> | **Any CPU or Free Colab** (`0 MiB` VRAM · Optional Live GPU) | Reproduces the Penguin v4 8-agent shared-file edit (`F_02`): Standard Prefix Cache (`428k` tok / `27.6 s`) vs KVDeck (`16.4k` tok / `10.3 s`, `26.1×` less recompute), zero-ghost linker proof, and SSD bandwidth scaling calculator. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matlowai/KVDeck/blob/main/examples/kvlink_multi_agent_blast_radius.ipynb) |
| **8** | [**Live Mid-Decode Hot-Swap & 3-Regime Router (`SIGKV`)**](examples/kvlink_live_hotswap_and_3regime_router.ipynb)<br/><sub>Wave 1-A `A3_new_notice_sig` · Law #15 · Wave 1-B `flag_only`</sub> | **Any CPU or Free Colab** (`0 MiB` VRAM · 114-Run GPU Receipts) | Hands-on sweep of `route_hotswap_regime` (`SILENT_SWAP` / `CANCEL_RESTART` / `A3_new_notice_sig` / `DEFER_STERILE_COCKPIT`), AST `new_signature=` extraction, Channel 2 `flag_only=True`, `#376` compose guard, and `< 20 KiB` residual policy fitting. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matlowai/KVDeck/blob/main/examples/kvlink_live_hotswap_and_3regime_router.ipynb) |
| **9** | [**`KV-OS v3` Coding Agent vs Legacy Append-Only A/B**](examples/kvlink_kvos_v3_coding_agent_ab.ipynb)<br/><sub>Shadow Ledger · Messages While It Works · Semantic Ch3 · Memoized Tests</sub> | **Any CPU or Free Colab** (`0 MiB` VRAM · Studio A/B Ready) | Runs `KVOSPolicy` vs `LegacyLinearPolicy`, a message while the agent works, Semantic Ch3 pytest superseding, hardened `FootprintMemoizedTestRunner` (`sys.addaudithook` + `/switch` rollback), and zero-worktree `PiKVOSv3Orchestrator`. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matlowai/KVDeck/blob/main/examples/kvlink_kvos_v3_coding_agent_ab.ipynb) |

#### Multi-Architecture KV Substrate Comparison (`kvlink/arch/`)

| Architecture | Positional | K-Rot | Layer / State Geometry | KV Brick Weight | KVDeck Fit & Live Receipt Status |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **`Qwen4-35B-A3B`** (`qwen4_gdn_mrope`) | MRoPE (`rot=64`) | Yes | `10` QSA Sparse + `30` GDN | **`10.6 KiB/tok`** FP8 (`10.9` padded) | **Tier-1 Production Reference** — `9/12` SWE-bench, `40/40` RepoQA, live pure-PyTorch & Helios |
| **`Inkling 2 Mini`** (`inkling2_local_relpos`) | Learned RelPos | **No** | `8` Global + `40` Local SWA-1024 (`0` GDN) | **`16.0 KiB/tok`** global FP8 (`~20.5` incl. state) | **Tier-1 Bounded-Local (`0` LoRA)** — **`23/23` (`100%`)** surgery, **exact `9/12 == 9/12` SWE-bench (`16.8×` TTFT; wall/gen mixed)** & **`40/40` strict RepoQA up to `135.6k`t (`28.3×` TTFT)** ([Stage 33E](docs/STAGE33E_INKLING2_CODING.md), [Helios `72381527`](https://github.com/matlowai/hyperflare-inference/tree/archive/feat/arch3-inkling2-arch-profile)) |
| **`Olmicro 2.7B`** (`olmicro_nope_gdn`) | **100% NoPE** | **No** | `6` Global + `24` GDN | **`24.0 KiB/tok`** BF16 (`12.0` FP8) | **Tier-1 Free Colab T4 / HF Space** — `0.000000 nats` NoPE shift, `decay_blend` `0.0053` vs. `3.601 nats` `naive_zero` |
| **`Llama-3-8B` / `Qwen2.5`** (`rope_standard`) | NeoX RoPE | Yes | `32`–`36` Dense Global (`0` GDN) | `128.0 KiB/tok` BF16 (Llama-3) | **Tier-2 Classic RoPE Baseline** — Live 4-failure-mode + 6-lane Rule-Remix notebooks |
| **`Gemma 4` (`E4B` / `12B` / `26B-A4B` / `31B`, Pure Apache-2.0)** (`gemma4_hybrid_prop_rope`) | `D/2`-Stride Prop-RoPE | Yes | Pure SWA + Global + KV-Sharing (`0` GDN, no QSA) | `8.0 KiB` FP8-eq marginal (`E4B`) · **`112.6–450.6 KiB/tok`** (`26B/31B`) | **Live Tier-3 Pure-Attention Control & Triple-Crown `.kvcore/` `RetconShear` *(B10)*** — **`8/8 == 8/8`** on live `gemma-4-E4B-it` (`KL=0.021` vs `0.863` **`40.3×` NeoX collapse**; [`Stage 34`](docs/STAGE34_GEMMA4_PROPROPE_CONTROL.md)) + **`100.0%` EM / `0.0%` stale bleed through `PI Depth 200` (`605` events)** on `google/gemma-4-{12B,31B}` (**`120.54×`** `12B` / **`23.02×`** `31B` wave speedups, `80/80` `D=10..200`, `p=1.65e-24`) + **`A12c-v3` `2M` (`8.0×` beyond `256k` native, `100%` Oracle retention)** ([Apache-2.0](https://gemma.ai/resources/apache-2/)) |

- **Interactive Browser Flight Recorder (Zero GPU):** [Scrub the live 80.5s vs. 101.2s Blackwell Agentic Race](https://matlowai.github.io/KVDeck/demo/kv_os_agentic_arena_replay.html).
- **Hugging Face Companion Weights & Demos:** [`MATLOWAI/kvlink-glue-dpo-qwen4-35b-a3b`](https://huggingface.co/MATLOWAI/kvlink-glue-dpo-qwen4-35b-a3b) (36.9 MiB No-MoE DPO adapter) · [`MATLOWAI/kvlink-think-loop-detector-v1`](https://huggingface.co/MATLOWAI/kvlink-think-loop-detector-v1) (`5.25 KiB` over-thinking sensor) · Turnkey HF Space Dockerfile with 1-env-var Pure Apache-2.0 presets for both ZeroGPU/T4 (`allenai/olmicro-2.7b-base`) and `$0` Free CPU Spaces (`olmicro-810m-base`, `olmicro-275m-base`, `Qwen3.5-0.8B`, `Qwen2.5-0.5B-Instruct`) in [`hf_space/`](hf_space/).

## Why KVDeck

Standard LLM serving engines treat the KV cache as a strictly **append-only prefix stream**. Every time an LLM generates a token it draws on that cached context, so editing or removing earlier context invalidates everything after it and forces the GPU to slowly re-ingest the entire suffix. For coding agents and multi-turn workspaces, that creates three structural walls:

1. **Middle edits invalidate everything downstream.** Modifying one file in a `30k–128k`-token workspace forces a full re-prefill of every file after it, or leaves stale old file versions sitting earlier in the transcript where the model still attends to them.
2. **Off-topic turns force lossy compaction.** Removing irrelevant context normally requires summarizing the whole history (`/compact`), losing exact symbols and verbatim details — whereas **KVDeck enables non-destructive context compaction**, selectively evicting unused KV blocks from VRAM to RAM/NVMe while keeping their original cached tensors intact for instant verbatim reload.
3. **Prefix caching breaks when file order changes.** Two agents or branches assembling overlapping subsets of a repo in different orders drop linear prefix-cache hit rate to `0%`.

**KVDeck makes cached context composable rather than append-only.** Source files and conversation episodes are compiled into **KVBricks** (`.kvb` / `KVB2-FP8`) or **L1 Checkpointed Resident Slots**, then linked, moved, patched in place, evicted, or shared across agents of the same workspace (`76–87 ms` host→GPU link / `168 ms` TTFT vs. `3,838 ms` native on the open `llama.cpp` daemon included in this repo; `1.17–1.22 ms` GPU-to-GPU link on the public Flare/Helios SM120 fork) followed by a compact AST/import join-table right before generation. A new file must be compiled behind the files that are already loaded, or look-alike files can hide each other, so a brick belongs to its workspace ([why](docs/journey/how-a-perfect-law-fell.md)). These times are for joining and for the first word, without compiling beforehand.

> **Honest scope:** Separate compilation is *not* mathematically bit-identical to monolithic causal prefill — naive stitching fails badly. In early December KVDeck matched native on `Qwen4-35B-A3B` on small coding sets with 10 empirical laws, of which [one has since fallen](docs/ENGINE_LAWS_STATUS.md), + two-sided `BpeValidPagePadder` (`22,000/22,000 = 100.0%` legal seam-remainder cases across `400` pairs × `11` remainders × `5` tokenizers, [`docs/BPE_SEAM_AUDIT.md`](docs/BPE_SEAM_AUDIT.md)). Link speed is not total end-to-end speedup (single-shot `<think>` generation still dominates; multi-turn edit loops run `2.1×–2.7×` faster end-to-end). Open `llama.cpp` shares compiled bricks in host RAM and copies into VRAM per view (`10–13.5 GB/s`, with an optional `0.947 ms` `sm_120a` CUDA K-shift fast-path on `f16` KV and transparent bit-exact generic fallback on `q8_0`/other GPUs); the public Flare/Helios fork ([`matlowai/hyperflare-inference`](https://github.com/matlowai/hyperflare-inference/tree/archive/kvlink-phase3-v071)) shares physical VRAM pages copy-on-write on `/v1/kv/patch` and copies + MRoPE-shifts ephemeral pages on reordered `/v1/kv/mount` (reclaimed via RAII with `0` leaked pages across multi-brick and overlapping single-brick views, `49/49` Rust tests). Pluggable multi-architecture adapters (`kvlink/arch/`: `RoPE`, `NoPE+GDN`, `RelPos+Local`, `Gemma4`, `Qwen3.5/4`), dense `Qwen3.8-27B` (`6/12`), **`Inkling 2 Mini` (`0` RoPE, `0` GDN, `0` LoRA: `23/23` surgery + exact `9/12 == 9/12` SWE-bench `eval12` at `16.8×` TTFT + `40/40` strict RepoQA up to `135.6k`t at `28.3×` TTFT, [`docs/STAGE33E_INKLING2_CODING.md`](docs/STAGE33E_INKLING2_CODING.md))**, `Olmicro 2.7B` (`0.000000 nats` NoPE), **`Gemma 4 E4B` (`8/8 == 8/8` `D/2` Prop-RoPE control vs `40.3×` NeoX collapse, [`docs/STAGE34_GEMMA4_PROPROPE_CONTROL.md`](docs/STAGE34_GEMMA4_PROPROPE_CONTROL.md))**, and 9 live Colab notebooks are now shipped; broader non-Qwen architectures (DeepSeek MLA+DSA, full SWE-bench-500 scale) remain open tracks ([Issue #3](https://github.com/matlowai/KVDeck/issues/3)).

```text
  [ T0: Warm Anchor (>=512t) ]  ──▶  [ T1: Mounted File / Episode Bricks ]  ──▶  [ T2: Hot Open-Tab ]  ──▶  [ AST Join-Table + Query Tail ]
           pos = 0                          relocated via RoPE in VRAM                 in-place CoW               fresh causal decode
                                                       ▲  │
                                            mount /    │  │  evict
                                            splice     │  ▼  (/v1/kv/evict)
                                            [ Archived Vault (RAM / NVMe) ]
                                            verbatim KVB2-FP8 / .kvb modules
```

## Interactive Live Workspace: KVDeck Studio

[`kvlink/studio/`](kvlink/studio/) + [`studio/`](studio/) is a pluggable virtual-memory AI workspace with **7 WCAG 2.2 AA/AAA themes** (**Sage Light**, **Evergreen Dark**, **Midnight**, **Archmage Dark**, **Manila Paper**, **High Contrast Dark (AAA)**, and **High Contrast Light (AAA)**), **5 built-in Interactive Tutorials** (`🎓 Tutorials` with automatic pre-tutorial session snapshot & clean restore), **`[KV-OS | Legacy]` memory toggle** + side-by-side **`⚔ Coding A/B`** (`KV-OS` vs. `pi --mode rpc`), local voice & screen-reader pass-through, and a zero-wear Companion Knowledge Base — connected directly to Helios, `llama.cpp`, `transformers`, or any OpenAI-compatible backend (`262,144` standing default / `65,536` hard floor on thinking models).

### 1. 3-Pane Sage Light Workspace: VS Code File Tree, Live GPU Chat & Code Editor

Mount or evict any file straight from the collapsible folder tree (`+` / `T1` badge), inspect live thinking/loop telemetry (`H20` + `5.25 KiB` `p_loop`), and edit files with instant `Ctrl+S` Hot `T2` GPU patching.

![KVDeck Studio Sage Light 3-Pane Workspace with VS Code folder tree, live 563.6 tok/s GPU chat, and ecs.py editor](docs/assets/studio_sage_workspace.png)

### 2. 3-Tier Memory Telemetry, KQL Context Query Engine & `64`-Token GPU Page Explorer

Inspect live `[measured]` **GPU 0 VRAM**, **Host DDR5 + Helios Cgroup (RAM safety floor: 16 % of the computer's memory, at most `14 GiB`)**, and **NVMe weights disk + 24h TBW** bars with hover tooltips, query all indexed benchmark receipts & cached bricks via sub-millisecond **KQL** (`Mount` / `Slice` sub-docs / `→RAM` DMA offload), and click any `64`-token GPU page (`P15`) to inspect exact lines or surgically excise it.

![KVDeck Studio 3-Tier Memory Telemetry, KQL Context Query Engine, and 64-Token GPU Page Explorer](docs/assets/studio_sage_kv_inspector.png)

### 3. Live Topbar Performance Telemetry (`KVDeck M tok/s` · `Indexing` · `Decode` · `DMA`)

Click the topbar sparkline pill anytime to inspect separate-scale task history graphs for **KVDeck linking (`M t/s`)**, **cold brick indexing (`k t/s`)**, **per-turn & aggregate decode (`t/s`)**, **in-flight requests**, and **PCIe DMA offload throughput (`MB/s`)**.

![KVDeck Studio Topbar Live Performance Telemetry popover showing KVDeck, Indexing, Decode, and DMA history](docs/assets/studio_sage_perf_meter.png)

### 4. KVB3 `O_DIRECT` Bandwidth Waterfall (Scales With Your SSD — up to `22.75 GB/s` on 2× Gen5 RAID-0) & Manual Read-Only Pinned Library Manifests

Inspect exact `Read → Verify (CRC32C) → PCIe Upload (GB/s) → RoPE Shift → Query Tail = TTFT` waterfalls in both the Topbar Performance Meter and `KV Inspector` (backed by our shipped Phase 0 cold `O_DIRECT` C++ loader — streaming as fast as your SSD can rip, measured up to `22.75 GB/s` on a `2× Gen5 NVMe RAID-0` host — plus `kvlink kvb` CLI and `POST /v1/kv/register_kvb3` binary `.kvb3` registration across both `llama.cpp` and Helios), and manage **pinned read-only library manifests** (stdlibs, reference docs, world bibles) with `source_sha256` drift checks and T1 mounting (up to 24 source files, **`0 B` active SSD spill** with Auto Active Spill hard **`OFF`**).

![KVDeck Studio KV Inspector showing KVB3 O_DIRECT 22.75 GB/s waterfall on 2x Gen5 RAID-0, Auto Active Spill OFF, and Manual Pinned Read-Only KVB3 Libraries](docs/assets/studio_sage_kvb3_pinned_libraries.png)

<details>
<summary>More Waterfall &amp; Telemetry Captures (Topbar KVB3 Popover &amp; Pages Light/Dark)</summary>

1. **Topbar Performance Meter (`Context Placed` + `KVB3 O_DIRECT` Waterfall, `22.75 GB/s` on 2× Gen5 RAID-0):** ![KVDeck Studio Topbar Performance Meter showing KVB3 O_DIRECT 22.75 GB/s waterfall](docs/assets/studio_sage_kvb3_waterfall_popover.png)
2. **Overview A Bandwidth Waterfall (Light):** ![KVDeck Pages Overview A Interactive Bandwidth Waterfall in Botanical Sage Light](docs/assets/pages_waterfall_kvb3_light.png)
3. **Overview A Bandwidth Waterfall (Dark):** ![KVDeck Pages Overview A Interactive Bandwidth Waterfall in Evergreen Night Dark](docs/assets/pages_waterfall_kvb3_dark.png)

</details>

### Interactive Studio Tutorials & Helper Agent

Click **🎓 Tutorials** in the top bar (or press `Ctrl+K`) to run any of the **5 built-in Penguin walkthroughs** directly inside KVDeck Studio (`0` files touched on disk, automatic pre-tutorial session snapshot & clean restore):

- **Two Modes on Every Track (Switchable Anytime):**
  - **▶ Watch Me (Auto-Play Chill Path):** Hit **▶ Watch Me** (or **▶ Play / ⏸ Pause** in the Coach Box) to sit back while the glowing yellow orb glides across Studio, visibly types prompts, clicks real buttons, and runs live GPU inference alongside baked MiniMax-H3 narration (`🔊 / 🔇` toggle; *Voice ref: CSTR VCTK p302, CC BY 4.0*).
  - **🖱 Interactive (Follow the Yellow Orb):** Follow the glowing theme-matched arrows and yellow orb yourself (`Next →` stays locked until you complete the highlighted action, with an accessible `Skip` override). Clicking the real UI widget (`Send ↵`, Slot #4 hot-swap card, `✕` evict, `Swarm`, `Arena`, `p_loop`, `⚔ Coding A/B`, `♿`, `SR Pass`, `MCP`, or Helper chip) flashes emerald and auto-advances automatically.
- **Built-In Browser-Agnostic Helper Agent (`🤖 Helper`):** Works in Firefox, Safari, and Chrome even without Chrome's experimental WebMCP flag — explains concepts from your live LLM + zero-VRAM Companion KB (`docs_kb`), opens popovers/tabs, and lights up widgets directly.
- **Recovery Hub:** When finished or paused, choose **Try It Yourself (Interactive Mode)** (after Watch Me), **Return to Prior State**, **Try Another Tutorial**, **Load a Project**, or **Start Fresh Session**.

## Interactive 3D Lab: KVDeck Spatial Lens

[`tools/spatial_lens/`](tools/spatial_lens/) provides a focused 3D/2D silicon bench demo for guided mid-bus surgery (`Mice → Squirrels → Raccoons` → live swap to `Rabbits` in `0.43 ms` with `0` ghosts) and side-by-side Append-Only vs. KVDeck VRAM comparison.

<details>
<summary>View Spatial Lens 3D Bench &amp; Mid-Bus Swap Screenshots (4 captures)</summary>

1. **Spatial Workspace:** ![KVDeck Spatial Lens 3D Silicon Bench Workspace](docs/assets/spatial_lens_workspace.png)
2. **Text-to-KV-Block Highlight (`P27..P29`):** ![Text-to-KV-Block Selection lighting up GPU pages P27..P29](docs/assets/spatial_lens_block_highlight.png)
3. **Mid-Bus Swap (`Squirrels → Rabbits`, `0.43 ms`, `0` ghosts):** ![Mid-bus replacement of Squirrels with Rabbits verified live in adjacent chat](docs/assets/spatial_lens_midbus_swap.png)
4. **Physical `96 GiB` VRAM Comparison (KVDeck vs. Append-Only):** ![Physical 96 GiB Blackwell GPU VRAM Block Graph comparing New-Way KVDeck vs Old-Way Append-Only](docs/assets/spatial_lens_vram_map.png)

</details>

## Research update · December 12, 2026

[Can a writer keep working while a file changes?](docs/lab_notes/RELINKING_2026-12-12.md) The [sampling study](experiments/relink/CONTINUITY.md) found that resuming a request can change an emitted choice even when its recorded scores match. A separate [revision prototype](experiments/memory_research/direct_edits/PLAN.md) tested recovery of committed file bytes. Preparing reusable KV for a fresh reader while an edit is written remains an open experiment.

[New recall measurements and offline scorer](experiments/relink/RECALL.md) · [Research priorities and sources](docs/lab_notes/REVISION_RESEARCH_2026-12-12.md)

## Project Chimera End-to-End Stack Map (Active Research Alpha)

**Project Chimera** attaches modular, strictly **Direct Neural Audio** speech, prosody, memory, and shared-brain video organs to a frozen, audio-free **`Qwen4-35B-A3B`** brain (no native audio encoder) — with `0` Qwen4 weight updates, `0` core re-exports, `0 MiB` extra VRAM on compiled `hyperflare-inference`, and **no cascaded speech-to-text pipelines**.

### End-to-End Component Map

| Layer | Component / Repository | Pin / Artifact | License | Role & Verified Alpha Telemetry |
|---|---|---|---|---|
| **Compiled Runtime** | [`matlowai/hyperflare-inference`](https://github.com/matlowai/hyperflare-inference) (`main`) | `@ bac220a1` (`flare-h7-chimera-audio`) | Apache-2.0 | Injects `audio_embeds_spans` over `VisionFeatureState.arena` (`0 MiB` extra VRAM, `0.00000000` Step-0 KL, **`1,177.34 tok/s`** C8 decode, `.kvcore/` co-existence `HTTP 200`, `22.45 ms` `/v1/kv/extract`) |
| **Memory & Orchestration** | [`matlowai/KVDeck`](https://github.com/matlowai/KVDeck) · [`MATLOWAI/kvdeck-kvcore-starters`](https://huggingface.co/datasets/MATLOWAI/kvdeck-kvcore-starters) | `@ a2a6e9f` (`.kvcore/` `RetconShear` B10) | Apache-2.0 / MIT | Portable `.kvcore/` memory bricks, 4-family Depth-200 (`64/64 = 100%`), `0.867 ms` live 5M edit, `5M` SWE-5M `4/4` parity *(see `N=48` `KILL` caveat below)* |
| **Frozen Brain (Base)** | `Qwen/Qwen4-35B-A3B` (`jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202` / `nvidia/Qwen4-35B-A3B-NVFP4`) | Upstream base checkpoint | Apache-2.0 | Frozen reasoning & coding core (`0` weight updates, exact `0.00000000` `code2k` Base-KV KL when audio is off) |
| **Upstream Audio Encoder** | `OpenMOSS-Team/MOSS-Audio-8B-Instruct` (`0.6B` continuous encoder) | Upstream base checkpoint | Apache-2.0 | Extracts `12.5 Hz` continuous speech features (raw blocks `[8, 16, 24, 31]` + `8×10 ms` DSP for `v4`; `adapter_hidden` + L16 for `v3`) with no speech-to-text decoding |
| **Direct Neural Audio Bridge (`PlatoEar`)** | **`PlatoEar (MOSS-0.6B → Qwen4-35B · 52 MB)`** ([`MATLOWAI/platoear-moss-to-qwen4-35b`](https://huggingface.co/MATLOWAI/platoear-moss-to-qwen4-35b)) | `v0.4-alpha` (`51.89 MB` BF16; `v3` `52.41 MB` preserved) | Apache-2.0 / MIT | `SoftBlankCosineCompressor2x` (`12.5→6.25 Hz`) + `4` `<prosody_tokens>`, `native_ple_248044`: **`10.34%` PyTorch / `13.48%` compiled Flare `MTP-0`** unseen-speaker WER (`90.62%` C2a QA, `0.953` Pitch AUROC, `0.910–0.945` Pace AUROC, `0.00000000` text KL, `0` refusals); `35.89 h` / 7 domains (`kids -52.1%`, `expressive -29.1%`, `accented -16.9%` WER vs `v3`) |
| **80 ms Barge-In Reflex (`Duplex-JEPA v4b`)** | [`MATLOWAI/chimera-duplex-jepa-80ms-reflex`](https://huggingface.co/MATLOWAI/chimera-duplex-jepa-80ms-reflex) + `nvidia/Nemotron-3-Diarization` | **`437.68 KB` (`v4b` hybrid)** + `1.27 MiB` (`v2`) | Apache-2.0 / OpenMDW-1.1 | **`0.77 ms` p50** (`v4b` 5-way hybrid): **`0.8932` zero-shot cross-domain W/Y AUROC (3-seed mean)**, **`1,415 ms` `<BARGE_IN>` lead (`7/8`)**, **`0/16` `<IDLE>` FP**, learned acoustic gates (`IDLE=0.89 / BC=0.70 / BI=0.55 / W=0.25 / Y=0.24`), + `< 1 ms` causal `PBFDAF` AEC (`0.979` AUROC, `0/12` backchannel false stops) |
| **Prosody Ear (Any Brain)** | [`MATLOWAI/chimera-moss-l7-prosody-probe-d10`](https://huggingface.co/MATLOWAI/chimera-moss-l7-prosody-probe-d10) | `3.15 MiB` (`D10-v2`) | Apache-2.0 / MIT | 4-view real-`.wav` prosody probe (`83.33%` nested-LOO, `0.9583` Macro-AUROC, `0/6` calm FAR `KL=0.000000`, `93.8%` room reverb w/ 3s mic check) |
| **Posture & Speech Steering** | [`MATLOWAI/chimera-qsa-self-gated-adapter-qwen4-35b`](https://huggingface.co/MATLOWAI/chimera-qsa-self-gated-adapter-qwen4-35b) | `441 KB` `CH3-v2` + `289 KB` `SteerSpeech-CH3v3` | Apache-2.0 / MIT | `CH3-v2`: `0`-hook QSA `[L15,L19,L23]` (`0.000000` KL, `+76.0 pp` action lift). `SteerSpeech-CH3v3`: monotonic `MOSS-TTS-Realtime` steering (`α=0` `KL=0.0`, `19/20` clean steps, **`α_max_angry = 0.75` clamp**) |
| **Upstream Neural Mouth** | `OpenMOSS-Team/MOSS-TTS-Realtime` + `OpenMOSS-Team/MOSS-Audio-Tokenizer` | Upstream base checkpoints | Apache-2.0 | Zero-click `StatefulCausalStreamDecoder` (`B=24` `60.39×` RT on ONE RTX 5090, `33.02 ms` live mid-batch slot reset) |
| **Same-Family Gemma-4 Bridge** | [`MATLOWAI/kvbridge-gemma4-12b-to-31b-x5v2`](https://huggingface.co/MATLOWAI/kvbridge-gemma4-12b-to-31b-x5v2) | `243.48 MiB` + `480.16 MiB` anchor | Apache-2.0 / MIT | Same-family `Gemma-4-12B-QAT → Audio-Free Gemma-4-31B-QAT` (`97.92%` C1, `83.33%` C2, `0.00 pp` drop to `+6 dB`, `0.00000000` gate=0 KL; NOT for Qwen4) |
| **Shared-Brain Video/Audio Output Bridge (`PlatoKey` / `PlatoKey-VL`)** | **`PlatoKey (Qwen4-35B → H3 · 50 MB)` & `PlatoKey-VL (Qwen4-35B → H3 · 78.8 MB)`** ([`MATLOWAI/platokey-qwen4-35b-to-h3`](https://huggingface.co/MATLOWAI/platokey-qwen4-35b-to-h3)) | `50.28 MB` (`v2`) + `21.02 MB` vision + `7.54 MB` suffix (`78.84 MB` total) | Apache-2.0 / MIT | **Shared Brain · Drops Separate `17.4 GiB` `32B` Encoder** (`227×` smaller, `0.0000` pure-text delta): `OOD-80 R²=+0.6921`, `Ref2VA` **`99.5%` Native CLIP** & **`100%` verbatim speech** (`12/12` Observatory + `14/14` Greenhouse), plus **`9.15 ms` `TAEH3` + `11.5 ms` `Qwen4` ViT** Step-4/20 live eye (**`8/8` Gate `AUROC 1.000`, `5.0×` saved**) |
| **Video World Memory & Surgical Re-Take** | [`MATLOWAI/kvdeck-world-memory-mainodes`](https://huggingface.co/MATLOWAI/kvdeck-world-memory-mainodes) · [`matlowai/ComfyUI-MAINodes`](https://github.com/matlowai/ComfyUI-MAINodes/tree/kvdeck-text-bricks) | `@ aeb0df4` (`v4`) | Apache-2.0 / MIT | Persistent rooms (`3.63×` SSIM) & Surgical Re-Take beating Fair Ref2V (`77.01×` / `71.41×` selectivity, `88×↓` / `37.7×↓` room drift, `1.54×` faster) |

### Getting Started with Project Chimera (5 Steps · Active Research Alpha)

1. **Pick Your Hardware Route & Pull Base Checkpoints:**
   - **SM120 Blackwell (`RTX PRO 6000 96 GiB` / `RTX 5090 32 GiB` — our personally verified baseline):** `jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202` or stock `nvidia/Qwen4-35B-A3B-NVFP4`.
   - **Hopper (`H100 80 GiB` / `H200 141 GiB`, FP8 native — community-testable / unverified by us):** `Qwen/Qwen4-35B-A3B-FP8` *(do not run FP8 on `24 GB` 4090 or `48 GB` L40S)*.
   - **Consumer / Ada / Ampere (`4090`, `3090`, `L40S`, `T4` — community-testable / unverified by us):** `unsloth/Qwen4-35B-A3B-GGUF` (`4`-bit GGUF) or multi-GPU BF16.
   - Pull upstream Apache-2.0 speech models: `OpenMOSS-Team/MOSS-Audio-8B-Instruct`, `OpenMOSS-Team/MOSS-TTS-Realtime`, and `OpenMOSS-Team/MOSS-Audio-Tokenizer` (plus optional `nvidia/Nemotron-3-Diarization` under OpenMDW-1.1).
2. **Build & Launch Compiled `hyperflare-inference` `main @ bac220a1`:**
   - Check out `matlowai/hyperflare-inference` `main @ bac220a1` (`flare-h7-chimera-audio`) with `--max-concurrency 8` and `max_tokens = 262,144` (`256k` allowance, zero separate thinking cap).
   - For strictly deterministic greedy decoding on high-entropy audio prompts, launch with **`--mtp-draft-tokens 0`** (see caveat #2 below). This makes writing slower; leave it out for normal use.
3. **Attach `PlatoEar (MOSS-0.6B → Qwen4-35B · 52 MB)` (`MATLOWAI/platoear-moss-to-qwen4-35b`):**
   - Run frozen `MOSS-Audio-8B-Instruct`'s `0.6B` continuous encoder (blocks `[8, 16, 24, 31]` + `8×10 ms` speaker-relative DSP for `v4`, or `adapter_hidden` + L16 for `v3`), project through `platoear_v4_moss_to_qwen4_bridge.safetensors` (`51.89 MB`, `6.25 Hz` + `4` `<prosody_tokens>`), and pass the BF16 span via `audio_embeds_spans` (placeholder token `248044`, `0 MiB` extra VRAM).
4. **Add Optional Reflex, Prosody & Memory Organs:**
   - Mount portable `.kvcore/` bricks (`MATLOWAI/kvdeck-kvcore-starters`) alongside live audio via `kvlink_brick_ids + kvlink_tail_only=true` (`HTTP 200`, `22.45 ms` `/v1/kv/extract`).
   - Add **`Duplex-JEPA v4b`** (`MATLOWAI/chimera-duplex-jepa-80ms-reflex`, `437.68 KB`, `0.77 ms` p50, `0.8932` zero-shot W/Y AUROC, `1,415 ms` `<BARGE_IN>` lead `7/8`, `0/16` `<IDLE>` FP) + causal `PBFDAF` AEC for mid-sentence barge-in handling, and `MATLOWAI/chimera-moss-l7-prosody-probe-d10` (`D10-v2`) for explicit 4-class vocal affect readouts.
5. **Synthesize Expressive Speech & Shared-Brain Video World Memory:**
   - Stream output through `MOSS-TTS-Realtime` + `MOSS-Audio-Tokenizer` (`StatefulCausalStreamDecoder`, `0` clicks) with optional **`SteerSpeech-CH3v3`** (`289 KB`, `chimera-qsa-self-gated-adapter-qwen4-35b/steerspeech_ch3v3/`, enforce **`α_max_angry = 0.75`**).
   - For video & synchronized audio from the exact same `Qwen4-35B` brain, attach **`PlatoKey (Qwen4-35B → H3 · 50 MB)` / `PlatoKey-VL (Qwen4-35B → H3 · 78.8 MB)`** ([`MATLOWAI/platokey-qwen4-35b-to-h3`](https://huggingface.co/MATLOWAI/platokey-qwen4-35b-to-h3), *Shared Brain · Drops Separate `17.4 GiB` `32B` Encoder*) alongside `matlowai/ComfyUI-MAINodes @ aeb0df4` ([`MATLOWAI/kvdeck-world-memory-mainodes`](https://huggingface.co/MATLOWAI/kvdeck-world-memory-mainodes)).

### Honest Alpha Caveats (Read Before Production Use)

- **`PlatoEar` Training Scale & Matched `MOSS-8B` Comparison:** `PlatoEar v4` (`51.89 MB`, `35.89 h` / `7` Track-A domains; `v3` `52.41 MB` preserved) reaches **`10.34%` PyTorch / `13.48%` compiled Flare `MTP-0` unseen-speaker WER** and beats standalone `MOSS-Audio-8B-Instruct` (`2.82%` clean WER, `53.12%` C2a, `78.12% / 0.906` Pitch, `50.00% / 0.702` Pace) by **`+34 to +37.5 pp` on C2a QA** (`87.50%–90.62%`) and **`+28 to +34 pp` on Speaking Pace** (`78.12%–84.38%`, AUROC `0.910–0.945`), while cutting hard-domain WER on `kids` (`-52.1%`), `expressive` (`-29.1%`), and `accented` (`-16.9%`). Standalone `MOSS-8B` still leads raw clean-English verbatim WER (`2.82%`), and `v4` has honest trade-offs on `clean_anchor` (`14.05%` vs `v3` `5.91%`) and `in_the_wild_media` (an overnight `v5` 3-phase curriculum is in progress).
- **Deterministic `MTP-0` vs. Speculative `MTP-7` Decode:** Under `--mtp-draft-tokens 7` (`1,193.95 tok/s`), `1/4` golden clips (`61-70968-0001`) drifted on one run (after exact `0.00000000` Step-0 prefill). Passing **`--mtp-draft-tokens 0`** yields **`8/8 = 0.00000000` KL across all `2,843` tokens** at **`842.39 tok/s`**.
- **Neutral-Text Audio Dormancy:** `CH3-v2`'s text-calibrated `L15` Mahalanobis self-gate stays dormant (`g_ch3 = 0.0000`) on neutral-text spoken audio turns and requires Audio-KV or external `D10-v2` gating.
- **Angry Axis Acoustic Ceiling:** `SteerSpeech-CH3v3` cures raw mean-diff static blowups across `19/20` dial steps (`angry α=0.75` and `sad α=1.00`), but hits `MOSS-TTS-Realtime`'s acoustic stability cliff at `angry α=1.00` — always clamp **`α_max_angry = 0.75`**.
- **`.kvcore/` Autonomous Coding Solve Rate:** Pooled `N=48` solve rate is an honest **`KILL`** (`14.58%` vs `20.83%`, `p = 0.5488`; `G1/G2 PASS`: `426.8×↓` tombstones, `-37.6%` tokens, `1.25×` Solved/GPU-Hr).

## Verified Benchmarks

All benchmarks target **`Qwen4-35B-A3B`** (`30` Gated DeltaNet recurrent layers + `10` QSA sparse attention layers) on `2× RTX PRO 6000 Blackwell 96 GiB`, enforcing a standing **`262,144` (`256k`)** output allowance (**`65,536`** hard floor on all thinking models), official Qwen4 Thinking Mode sampling (`temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`), and full raw `<think>` trace capture. Full per-stage tables and receipts live in [`docs/SCOREBOARD.md`](docs/SCOREBOARD.md).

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

- SWE-bench Native & Modular `arm4d_v2`: [`experiments/results/swebench_v2_k4_law7_graded.json`](experiments/results/swebench_v2_k4_law7_graded.json)
- SWE-bench L1 Resident v0.4.3 (`BpeValidPagePadder`): [`experiments/results/stage23_swebench12_resident_bpe_valid_graded.json`](experiments/results/stage23_swebench12_resident_bpe_valid_graded.json)
- SWE-bench Modular v0.4.3 daemon: [`experiments/results/stage24_swebench12_modular_v043_bpe_valid_graded.json`](experiments/results/stage24_swebench12_modular_v043_bpe_valid_graded.json)
- SWE-bench Flare `WARMIND v2`: [`experiments/results/swebench_flare_p0_graded.json`](experiments/results/swebench_flare_p0_graded.json)
- RepoQA Modular v0.4 & L1 Resident: [`stage14_repoqa40_modular_v04_receipt.json`](experiments/results/stage14_repoqa40_modular_v04_receipt.json), [`stage9_external_repoqa_40q_showdown.json`](experiments/results/stage9_external_repoqa_40q_showdown.json)
- LongBench v2 Code Modular v0.4.2 & L1 Resident: [`stage20_lbv2_12q_modular_v042_receipt.json`](experiments/results/stage20_lbv2_12q_modular_v042_receipt.json), [`stage11_lbv2_12q_showdown.json`](experiments/results/stage11_lbv2_12q_showdown.json)

</details>

### Scale (`124k–128k`), Live Edits & Resilience

| Workload | Tier / Mechanism | Outcome | Link / Switch Latency | Wall Clock vs. Append-Only | Receipt |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **128.4k Monorepo** (grow/shrink + LoRA) | L1 Resident + Law #6 | `6/6` · `0` leaks | `56–78 ms` (`135.2×`) | `53.2 s` vs `135.7 s` (2.55×) | [`stage6`](experiments/results/stage6_124k_crown_showdown.json) |
| **124k Monorepo** (`24k` VRAM budget) | Modular `.kvb` Paged + Law #5 | `3/3` · `4.6×` less VRAM | `50.3×` prefill | `34.1 s` vs `90.5 s` (2.65×) | [`stage3`](experiments/results/stage3_monorepo_100k_scoreboard.json) |
| **8-Turn Stateful OpenAI Chat** (mid-chat edit) | `kvlink/server.py` + L1 Resident | `8/8` (Native `4/8`) | `31.9×` prefill | `45.7 s` vs `94.5 s` (2.07×) | [`stage7b`](experiments/results/stage7b_multiturn_s2_receipt.json) |
| **10-Wave Edit Stress + Auto-Compaction** | `kvlink/server.py` HTTP | `10/10` · `0` leaks | `58.5 ms` mean TTFT | `638 ms` fast patch | [`stage7a`](experiments/results/stage7a_10wave_compaction_receipt.json) |
| **Multi-Branch Fork + File Watcher** | Modular `.kvb` + `inotify` | `5/6` · `0` branch leaks | `62.0 ms` switch | `0` shared re-prefills | [`stage5b`](experiments/results/stage5b_multibranch_watcher_receipt.json) |
| **Online `<think>` Loop-Breaker** | Live `kvlink_daemon.cpp` guard | `4/4` rescues · `0` FP | Caught at tok `48` | `677 ms` vs `65,536t` cutoff | [`stage8b`](experiments/results/stage8b_online_loop_breaker_receipt.json) |

### Head-to-Head vs. OG UCSB `KVLink5` (Yang et al., NeurIPS 2025 `arXiv:2502.16002`) on `Llama-3.2-3B-Instruct`

To compare directly on the **exact 3B pure-attention model** Yang et al. trained [`Shiyu-Lab/Llama3B-KVLink5`](https://huggingface.co/Shiyu-Lab/Llama3B-KVLink5) on (pre-flight single-pass vs. cached-reuse exactness verified at **`KL = 1.787e-5 < 1e-3`**), we ran a 4-axis head-to-head against frozen-backbone **KVDeck** ([script](experiments/python/bench_og_kvlink5_vs_kvdeck.py), [receipt](experiments/results/stage35b_og_kvlink5_vs_kvdeck_3b_receipt.json), full table in [`docs/SCOREBOARD.md`](docs/SCOREBOARD.md#stage-35b--head-to-head-vs-og-ucsb-kvlink5-yang-et-al-neurips-2025-arxiv250216002-on-llama-32-3b-instruct-gpu-0-pytorch-bf16)):

| Workload (`Llama-3.2-3B-Instruct`, BF16) | Frozen Gold | **KVDeck (Frozen Backbone)** | OG `KVLink5` (Full SFT) | Honest Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **HotpotQA (`N=30`, `M=5`, `<=3.4k`)** | `17/30` (`56.7%`) | **`18/30` (`60.0%`, `31.4 ms`)** | `16/30` (`53.3%`, `33.6 ms`) | Frozen KVDeck beats SFT `KVLink5` (`+6.7 pp`) on its own `<=4k` home turf with zero model training. |
| **5-Doc Code NIAH + 2-Hop (`3.2k`)** | `13/15` (`86.7%`) | **`15/15` (`100.0%`, `34.4 ms`)** | `9/15` (`60.0%`, `34.2 ms`) | **`+40.0 pp`** higher accuracy (`0` cutoffs, beats Gold!) with `0` online link tokens (vs. `25`). |
| **Mid-Bus Edit (`M=5` / `M=20`, `+48t`)** | `10/12` / `11/12` | **`9/12` / `9/12`** (`0` cascaded) | `6/12` / `3/12` (`20` / `95` cascaded) | **`+25.0 pp`** (`M=5`) and **`+50.0 pp`** (`M=20`, `3.0×` accuracy) with zero cascading link-token recompute. |
| **Slot Scaling (`M=12` / `M=24` @ `8k`)** | `12/12` / `11/12` | **`9/12` / `11/12`** *(ties Gold!)* | `5/12` / `4/12` (`60` / `120` link tok) | **`+33.3 pp` / `+58.4 pp`** past `qa_document_num=10`; OG hits hard `M=49` collision & `M=50` vocab OOB crash (`>=128256`). |
| **Context Scaling (`8k` / `16k` / `32k`, `M=8`)** | `16/16` all | **`13/16` / `13/16` / `10/16`** (`0` cutoffs!) | `9/16` / `9/16` / `10/16` | **`+25.0 pp`** at `8k` & `16k` (`10.4×` faster than Gold), and **ties** SFT `KVLink5` at `32k` (`10/16`, `14.8×` faster, `0` cutoffs) after passive Join-Table footer fix (`PR #25`). Across all 10 composable axes: **`110/153` (`71.9%`) vs. `73/153` (`47.7%`, `+24.2 pp`, `9W / 1T / 0L`)**. |
| **General Retention (GSM8K)** | `24/50` *(ours)* | Frozen (`0.0 pp` weight drift) | `30/50` *(ours, `p=0.18`)* · `-6.7 pp` *(paper)* | Single-turn `N=50` was non-significant (`p=0.18`); Yang et al.'s full `1,319`-item Table 2 shows `-6.7 pp` (3B) / `-9.4 pp` (8B) SFT drift. |

## Architecture & Empirical Engine Laws

Naive KV stitching degrades rapidly on hybrid linear-sparse architectures (such as Qwen4's `30` Gated DeltaNet recurrent layers + `10` QSA sparse attention layers). Through controlled ablations documented in [`docs/KVLINK_ENGINEERING_JOURNEY.md`](docs/KVLINK_ENGINEERING_JOURNEY.md) and [`docs/MODULAR_KVBRICKS_GENTIME_ANALYSIS.md`](docs/MODULAR_KVBRICKS_GENTIME_ANALYSIS.md), we wrote down **10 empirical laws** and **4 low-level guards**. Most were measured on one model. Law 10 has since fallen, and the others are waiting to be checked again [model by model](docs/ENGINE_LAWS_STATUS.md):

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
    - **⚠️ Fell on December 22, 2026, on Qwen4-35B-A3B; possibly wrong on other models too.** We keep it here as a record. Bricks compiled behind the same text can hide each other. Studio now compiles each new file behind the files already loaded. [How a law with a perfect score fell](docs/ENGINE_LAWS_STATUS.md).

**Low-Level Guards (A–D):**
- **Explicit CUDA Snapshot Fencing (`llama_synchronize`):** Eliminates async Blackwell stream bleed across `L31–L39` before snapshotting bricks (`4/10 → 9/10` on Stage 4B).
- **Page / Pool Alignment (`kpool = 4`, `64`-tok FP8 pages on Flare):** Align brick lengths to sparse-indexer pooling boundaries (`2.38×` shorter thinking at zero latency cost).
- **BPE-Valid Seam Padding (`BpeValidPagePadder`):** Replaces unmerged `[198, 198]` newline padding with seam-verified tokens (`47×` KL drop; lifted L1 Resident to `9/12` SWE-bench at `1.37×` shorter `MeanGen` than Gold Native).
- **`parse_special = false`:** Prevents literal `<|im_end|>` or `<think>` substrings inside source code from hijacking the KV stream.

## Quick Start

The two short paths are at the [top of this page](#kvdeck). Below is the rest.

### 0. Install

```bash
# Core runtime, CLI, Studio & KV-OS: no third-party Python packages needed to run
pip install "git+https://github.com/matlowai/KVDeck.git"

# Optional: Pure PyTorch / Hugging Face transformers playground backend
pip install "kvlink[transformers] @ git+https://github.com/matlowai/KVDeck.git"
```

### 1. Clone & Run the Zero-GPU Tests

```bash
git clone https://github.com/matlowai/KVDeck.git && cd KVDeck
pip install -e ".[dev]"          # pytest, numpy, websockets; no GPU or torch

# one test checks Python against the C++ engine and needs it built first (g++)
mkdir -p build && g++ -O2 -std=c++17 -pthread -Ibackends/llama_cpp/engine -Ibackends/llama_cpp/cuda tests/cpp/test_kvlink_llama_cpp.cpp -o build/test_kvlink_llama_cpp
pytest tests                     # tests that need torch or `pi` are skipped

# small smoke test, standard library only
python3 tests/test_kvlink_unit.py
```

### 2. Try the Pure PyTorch / Hugging Face `transformers` Playground (No C++ Build Needed)

```bash
pip install -e ".[transformers]"   # torch and friends: a large download
# Studio on a standard HF model (Olmicro NoPE, Inkling RelPos, Qwen, Llama, Gemma); the model is downloaded on first use
# (use the installed command: `python -m` also loads modules from the folder you stand in, so a foreign project could run code)
kvlink-studio \
  --host 127.0.0.1 --port 8770 \
  --adapter transformers \
  --model Qwen/Qwen2.5-3B-Instruct
```

Or launch the interactive KV-block-native Agent OS REPL (`kvdeck`; it needs `--backend` and `--adapter openai` for a plain OpenAI-compatible server).

### 3. Build the Reference `llama.cpp` Daemon (Optional `sm_120a` CUDA K-Shift Fast-Path)

This needs a **patched** llama.cpp, already built, at `../llama.cpp` (or set `LLAMA_EXP_DIR`): see [`backends/llama_cpp/`](backends/llama_cpp/).

```bash
# Portable CPU/Metal/Vulkan/CUDA build
./scripts/build_daemon.sh

# Optional multi-arch CUDA fast-path (sm_80..sm_120a, 0.947 ms f16 KV RoPE K-shift on Blackwell; bit-exact generic fallback on q8_0)
KVLINK_ENABLE_CUDA=1 ./scripts/build_daemon.sh
```

See [`backends/llama_cpp/`](backends/llama_cpp/) for the dual-context daemon (`kvlink_daemon.cpp`), [`docs/LLAMA_CPP_FLARE_PARITY_PLAN.md`](docs/LLAMA_CPP_FLARE_PARITY_PLAN.md) for the `15/15` GPU parity receipts, and [`docs/CROSS_BACKEND_CONTRACT.md`](docs/CROSS_BACKEND_CONTRACT.md) for the shared HTTP/RPC interface across `llama.cpp`, `PyTorch/transformers`, and `Flare/Helios`.

### 4. Run the OpenAI-Compatible KVDeck Workspace Server

Needs the daemon from step 3 and a GGUF model.

```bash
kvlink-server --host 127.0.0.1 --port 18095 --model /path/to/model.gguf
```

Exposes `POST /v1/chat/completions`, `/kvlink/resident/{open,open_dir,sync_dir,patch,step}`, and `/kvlink/workspace/*`.

### 5. Launch the Interactive Spatial Lens UI

From a checkout of the repository, point it at a live KVDeck / Helios endpoint (`http://127.0.0.1:8010` by default) and any local workspace directory:

```bash
python3 tools/spatial_lens/server.py \
  --host 127.0.0.1 --port 8765 \
  --backend http://127.0.0.1:8010 \
  --workspace .
```

Then open `http://127.0.0.1:8765/` for the live 3D/2D workspace, **Block Explorer**, **GPU VRAM Map**, **Old vs. New Live Proof**, and **Guided Real-GPU Labs**.

### 6. Launch KVDeck Studio (Pluggable Virtual-Memory Workspace)

**Try the [visible Codex / Astra pilot walkthrough](docs/STUDIO_PILOT.md).** Use the left coding lane with your local model, follow the [Amberwatch prompts](docs/STUDIO_PILOT.md#prompts-for-the-local-agent), and check a playable voxel scene. The guide covers private browser notes, prerequisites and isolation.

**Hidden files and commands.** Files that you hide, and common files with passwords and keys, are kept away from the model's file tools and searches. What a command prints is not checked. The two A/B coding lanes run commands without asking, and lane A works in your real folder, so a command there can still print a hidden file or change the rules in `.kvstudio/guardrails.json`. Use a copy of the project if it holds secrets. `kvdeck chat` and `kvdeckd` follow your own rules, locks, tags and cuts too. Where you have set nothing they hide less than Studio, only files with keys or passwords, and a file that you name yourself (`/mount FILE`) is loaded and can be edited in that chat, unless a deny rule of yours forbids it or it is one like `.env`, `*.pem` or `*.key`. If something is cut out of `AGENTS.md`, start a new chat. Pi reads files with tools of its own, which do not know your rules.

KVDeck Studio pairs a headless Knowledge Graph + Guardrail Reference Monitor + KV Bus kernel (`kvlink/studio/`) with hot-swappable UI skins (`studio/skins/code_ide`, `studio/SKIN_CONTRACT.md`) and reactive WebMCP UI piloting:

```bash
# Validate built-in and template skins (from a checkout)
python3 studio/validate_skin.py studio/skins/code_ide studio/skins/_template

# Without any model server: look around and watch the tutorials. Chat answers need a server.
kvlink-studio --host 127.0.0.1 --port 8770 --workspace .

# With an OpenAI-compatible server (llama.cpp, Ollama, vLLM). Studio itself is then at http://127.0.0.1:8770
kvlink-studio --adapter openai --backend http://127.0.0.1:8080 --workspace .

# With Helios / Flare (the default adapter)
kvlink-studio --backend http://127.0.0.1:8010 --workspace .
```

**How loaded files are joined** can be set for each workspace: in Studio under Settings (Memory tab; in Studio v1 the engine settings), or with `/bus join decay_blend` in `kvdeck chat`. It counts from 3 bricks on (the opening text is one of them).
`auto`, the default, uses `decay_blend` and in chats changes to `jepa_gdn_ortho_sym_norm` at 8 bricks; Studio's coding agent always uses `decay_blend`.
With 9 and 17 bricks `decay_blend` got 778 and `jepa_gdn_ortho_sym_norm` 763 of 1,120 answers right (+1.3 points, 95% range -0.5 to +3.3), with 9 alone +3.4 (+1.1 to +6.1). One seed set, one model.

**Second reader** (off by default, beside the setting above, Studio's chat only): now and then a model keeps going round in circles over files that are loaded as bricks. If it is on, KVDeck then asks the same question once more with the files as plain text and shows the answer that is ready first. An answer that has begun to appear always stays.
Replayed on 1,737 saved answers, not yet measured live: it started for 16 of them. The longest wait went from 690 to 14 seconds with 24,000 tokens loaded, but the 690 seconds were one single answer that never ended; the mean wait went from 1.3 to 0.9 seconds. It needs a free place on a server that reports its free places and memory; Flare/Helios does.

See [`docs/KVLINK_STUDIO_RFC.md`](docs/KVLINK_STUDIO_RFC.md) for the full architecture, security model, and skin authoring guide.

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`kvlink/`](kvlink/) | Python runtime: Split-Plane ECS (`ecs.py`, `systems.py`), `Keystone-KVB` (`keystone_kvb.py`), two-sided `BpeValidPagePadder` (`bpe_seam.py`), 10-Law join-table & `CuratorPolicy` (`join_table.py`), OpenAI-compatible HTTP/SSE server (`server.py`), file watcher (`watcher.py`), and client (`client.py`). |
| [`kvlink/arch/`](kvlink/arch/) | Pluggable `KVArchAdapter` registry (`rope_standard`, `olmicro_nope_gdn`, `inkling2_local_relpos`, `qwen4_gdn_mrope`, `qwen35_gdn_imrope`, `gemma4_hybrid`) + `jepa_gdn_ortho_sym_norm`. |
| [`kvlink/backends/`](kvlink/backends/) | Pure PyTorch / Hugging Face `transformers` backend (`hf_transformers.py`) & notebook helper (`playground.py`). |
| [`kvlink/os_core/`](kvlink/os_core/) | KV-block-native Agent OS: `kvdeckd` daemon (`kvdeckd.py`), **`CrossCheck`** *(B4/B9)* clean-room verifier (`crosscheck.py`), `LCARSWatchdog`, JSONL `SessionTree` (`/fork`, `/switch`), `ASTSymbolIndex`, `KVCompactor`, `ConstitutionalWatcher`, and `/reload` `ExtensionManager`. |
| [`kvlink/studio/`](kvlink/studio/) | KVDeck Studio headless kernel: `.kvcore/` Memory Cores (`memory_core.py`), `HippocampalIndex` (`hippocampal_index.py`), `AutoRouterV2` (`auto_router.py`), `AgentGateway` & MCP server (`agent_gateway.py`, `mcp_server.py`), Layer 1 Guardrails (`guardrails.py`), Knowledge Graph (`graph.py`), adapters, kernel (`kernel.py`), and HTTP/SSE server (`server.py`). |
| [`docs/course/`](docs/course/README.md) | 12-Module Interactive CPU Course (`M00–M11` lessons + 12 executable `.ipynb` permutation labs + starter `.kvcore/` bundles + Math/Systems appendices). |
| [`pi_extension/`](pi_extension/README.md) | `pi-kvdeck` — zero-npm thin `pi 1.9.0` coding-agent extension backed by local `kvdeckd`. In Pi, KVDeck works with text today: Pi keeps the files it reads in its own conversation. Stored files (memory bricks) are joined in KVDeck Studio and `kvdeck chat`. |
| [`examples/`](examples/) | 9 Colab-ready interactive notebooks (`Mid-Bus Yoink`, `Rule-Remix`, `Why Naive KV Breaks`, `Olmicro 2.7B NoPE`, `Inkling 2 Mini RelPos`, `Qwen4-35B-FP8 + KV-OS v2`, `Multi-Agent Blast Radius`, `Live Hot-Swap & 3-Regime Router`, `KV-OS v3 Coding Agent A/B`). |
| [`hf_space/`](hf_space/) | Turnkey Hugging Face Space Docker deployment with 1-env-var Pure Apache-2.0 presets (`olmicro-2.7b-gpu` ZeroGPU/T4 + `olmicro-810m-cpu` / `olmicro-275m-cpu` / `qwen35-0.8b-cpu` / `qwen25-0.5b-cpu` `$0` Free CPU Spaces). |
| [`studio/`](studio/) | KVDeck Studio 3-pane workbench shell, SDK (`studio-sdk.js`, `sdk.d.ts`), built-in `code_ide` skin, `_template` starter skin, validator (`validate_skin.py`), and [`SKIN_CONTRACT.md`](studio/SKIN_CONTRACT.md). |
| [`backends/llama_cpp/`](backends/llama_cpp/) | Reference `llama.cpp` backend patch and stateful dual-context daemon (`kvlink_daemon.cpp`). |
| [`tools/spatial_lens/`](tools/spatial_lens/) | Interactive 3D/2D Spatial Lens UI, live GPU VRAM block graph, text-to-KV explorer, and end-to-end GPU verification suites. |
| [`experiments/`](experiments/) | Reproducible benchmark harnesses (`exp1`–`exp36`), DPO glue-calibration pipelines, and JSON receipts (`experiments/results/`). |
| [`tests/`](tests/) | Zero-GPU unit & security test suites ([`tests/test_kvlink_unit.py`](tests/test_kvlink_unit.py), [`tests/test_studio_unit.py`](tests/test_studio_unit.py)). |

Documents: [to do](docs/TODO.md) · [technical report](docs/index.html) ([PDF preview](docs/papers/kvdeck_technical_report_preview.pdf)) · [scoreboard](docs/SCOREBOARD.md) · [engineering journey](docs/KVLINK_ENGINEERING_JOURNEY.md) · [Studio design](docs/KVLINK_STUDIO_RFC.md) · [backend contract](docs/CROSS_BACKEND_CONTRACT.md) · [Flare blueprint](docs/FLARE_BACKEND_AND_CROSS_POLLINATION_BLUEPRINT.md) · [BPE seam audit](docs/BPE_SEAM_AUDIT.md) · [Inkling 2 Mini](docs/STAGE33E_INKLING2_CODING.md) · [Gemma 4 control](docs/STAGE34_GEMMA4_PROPROPE_CONTROL.md) · [roadmap](ROADMAP.md)

## License & Citation

> **Naming & Provenance Note:** Originally published **December 5, 2026** as [`matlowai/KVLink`](https://github.com/matlowai/KVDeck/commit/3962776133bfb1e4ebb04baaed14ed70161b9917) (GitHub Repo ID `1485377239`); renamed **in place** to **`matlowai/KVDeck`** (preserving full commit history, original creation timestamp, and automatic GitHub redirects) to avoid naming collision with Yang et al., *KVLink: Accelerating Large Language Models via Efficient KV Cache Reuse* (NeurIPS 2025, `arXiv:2502.16002`). Internal Python package (`kvlink`), CLI commands (`kvlink-studio`), and C++/CUDA identifiers remain `kvlink` for 100% backward compatibility.

- **Code:** Dual-licensed under **[Apache License 2.0](LICENSE-APACHE)** or **[MIT License](LICENSE-MIT)**, at your option. See [NOTICE](NOTICE) and [CONTRIBUTING.md](CONTRIBUTING.md).
- **Technical Writeups, Reports & Figures (`docs/`):** Licensed under **CC-BY-4.0**.
- **Launch Video Attributions:** Voiceover reference: **CSTR VCTK Corpus `p302`** (**CC BY 4.0**). Archmage Penguin bookend cutaways steered locally with [**ComfyUI-Dials**](https://github.com/matlowai/ComfyUI-Dials) + **Pika H3 Flex**. Display HUD accents use **Type Light Sans** (CC0 1.0).

If you use KVDeck, KVBricks (`.kvb` / `KVB3` / `KVB2-FP8`), the 10 Empirical Engine Laws, or the `BpeValidPagePadder` findings in your work, please cite:

```bibtex
@software{matlow2026kvlink,
  author       = {Dylan Matlow},
  title        = {{KVDeck: Dynamic Virtual-Memory KV-Cache Linking, Ten Empirical Composition Laws, and Multi-Architecture KV Bricks for Long-Context LLMs}},
  year         = {2026},
  version      = {0.5.2},
  url          = {https://github.com/matlowai/KVDeck},
  note         = {Technical Report: https://matlowai.github.io/KVDeck/}
}
```
