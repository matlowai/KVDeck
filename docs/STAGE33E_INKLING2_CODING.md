# Stage 33E — Architecture #3 (`Inkling 2 Mini`) Zero-RoPE Real Coding Benchmarks

**Model:** `thinkingmachines/Inkling-2-Mini` (`Inkling-2-Mini-FLARE-gb202`, `0` GDN recurrent layers, `0` RoPE key rotation, `40` bounded-local `W=1024` + `8` global attention executions across 3 loop passes)  
**Engine:** Helios SM120 Architecture #3 (`feat/arch3-inkling2-arch-profile @ 72381527`, `Inkling2RelPos` mod-1152 local ring roll, `local_rings=80`, `recurrent_spans=0`)  
**Zero-Shot Configuration:** `temperature=0.0`, hard `65,536` (`64k`) output token floor, **zero LoRA**, **zero RoPE kernels**, **zero GDN state blending**, Law #9 balanced `T0` primer + Law-H2 Rich AST Back-Binder (`kvlink.join_table`).

---

## 1. Stage 33E-1 — SWE-bench Verified `eval12` (`6` SymPy + `6` Django OOD)

Receipt: [`experiments/results/stage33e_inkling2_swebench12_receipt.json`](../experiments/results/stage33e_inkling2_swebench12_receipt.json)

| Arm (`eval12`, `n=12`, `65,536` floor) | Pass@1 | SymPy / Django | Apply | MeanGen (`Median`) | MaxGen | Cutoffs | Mean Compose (`Med`) | Mean TTFT | Mean Wall (`Median`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native Gold (Contiguous Prefill)** | `9/12` (`75.0%`) | `6/6` · `3/6` | `11/12` | `16,405` (`8,121`) | `65,536` | `1` | — | `3,218.3 ms` | `167.94 s` (`82.2 s`) |
| **Zero-RoPE Modular KVDeck (`0` LoRA)** | **`9/12` (`75.0%`)** | **`6/6` · `3/6`** | **`11/12`** | `14,426` (`11,596` — mixed*) | `65,536` | **`1`** | **`3.36 ms` (`2.78 ms`)** | **`191.4 ms` (`16.82×`)** | `144.77 s` (`112.9 s` — mixed*) |
| *Multi-Brick Subset (`n=10`, `5–13` files)* | **`8/10` == `8/10`** | *`0` passes lost* | `10/10` | `9,728` vs `12,454` (mean) | `18,255` vs `46,099` | **`0` vs `0`** | **`3.85 ms` (`2.83 ms`)** | **`203.4 ms` (`15.6×`)** | `96.29 s` vs `128.18 s` (mean) |

- **Exact `12/12` task-for-task agreement (`0` native passes lost, `0` new passes gained).** Even the single `65,536`-token cutoff (`django__django-17084`, 1-file) occurred symmetrically on both Native and Modular.
- **\*Mixed Wall & Generation Length (`n=12`, single run, `temperature=0.0`):** While **`9/12 == 9/12` accuracy parity** and **`16.82×` TTFT (`3.36 ms` compose)** hold consistently across all 12 tasks, end-to-end wall clock and generation length are **mixed**: **means favor Modular** (`144.77 s` vs `167.94 s`; `14,426` vs `16,405` tok), driven largely by a single mutually-failing outlier (`django__django-16950`: `477.8 s / 46,099t` Native → `184.7 s / 18,255t` Modular), whereas **medians favor Native** (`112.9 s / 11,596t` Modular vs `82.2 s / 8,121t` Native; Modular was slower on `7/12` tasks and generated more tokens on `6/12`; excluding `django-16950` and the symmetric cutoff, means are virtually tied at `87.7 s` vs `87.3 s` and `8,932t` vs `8,523t`).
- **Consistent with Zero-GDN Hypothesis (vs. Stage 31B `Qwen3.8-27B`):** On the same `eval12` pack, `Inkling 2 Mini` (`0` GDN, `0` RoPE, Helios, `T=0.0`) achieved **`100.0%`** zero-shot modular retention (`9/12 == 9/12`, `0` LoRA), whereas `48`-GDN `Qwen3.8-27B-Q8_0` (`llama.cpp`, `T=1.0`, seeds `3000+i`) retained **[`75.0%`](https://github.com/matlowai/KVDeck/commit/82e426dcc17d02f39d9e24fd7a54fc9007d220a1)** (`8/12 → 6/12`, `3/6` SymPy + `3/6` Django parity, `+33.2%` CoT). Because those two runs differ in model, engine, and sampling (`n=12`, Fisher exact `p ≈ 0.2`), this result is **consistent with** — not an isolated causal proof of — the zero-GDN recurrent-seam hypothesis.

### Per-Task Breakdown (`eval12`)

| Task | Files → Bricks | Linked Tok | Native Pass / Gen / TTFT | Modular Pass / Gen / Link / TTFT |
| :--- | :---: | :---: | :---: | :---: |
| `sympy__sympy-24661` | `5F → 6B` | `42,624` | `PASS` · `15,399t` · `3,476.8 ms` | **`PASS`** · `10,716t` · `14.08 ms` · `200.2 ms` (`17.4×`) |
| `sympy__sympy-24562` | `1F → 1B` | `45,184` | `PASS` · `6,787t` · `4,089.4 ms` | **`PASS`** · `10,292t` · `0.95 ms` · `98.4 ms` (`41.6×`) |
| `sympy__sympy-24539` | `5F → 6B` | `49,664` | `PASS` · `1,523t` · `4,531.9 ms` | **`PASS`** · `769t` · `3.15 ms` · `165.8 ms` (`27.3×`) |
| `sympy__sympy-24443` | `5F → 6B` | `39,168` | `PASS` · `8,061t` · `3,312.8 ms` | **`PASS`** · `14,775t` · `2.81 ms` · `144.7 ms` (`22.9×`) |
| `sympy__sympy-24213` | `13F → 14B` | `46,848` | `PASS` · `7,233t` · `3,647.4 ms` | **`PASS`** · `4,817t` · `3.34 ms` · `274.0 ms` (`13.3×`) |
| `sympy__sympy-24066` | `13F → 14B` | `46,848` | `PASS` · `11,368t` · `4,072.5 ms` | **`PASS`** · `14,201t` · `2.93 ms` · `204.4 ms` (`19.9×`) |
| `django__django-17087` | `10F → 11B` | `39,296` | `PASS` · `3,185t` · `3,535.6 ms` | **`PASS`** · `4,628t` · `2.85 ms` · `198.2 ms` (`17.8×`) |
| `django__django-17084` | `1F → 1B` | `32,256` | `CUTOFF` · `65,536t` · `2,727.5 ms` | `CUTOFF` · `65,536t` · `0.87 ms` · `164.4 ms` (`16.6×`) |
| `django__django-17029` | `5F → 6B` | `10,880` | `PASS` · `441t` · `778.2 ms` | **`PASS`** · `1,145t` · `1.58 ms` · `109.6 ms` (`7.1×`) |
| `django__django-16950` | `5F → 6B` | `34,176` | `FAIL (app)` · `46,099t` · `2,744.1 ms` | `FAIL (app)` · `18,255t` · `2.50 ms` · `221.7 ms` (`12.4×`) |
| `django__django-16938` | `12F → 13B` | `32,000` | `FAIL (app)` · `8,181t` · `2,838.3 ms` | `FAIL (app)` · `15,502t` · `2.48 ms` · `320.8 ms` (`8.8×`) |
| `django__django-16901` | `11F → 12B` | `36,608` | `PASS` · `23,047t` · `2,865.0 ms` | **`PASS`** · `12,476t` · `2.76 ms` · `194.1 ms` (`14.8×`) |

---

## 2. Stage 33E-2 — External `RepoQA` (`4` Repos, `40` Paired Questions, up to `135.6k` Tokens)

Receipt: [`experiments/results/stage33e_inkling2_repoqa_receipt.json`](../experiments/results/stage33e_inkling2_repoqa_receipt.json)

Each repository is compiled **once** into cohesive bricks (`pack_cohesive_files`), linked in `3.7–6.1 ms`, and queried across all `10` questions with zero workspace re-prefill, paired against full contiguous Native Gold prefill.

| Repository | Files → Bricks | Linked Tok | Native Strict (`Func`) | Modular Strict (`Func`) | Compose | Native → Modular TTFT (`Speedup`) | Mean Wall (`Nat → Mod`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `marshmallow-code/marshmallow` | `11F → 7B` | `56,192` | `10/10` (`10/10`) | **`10/10` (`10/10`)** | `3.71 ms` | `4,754.5 → 215.8 ms` (**`22.04×`**) | `24.80 → 13.82 s` (`1.79×`) |
| `Ciphey/Ciphey` | `44F → 15B` | `63,744` | `10/10` (`10/10`) | **`10/10` (`10/10`)** | `3.77 ms` | `5,566.6 → 487.6 ms` (**`11.42×`**) | `23.68 → 17.71 s` (`1.34×`) |
| `reactive-python/reactpy` | `39F → 13B` | `71,808` | `10/10` (`10/10`) | **`10/10` (`10/10`)** | `4.49 ms` | `6,750.3 → 587.4 ms` (**`11.49×`**) | `44.97 → 48.14 s` (`0.93×`) |
| `psf/black` | `24F → 14B` | **`135,552`** | `10/10` (`10/10`) | **`10/10` (`10/10`)** | **`6.05 ms`** | `14,833.9 → 524.6 ms` (**`28.28×`**) | `33.97 → 27.73 s` (`1.23×`) |
| **Total (`40` Questions)** | **`118F → 49B`** | `56k–135.6k` | **`40/40` (`100.0%`)** | **`40/40` (`100.0%`)** | **`4.51 ms`** | **`7,976.3 → 453.8 ms` (`17.58×`)** | **`31.85 → 26.85 s`** (`med 1.43×`) |

- **Output Telemetry (`65,536` floor):** Native `MeanGen=2,352.1` (`Median=1,844.5`, `MaxGen=19,530`, `Cutoffs=0`) · Modular `MeanGen=2,579.1` (`Median=1,777.0`, `MaxGen=26,259`, `Cutoffs=0`).
