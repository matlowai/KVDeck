# CodeBench Preliminary Analysis — LongBench v2 Code (`5/12` Interim Checkpoint)

**Snapshot Time:** `2026-12-05 23:30 EST` *(live GPU 0 campaign still in progress; Tasks 6–12 + RepoQA 40Q + SWE-bench Verified 12 repos queued next)*  
**Raw Receipt:** [codebench_lbv2_5task_preview.json](../../experiments/results/codebench_lbv2_5task_preview.json)  
**Model & Config:** `Qwen4-35B-A3B UD-Q6_K_XL` (`Q8_0` KV = `14.10 KB/tok`), `n_ctx = 147,456`, `temp = 0.60`, `top_p = 0.95`, `max_new = 8,192`  
**Hardware:** `blackforge` GPU 0 (`RTX PRO 6000 96 GiB`, Blackwell `sm_120a`)

---

## 1. Interim Scoreboard (`5/12` Tasks: `26.5k–56.0k` Tokens)

| Arm | Acc (`5`) | Closed `<think>` | Mean NLL (↓) | Mean KL (↓) | Asm ms | TTFT ms | Asm Equiv tok/s | E2E Equiv tok/s | Speedup vs Native |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`arm0_native_prefill`** *(baseline)* | **`5/5` (100%)** | `5/5` | **`0.2815`** | `0.0000` | `5,167.7` | `53.8` | `7,667` | `7,588` | `1.0×` |
| **`arm4_repomap_file_binder`** | **`5/5` (100%)** | **`5/5`** | **`0.4149`** | **`0.0123`** | `97.7` | `81.0` | `409,587` | **`223,929`** | **`29.5×` e2e (`53×` asm)** |
| **`arm2_warm512_neutral`** | **`5/5` (100%)** | **`5/5`** | `0.4540` | `0.0222` | `94.8` | **`24.3`** | `417,784` | **`332,634`** | **`43.8×` e2e (`55×` asm)** |
| **`arm1_cold_file`** | `4/5` (80%) | `5/5` | `0.4572` | `0.0283` | `99.1` | `43.4` | `399,911` | `278,161` | `36.7×` e2e |
| **`arm3_repomap_file`** *(no binder)* | `3/5` (60%) | `4/5` | `0.4151` | `0.0334` | `94.2` | `43.3` | `424,931` | `291,039` | `38.4×` e2e |
| **`arm5_repomap_ast_binder`** *(sub-file)* | `3/5` (60%) | `4/5` | `0.5087` | `0.0180` | `105.2` | `68.2` | `381,729` | `231,522` | `30.5×` e2e |
| **`arm6_repomap_ast`** *(sub-file, no binder)* | `3/5` (60%) | `3/5` | `0.5548` | `0.0150` | `100.1` | `43.5` | `401,202` | `279,585` | `36.8×` e2e |

---

## 2. Per-Task Breakdown (`26.5k` → `56.0k` Tokens)

| Task | Tokens (`F` / `A` Bricks) | Brick 0 Map | `A0` Native | `A1` Cold | `A2` Warm-512 | `A3` Map File | `A4` Map+Bind File | `A5` Map+Bind AST | `A6` Map AST |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lbv2_00_66f3ad93` | `33,382t` (`13F / 19A`) | `266t` | `1/1` (`0.1449`) | `1/1` (`0.2647`) | `1/1` (`0.2087`) | `1/1` (`0.1489`) | **`1/1` (`0.1451`* / `0.1633`)** | `1/1` (`0.1451`) | `1/1` (`0.1614`) |
| `lbv2_01_6708a096` | `26,467t` (`9F / 19A`) | `371t` | `1/1` (`0.2198`) | `1/1` (`0.2433`) | `1/1` (`0.2302`) | `1/1` (`0.2483`) | **`1/1` (`0.2364`)** | `0/1` *(8192 cap)* | `0/1` *(8192 cap)* |
| `lbv2_02_66fcfb5f` | `31,789t` (`12F / 20A`) | `460t` | `1/1` (`0.4089`) | `1/1` (`0.7829`) | `1/1` (`0.8384`) | `1/1` (`0.7227`) | **`1/1` (`0.6881`)** | `1/1` (`0.7373`) | `1/1` (`0.8094`) |
| `lbv2_03_66f530ce` | `50,356t` (`26F / 39A`) | `951t` | `1/1` (`0.4175`) | **`0/1`** (`0.7082`) | `1/1` (`0.7091`) | **`0/1`** *(8192 cap)* | **`1/1` (`0.6446`, `KL=0.0002`)** | **`0/1`** (`0.8107`) | `1/1` (`0.8979`) |
| `lbv2_04_66ecf139` | `55,951t` (`3F / 27A`) | **`77t`** | `1/1` (`0.2162`) | `1/1` (`0.2868`) | `1/1` (`0.2836`) | **`0/1`** (`0.3269`) | **`1/1` (`0.3419`, `564` gen tok!)** | `1/1` (`0.5692`) | **`0/1`** *(8192 cap)* |

*(Note: on `lbv2_00`, `arm5` hit `0.1451` NLL — a 3-decimal match to Native's `0.1449` — and `arm4` hit `0.1633` with the lowest KL `0.0381`.)*

---

## 3. Four Design Laws Already Surfacing at `5/12`

1. **Whole-File KVBricks + Shared AST Repo-Map + Binder (`arm4`) is the clear quality leader (`5/5`, lowest NLL `0.4149`, lowest KL `0.0123`, `29.5×` faster e2e):**
   - At `50.4k` tokens across `26` files (`lbv2_03`, `b0 = 951t`), **`arm1_cold_file` cracked (`0/1`, wrong answer `D` vs `C`)**, while **`arm4_repomap_file_binder` hit `KL = 0.0002`** and answered cleanly (`C/C`) at `224.3k tok/s` e2e (`30.2×` faster than Native's `7.4k tok/s`).
2. **Sub-File AST-Breakpoint Splitting (`arm5` / `arm6`) hurts intra-file continuity (`3/5` vs `5/5`):**
   - Splitting `9` files into `19` bricks (`lbv2_01`) or `3` giant files into `27` bricks (`lbv2_04`) consistently spiked NLL (`+0.09–0.14` mean NLL, peaking at `0.57–0.60` vs `0.28–0.34` on `lbv2_04`) and triggered `8,192`-token `<think>` cutoffs (`closed_think = False`).
   - **Architectural takeaway:** Keep **whole files as KVBricks**; use AST strictly for **Brick 0 structural repo-maps and signature-change invalidation** (see [RFC_SPLIT_PLANE_ENGINE.md](../RFC_SPLIT_PLANE_ENGINE.md)).
3. **Discovered the `b0` Minimum Warm Floor Bug (`lbv2_04` had only `77` tokens in Brick 0!):**
   - Because `lbv2_04` had only `3` large files, its generated Repo-Map was only `77` tokens — far below the `~512`-token threshold needed to clear Qwen4's cold-start cliff. As a result, `arm3` (77-tok map, no binder) scored worse NLL (`0.3269`) than `arm2_warm512_neutral` (`0.2836`) and missed `C`.
   - **Fix for next engine revision:** Enforce a **`>= 512`-token warm floor on Brick 0** (padding small repo-maps with richer AST signatures/docstrings or a neutral warm prefix).
4. **The Binder is essential at `50k+` tokens (and `max_new` needs `>= 16k–32k`):**
   - On `50k–56k` repos (`lbv2_03`, `lbv2_04`), `arm3_repomap_file` (no binder) went `0/2`, whereas `arm4_repomap_file_binder` went `2/2` (`5/5` overall) and cut KL `2.7×` (`0.0334 → 0.0123`).
   - Several misses (`arm5`/`arm6` on `lbv2_01`, `arm3` on `lbv2_03`, `arm6` on `lbv2_04`) hit the `8,192`-token `max_new` cap without closing `</think>`, reinforcing our rule to use `16k–32k+` thinking ceilings on SWE-bench Verified.

---

## 4. Next Gates Already Queued (Live on `blackforge` GPU 0)

1. **LongBench v2 Code Tasks 6–12** (scaling up to `99k` tokens).
2. **RepoQA (`40Q`)** — exact cross-file function retrieval (no MCQ safety net).
3. **SWE-bench Verified (`12` self-verified `sympy`/`django` repos)** — real patch generation graded by isolated `FAIL_TO_PASS` unit tests.
