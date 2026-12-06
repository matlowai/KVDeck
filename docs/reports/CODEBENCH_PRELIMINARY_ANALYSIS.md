# CodeBench Analysis — LongBench v2 Code (`12/12` Full Sweep + `4/4` `64k` Rerun)

**Updated:** `2026-12-06 00:04 EST` *(RepoQA `40Q` & SWE-bench Verified `12` repos queued next under 4-arm `64k` floor)*  
**Raw Receipts:**
- Full 12-task `8k`-cap sweep (`26.5k → 101.8k` tok): [codebench_lbv2_12task_8k.json](../../experiments/results/codebench_lbv2_12task_8k.json)
- 4 clipped tasks re-run under hard `64k` (`max_new=65536`, `n_ctx=196608`, `b0 >= 512t`): [codebench_lbv2_clipped64k_results.json](../../experiments/results/codebench_lbv2_clipped64k_results.json)

**Model & Hardware:** `Qwen4-35B-A3B UD-Q6_K_XL` (`Q8_0` KV = `14.10 KB/tok`), `temp = 0.60`, `top_p = 0.95`, `blackforge` GPU 0 (`RTX PRO 6000 96 GiB`, Blackwell `sm_120a`).

---

## 1. Full `12/12` LongBench v2 Code (`26.5k → 101.8k` tok, Prior `8,192`-Cap Run)

| Arm | Acc (`12`) | `8k` Cutoffs | MeanGen | MaxGen | Mean NLL (↓) | Mean KL (↓) | Asm ms | Asm Equiv tok/s | E2E Equiv tok/s | Speedup vs Native |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`arm0_native_prefill`** | `9/12` (75%) | `1/12` (`lbv2_10`) | `2,731` | `8,192` | **`0.2559`** | `0.0000` | `8,936.7` | `7,454` | `7,414` | `1.0×` |
| **`arm2_warm512_neutral`** | **`10/12` (83%)** | **`0/12`** | **`1,855`** | `5,382` | `0.4633` | `0.0119` | `135.4` | `491,828` | **`407,659`** | **`55.0×`** |
| **`arm4_repomap_file_binder`** | **`9/12` (75%)** | **`0/12`** | `2,122` | `6,273` | **`0.4087`** | **`0.0076`** | `141.9` | `473,266` | **`301,916`** | **`40.7×`** |
| **`arm1_cold_file`** | `9/12` (75%) | `0/12` | `2,423` | `5,089` | `0.4628` | `0.0141` | `140.5` | `474,109` | `360,337` | `48.6×` |
| **`arm5_repomap_ast_binder`** | `7/12` (58%) | `1/12` | `2,676` | `8,192` | `0.4575` | `0.0139` | `156.2` | `431,309` | `297,594` | `40.1×` |
| **`arm6_repomap_ast`** | `7/12` (58%) | **`3/12`** | `3,325` | `8,192` | `0.4879` | `0.0617` | `145.9` | `461,855` | `354,574` | `47.8×` |
| **`arm3_repomap_file`** *(no binder)* | `6/12` (50%) | `1/12` | `3,198` | `8,192` | `0.3965` | `0.0173` | `132.0` | `508,582` | `381,259` | `51.4×` |

---

## 2. Hard `64k` (`max_new=65536`, `n_ctx=196608`, `b0 >= 512t`) Rerun of the 4 Clipped Tasks

Re-running `lbv2_01` (`26.5k`), `lbv2_03` (`50.4k`), `lbv2_04` (`56.0k`), and `lbv2_10` (**`101,792` tok, `52` files / `65` AST bricks**) across the 4 surgical arms immediately confirmed how much the `8k` cap had distorted `arm0` and `arm6`:

| Arm | Acc (`4` clipped) | Cutoffs (`64k`) | MeanGen | MaxGen | Mean NLL (↓) | Mean KL (↓) | Asm ms | Asm Equiv tok/s | E2E Equiv tok/s | Speedup vs Native |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`arm0_native_prefill`** | **`4/4` (100%)** | **`0/4`** | `2,194` | `4,380` | **`0.2739`** | `0.0000` | `7,665.0` | `7,655` | `7,609` | `1.0×` |
| **`arm2_warm512_neutral`** | **`4/4` (100%)** | **`0/4`** | `3,720` | `4,746` | `0.3773` | `0.0100` | `137.9` | `425,512` | **`319,799`** | **`42.0×`** |
| **`arm4_repomap_file_binder`** | `3/4` (75%) | **`0/4`** | `3,835` | `5,810` | **`0.3756`** | **`0.0094`** | `139.0` | `427,452` | **`269,082`** | **`35.4×`** |
| **`arm6_repomap_ast`** | `3/4` (75%) | **`0/4`** | `6,014` | **`10,730`** | `0.5187` | `0.0096` | `147.7` | `403,426` | `308,669` | `40.6×` |

**Per-Task `64k` Breakdown:**
- `lbv2_01_6708a096` (`26,467t`, `b0=512t`, `9F/19A`): `A0=1/1 | A2=1/1 | A4=1/1 | A6=1/1`
- `lbv2_03_66f530ce` (`50,356t`, `b0=951t`, `26F/39A`): `A0=1/1 | A2=1/1 | A4=1/1 | A6=1/1`
- `lbv2_04_66ecf139` (`55,951t`, `b0=512t`, `3F/27A`): `A0=1/1 | A2=1/1 | A4=0/1 | A6=0/1`
- `lbv2_10_66f3cb88` (**`101,792t`**, `b0=1124t`, `52F/65A`): **`A0=1/1 | A2=1/1 | A4=1/1 | A6=1/1`**

---

## 3. Key Findings & Planned Negative-Control Ablations

1. **Exact Native Parity Up to `101.8k` Tokens at `42–55×` E2E Speedup:**
   - Combining the `64k` rerun with the full 12-task sweep puts **`arm2_warm512_neutral` at `10/12` (83%, matching Native's repaired `10/12`)** at **`408k tok/s` (`55×` faster than Native)** and **`0` cutoffs**.
   - **`arm4_repomap_file_binder`** holds the **lowest KL (`0.0076` across 12 tasks; `0.0094` on the 4-task `64k` rerun)** and **lowest brick NLL (`0.3756` on `64k`)**, hitting `41×` e2e speedup (`302k tok/s`).
2. **Hard `64k` Floor Immediately Vindicated:**
   - Removing the `8,192` cap allowed `arm0_native_prefill` to recover `lbv2_10` (`101.8k`) cleanly (`4/4`), and allowed `arm6_repomap_ast` to finish a **`10,730`-token `<think>` trace**, jumping `arm6` from `1/4 → 3/4` (`7/12 → 9/12` overall) while revealing its `~2×` higher thinking-token cost (`6,014` vs `3,720` mean gen tok) and elevated NLL (`0.5187` vs `0.3756`).
3. **Why We Will Re-Run Failing Arms (`arm1`, `arm3`, `arm5`) at `64k` After the Fast 4-Arm Campaign:**
   - Running the 4 surgical arms (`arm0`, `arm2`, `arm4`, `arm6`) through **RepoQA (40Q)** and **SWE-bench Verified (12 repos)** first gives rapid signal on non-MCQ coding tasks.
   - Afterwards, running the weaker/negative-control arms (`arm1_cold_file`, `arm3_repomap_file` front-only without Back Binder, `arm5_repomap_ast_binder`) under the exact same `64k` harness will cleanly isolate the causal failure modes of missing warm-manifold entry, missing Back Join-Table binding, and sub-file AST splitting.
