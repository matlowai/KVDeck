# Module 2 (`M02`) — Composing `.kvb` Bricks & The Geometry of Interference

> **Navigation:** [← M01: Hybrid Memory](M01_hybrid_memory.md) · [Course Index](../README.md) · [Math Primer](../APPENDIX_MATH_PRIMER.md) · [Systems & Hardware](../APPENDIX_SYSTEMS_AND_HARDWARE.md) · [Interactive Notebook (`M02`)](../notebooks/M02_kvb_composition_geometry.ipynb) · [M03: Boundaries & Hives →](M03_boundaries_and_hives.md)  
> **Prerequisites:** `M01` (Attention KV vs. GDN fast weights) + basic Gram matrices & eigendecomposition ([Math Primer](../APPENDIX_MATH_PRIMER.md)).  
> **Unifying Laws in Action:** **L2 · Curved Geometry > Flat Euclidean** & **L1 · Honest Measurement**.

---

## Beat 1 · Core Text: Intuition, Code, Exact Math & Lab Receipts

### 1. The Physical Problem: Two Memory Planes, Two Very Different Composition Laws

In `M01` we saw that a `.kvb` brick extracted from a hybrid model like **`Qwen4-35B-A3B`** (`30` Gated DeltaNet layers + `10` Full/QSA Attention layers) stores two physically distinct kinds of memory:

1. **The Attention KV Plane (`O(L)` episodic table):** Per-token `(K, V)` pages living in the paged KV arena. Composing $K$ bricks here is *additive in sequence length*: concatenate the page tables and apply an exact 2D orthogonal RoPE/MRoPE rotation $R(\Delta p)$ to the stored keys so brick $k$ sits cleanly at its new mounted offset `cursor = new_start`. Because $R(\Delta p)$ is an orthogonal rotation, it preserves inner products identically and even **commutes with per-layer FP8 `k_descale` scalars** (`helios/src/kvlink/kvb2_fp8_mrope_shift.cu::kvb2_batch_copy_shift_main_k_fp8`).
2. **The GDN Recurrent State Plane (`O(1)` fast-weight associative matrix):** Every GDN head ends brick $k$ with a single fixed-size matrix $S_k \in \mathbb{R}^{d_k \times d_v}$ (for `Qwen4-35B-A3B`: `30` layers × `32` heads × `128 × 128` = `15,728,640` floats per brick!). You **cannot concatenate** $K$ recurrent states—the next token's forward pass expects *one* matrix $S_{\text{comp}} \in \mathbb{R}^{d_k \times d_v}$ per head.

Look directly at the production orchestration path in [`kvlink/arch/base.py`](../../../kvlink/arch/base.py):
- `KVArchAdapter.compose_bricks()` relocates and concatenates the attention KV tensors, then delegates the recurrent matrices $\{S_1, \dots, S_K\}$ to `compose_recurrent_tensors()`.
- Five composition modes are implemented in `VALID_RECURRENT_COMPOSE_MODES`:
  - `naive_zero` — wipes recurrent memory to zero (catastrophic on GDN-heavy models).
  - `naive_last` — keeps only $S_K$, silently erasing bricks $1 \dots K-1$.
  - `decay_blend` — sequential exponential moving average $\text{acc}_i = \gamma\,\text{acc}_{i-1} + (1 - \gamma)\,S_i$ (default $\gamma = 0.65$).
  - `jepa_gdn_ortho_norm` — `S_warm`-centered per-head 2-pass Modified Gram-Schmidt + Frobenius `norm_preserve`.
  - `jepa_gdn_ortho_sym_norm` — `S_warm`-centered per-head **Löwdin symmetric orthogonalization** ($C^{+/2}$) + Frobenius `norm_preserve`.

#### Why `decay_blend` Peaks at `K=4` and Collapses at `K >= 8` (The Inverted-U)

Suppose each brick writes a clean memory delta $\Delta S_k = S_k - S_{\text{warm}}$ relative to a shared warm prefix state $S_{\text{warm}}$ (the system prompt / BOS sink). Under `decay_blend(0.65)`, the weight surviving on **Brick 1** after mounting $K$ bricks is:

$$w_1^{\text{decay}}(K) = \gamma^{K-1}$$

- At **$K = 2$**: $0.65^1 = 0.650$ (healthy).
- At **$K = 4$**: $0.65^3 = 0.2746$ (still usable—balancing recency bias against cross-brick noise, yielding our `K=4` peak!).
- At **$K = 8$**: $0.65^7 = \mathbf{0.04902}$ — Brick 1 is attenuated to **4.9%** of its signal (**7.2× weaker** than equal orthogonal energy $1/\sqrt{8} \approx 0.3536$)! Meanwhile, overlapping background directions shared across bricks accumulate constructively into a **Marchenko-Pastur interference bulk**, drowning out early bricks' unique key-value associations.

```mermaid
flowchart LR
    B1["Brick 1..K States<br/>S_k (30x32x128x128)"] --> Sub["Center around S_warm<br/>dS_k = S_k - S_warm"]
    Sub --> Gram["Kernel 10: FP64 Gram<br/>C_ij = <d_hat_i, d_hat_j> (KxK)"]
    Gram --> Solve["Kernel 11: 1-Warp FP64 Jacobi<br/>w = C^{+/2} n  ->  alpha_k"]
    Solve --> Apply["Kernel 12: Fused Apply<br/>S_comp = S_warm + sum_k alpha_k dS_k"]
    Apply --> Out["Composed GDN State<br/>normR = 1.000, 0 order drift"]
```

---

### 2. Minimal Exact Math: Ordered MGS vs. Löwdin `C^{+/2}` & The 6-Line Gram-Reduction Proof

For each GDN layer and head independently, flatten the $d_k \times d_v$ delta matrix into a vector of length $D = d_k d_v$ (`16,384` in Qwen4):

$$\Delta S_k = S_k - S_{\text{warm}} \in \mathbb{R}^{D}, \qquad n_k = \|\Delta S_k\|_F, \qquad \hat{d}_k = \frac{\Delta S_k}{n_k} \quad (k = 1, \dots, K).$$

Before choosing a merge rule, [`measure_gdn_interference()`](../../../kvlink/arch/base.py) diagnoses the geometry in zero forward passes by computing the pairwise cosine Gram matrix $C_{ij} = \langle \hat{d}_i, \hat{d}_j \rangle$ (`mean_c_ij >= 0.55` flags overlapping/competing bricks vs. orthogonal subsystem bricks).

#### Two Orthogonalization Geometries

1. **Sequential Modified Gram-Schmidt (`jepa_gdn_ortho_norm`):**
   Projects each brick $\Delta S_k$ perpendicular to the span of earlier bricks $\{q_1, \dots, q_{k-1}\}$ (using 2-pass re-orthogonalization in `_gs_orthogonalize_sum` for numerical precision). It kills duplicate double-counting, **but breaks permutation symmetry**: Brick 1 keeps 100% of any shared direction while Brick $K$ keeps only its residual—making the composed mind depend on arbitrary mounting order!
2. **Order-Invariant Löwdin Symmetric Orthogonalization (`jepa_gdn_ortho_sym_norm`):**
   Finds the unique orthonormal frame $\tilde{D} = C^{+/2} \hat{D}$ that is **closest in Frobenius norm** to the original unit deltas $\hat{D}$, treating all $K$ bricks identically!

#### The 6-Line Exact Gram-Reduction Proof (Why `16,384`-d Orthogonalization Runs in `0.62 ms`)

At first glance, orthogonalizing $K$ matrices of size $128 \times 128$ across `30 × 32 = 960` heads looks like a massive $O(K^2 D)$ tensor factorization requiring multiple passes over VRAM. **It is not.** The entire $D$-dimensional Löwdin orthogonalization *and* Frobenius norm-preservation collapses identically to $K$ scalar weights $\alpha_1, \dots, \alpha_K$ solved inside a tiny $K \times K$ Gram matrix:

1. **Stack unit deltas & norms:** Let $\hat{D} \in \mathbb{R}^{K \times D}$ have rows $\hat{d}_k^\top$, $n = (n_1, \dots, n_K)^\top \in \mathbb{R}^K$, and $C = \hat{D}\hat{D}^\top \in \mathbb{R}^{K \times K}$ be the symmetric cosine Gram matrix ($C_{ij} = \langle \hat{d}_i, \hat{d}_j \rangle$).
2. **Form the Löwdin frame:** Eigendecompose $C = V \Lambda V^\top$ and form its Moore-Penrose inverse square root $C^{+/2} = V \Lambda^{+/2} V^\top$ (zeroing eigenvalues $\lambda_r \le \varepsilon_{\text{tol}} = 10^{-6}$ so collinear/duplicate bricks produce zero ghost modes). The symmetrically orthogonalized unit deltas are $\tilde{D} = C^{+/2} \hat{D} \in \mathbb{R}^{K \times D}$.
3. **Norm-weighted combination:** Re-weight each orthogonalized unit brick by its original norm $n_k$ and sum:
   $$\Delta S_{\text{raw}} = n^\top \tilde{D} = n^\top \!\left(C^{+/2} \hat{D}\right).$$
4. **Move the parentheses left (associativity):** Because $C^{+/2}$ is symmetric, $n^\top C^{+/2} = (C^{+/2} n)^\top =: w^\top \in \mathbb{R}^{1 \times K}$, so:
   $$\Delta S_{\text{raw}} = w^\top \hat{D} = \sum_{k=1}^{K} w_k \hat{d}_k.$$
5. **Compute the exact norm inside $K \times K$ space (zero $D$-pass!):**
   $$\|\Delta S_{\text{raw}}\|_F^2 = w^\top (\hat{D}\hat{D}^\top) w = w^\top C w = n^\top C^{+/2} C C^{+/2} n = n^\top P_{\text{range}(C)} n.$$
6. **Fold exact Frobenius `norm_preserve` into scalars $\alpha_k$:** Without rescaling, summing $K$ orthogonal deltas inflates the state norm by $\sqrt{K}$ (`normR` $= \sqrt{K}$), pushing downstream GDN readouts out of distribution! Matching $\|\Delta S_{\text{comp}}\|_F$ to the mean single-brick norm $\bar{n} = \frac{1}{K}\sum_k n_k$ gives $\text{scale} = \bar{n} / \sqrt{w^\top C w}$ and final scalar weights:
   $$\alpha_k = \frac{\text{scale} \cdot w_k}{n_k}, \qquad S_{\text{comp}} = S_{\text{warm}} + \sum_{k=1}^{K} \alpha_k \Delta S_k.$$

**Four mathematical invariants fall out immediately** (unit-tested in [`tests/test_jepa_gdn_ortho.py`](../../../tests/test_jepa_gdn_ortho.py)):
- **Exact $K=1$ identity:** $C = [1] \Rightarrow \alpha_1 = 1 \Rightarrow S_{\text{comp}} = S_1$.
- **Exact $K!$ permutation invariance:** Permuting rows of $\hat{D}$ by any permutation matrix $\Pi$ transforms $C \mapsto \Pi C \Pi^\top$, $w \mapsto \Pi w$, and leaves $w^\top \hat{D} = \sum_k \alpha_k \Delta S_k$ bit-for-bit invariant up to floating-point associativity!
- **Zero double-counting on duplicates:** For $[S_1, S_1]$, $C = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}$ has eigenvalues $\{2, 0\}$. The zero mode is truncated by `eig_tol`, giving $w_1 = w_2 = n_1 / \sqrt{2}$, $\text{scale} = 1/\sqrt{2}$, $\alpha_1 = \alpha_2 = 1/2$, and $S_{\text{comp}} = S_1$ with **`normR == 1.000`**!
- **Exact equal energy on orthogonal bricks:** For $K=8$ orthogonal equal-norm bricks, $C = I_8$, $\alpha_k = 1/\sqrt{8} \approx 0.3536$ for *every* brick (including Brick 1—7.2× stronger than `decay_blend(0.65)`'s `0.0490`!).

---

### 3. Systems Engineering: `339 ms` PCIe → `0.62 / 1.38 ms` SM120 CUDA & `ManifestViewCache` LRU

Because the 6-line proof reduces orthogonalization to a $K \times K$ scalar solve, we eliminated `104–339 ms` of host-side PCIe `DtoH/HtoD` round-trips by writing **three zero-spill FP64 SM120 Blackwell CUDA kernels** in `helios/src/kvlink/kvb2_fp8_mrope_shift.cu` (wired through `helios/src/kvlink.rs` and `helios/src/server/runtime/kvlink.rs`):

| Kernel | Role | Precision & Hardware Trick |
|---|---|---|
| **Kernel 10 · `kvb2_batch_gdn_ortho_gram`** | Computes $G_{ij} = \langle \Delta S_i, \Delta S_j \rangle$ across all `30 × 32 = 960` heads in parallel | Template-specialized `gdn_ortho_gram_fixed<2..8>`, FP64 accumulation to avoid cancellation error |
| **Kernel 11 · `kvb2_batch_gdn_ortho_solve`** | 1 warp per head solves the $K \times K$ Gram problem (`MGS` or Löwdin cyclic Jacobi) and emits `alpha[0..K-1]` | Runs **entirely in registers + shared memory** (`8×8` FP64 = `512 bytes`/head!), zero global spills |
| **Kernel 12 · `kvb2_batch_gdn_ortho_apply`** | Fused linear combination $S_{\text{warm}} + \sum_k \alpha_k \Delta S_k$ | Single VRAM streaming pass with FP64 accumulation, cast to native state dtype |

#### Verified Live Blackwell RTX PRO 6000 Benchmarks (`Qwen4-35B-A3B`, `30×32×128×128`)

| Benchmark Stage | Host-PCIe Baseline | SM120 CUDA (`flare-h7-jepa-ortho-cuda`) | Speedup / Precision |
|---|---|---|---|
| **Kernel Microbench `K=2`** (`MGS / sym_norm`) | — | **`0.423 ms` / `0.431 ms`** | `max_rel_err <= 7.83e-8` |
| **Kernel Microbench `K=4`** (`MGS / sym_norm`) | `104 ms` | **`0.622 ms` / `0.629 ms`** | **`~165×` kernel** |
| **Kernel Microbench `K=8`** (`MGS / sym_norm`) | `190–339 ms` | **`1.377 ms` / `1.396 ms`** | **`200×–300×` kernel** |
| **Live HTTP `/v1/kv/mount` `K=4` (Cold)** | `104 ms` | **`3.00 ms`** | **`34.7×` end-to-end** |
| **Live HTTP `/v1/kv/mount` `K=8` (`MGS / sym_norm`)** | `339.58 ms` / `190.14 ms` | **`4.11 ms` / `4.85 ms`** (warm `1.48–1.54 ms`) | **`82.7×` / `39.2×` end-to-end** |

#### Arena Pressure Safety: `ManifestViewCache::evict_lru_idle`

Mounting composed views allocates fresh relocated KV pages inside Helios's bounded VRAM arena. Without LRU eviction of idle composed views, long multi-query sessions exhaust the arena and return HTTP `507 Insufficient Storage`.
- **Verified `72G` Arena Oversubscription Stress Test:** Starting from `28,516` free KV pages, we mounted `24` distinct composed views totaling `48,468` fresh pages (**`1.70×` arena oversubscription**). `ManifestViewCache::evict_lru_idle` automatically reclaimed idle views with **`0` HTTP `507`/`503` errors**, and post-eviction telemetry returned `free = 74,048 / 74,048` pages (**`0` leaked pages**).

---

### 4. Production `K`-Regime Law & Honest Nulls

#### The Production `K`-Regime Selection Law (`kvlink/studio/auto_router.py::select_compose_mode`)

| Regime | Policy | Verified Empirical Receipt |
|---|---|---|
| **`K <= 4`** | **`decay_blend` (`γ = 0.65`)** | `74.1%` across `27×2`; gentle recency bias helps short 2–4 brick stacks when Brick 1 still holds `27.5%` weight |
| **`K >= 8`** | **`jepa_gdn_ortho_sym_norm`** | **`+12.5pp`** accuracy vs. `decay_blend` at `K=8`, **`-51.6%` MeanGen**, **`-79.4%` MaxGen**, `4.85 ms` live HTTP; cross-family validated on `Qwen4-35B-A3B`, `Olmicro-2.7B`, and `Qwen3.5-2B` |

**What KVDeck does since December 28, 2026:** it joins with `decay_blend` from 3 pieces on, also at `K >= 8`. In KVDeck itself, with whole files loaded and up to 16 pieces, both ways gave as many right answers (1,230 and 1,232 of 1,268), and `decay_blend` needs the running states of only the first piece and the last four on the card. The table above is from tests with long texts cut into pieces. If you want its second row, set `compose_mode_k_threshold` to 8, or choose `jepa_gdn_ortho_sym_norm` yourself.

> **Honest Causal Null — MRoPE Relevance Reordering (`day_gpu0_mrope_order`, `354/354` Audited Trials):**  
> An early 4-task probe flipped `2/4 → 4/4` when sorting mounted bricks in ascending IDF relevance order (placing the most relevant brick closest to the query under MRoPE). Before shipping it, we ran a `354`-trial controlled audit (`Cutoffs = 0`, `256k` output allowance). **It did not generalize:** canonical **`natural_order` (`37/54 = 68.5%`) beat both `asc` and `desc` (`35/54 = 64.8%`, `p = 0.75`; `p >= 0.25` across all 4 contrasts)**, and at `K=8` `k8_sym_natural` (`21/32 = 65.6%`) beat `k8_db_natural` (`19/32 = 59.4%`). **Law L1 in action:** never trust a 4-task probe over a paired evaluation—keep canonical `natural_order`!
>
> **Verified SM120 Cold-Brick Geometry Upgrade — `Table 232 / 232b / 242a-v2` Real `@triton.jit` `PRO-KV` + `E8P-18b A3_folded` (`KVLink @ 2de837d`):**  
> Composing `A3_folded` pre-rotated `PRO-KV` with **`48`-bit Pure-FP32 Dekker FMA** (dodging the RTX 5090 `1:64` FP64 stall) inside real SM120 `@triton.jit` `E8P-18b / Keyed-2R` hits **`4.20×` on Igor zero-trig NoPE (`103–127 µs`)** and **`3.49×` on Qwen4 `25%`-Partial-RoPE** (up from `2.23×–2.55×` at `262k`, CUDA-graph `R_ws = 1.008–1.018`), while cutting **key MSE `12.0×`** (`8.42×` / **`+7.16 dB` SQNR across all 28 layers**), cutting **full softmax error `2.16×`**, and lifting **worst-case `128k` needle recall by `+0.0921`** — and stacking **`PRO-KV + ConvRot H_512 + AscMLA`** cuts sparse-outlier error **`-57.6%`** at only `1.024×` latency. Wired across [`kvlink/prokv_e8p.py`](../../../kvlink/prokv_e8p.py), [`kvlink/prokv_e8p_triton.py`](../../../kvlink/prokv_e8p_triton.py), [`backends/sglang_igor_overlay/prokv_e8p_arm.py`](../../../backends/sglang_igor_overlay/prokv_e8p_arm.py), and [`backends/flare/kvlink_flare_adapter/prokv_e8p_bridge.py`](../../../backends/flare/kvlink_flare_adapter/prokv_e8p_bridge.py) (see [M09 §4.6](M09_lowlevel_kernels_and_arch.md)).

---

## Beat 2 · Hands-On Interactive Permutation Notebook

Open and run **[`notebooks/M02_kvb_composition_geometry.ipynb`](../notebooks/M02_kvb_composition_geometry.ipynb)** (`< 5s` on CPU in default `SCALE="cpu_fast"`, zero GPU & zero `torch`; flip `SCALE="cpu_deep"` for bigger sweeps or `SCALE="cuda_chonk"` to benchmark full `30 × 32 × 128 × 128` Qwen4 states on CUDA!). You will execute 4 guided permutation experiments:

1. **Sweep `K ∈ {1, 2, 4, 8, 16}`** across `naive_last`, `decay_blend`, un-normalized `sym_raw`, `jepa_gdn_ortho_norm` (MGS), and `jepa_gdn_ortho_sym_norm` (Löwdin) — directly observing Brick-1 erasure at `K=8`, `√K` norm drift without `norm_preserve` vs. exact `normR = 1.000` with it, and Marchenko-Pastur interference.
2. **Permute brick mounting order (`[fwd, rev, rand_1, rand_2]`)** — proving `sym_norm` achieves **exact `0.0` order drift** while `decay_blend` and `MGS` diverge under re-ordering.
3. **Permute collinear & duplicate bricks (`rank < K`)** — verifying exact zero double-counting via Moore-Penrose truncation (`eig_tol = 1e-6`) vs. Tikhonov ridge regularization.
4. **Verify the 6-Line Gram-Weight Equivalence** — confirming `rel_err < 1e-10` between explicit $D$-dimensional Löwdin orthogonalization and the $K \times K$ scalar-weight reduction powering Helios's `0.62 ms` CUDA kernel.

---

## Beat 3 · Go Deeper & Open Rabbit Holes

### Advanced Connections & Research Threads

1. **Pushing Past `K=8` → `K=16` — Gavish-Donoho Honest `KILL` vs. Raw Löwdin Scaling & `Keystone-KVB` (Full Proof in `M08` Tracks 2 & 7):**  
   A tempting RMT hypothesis was to strip assumed Marchenko-Pastur noise from each $\Delta S_k \in \mathbb{R}^{128 \times 128}$ via **Gavish-Donoho SVD shrinkage** before Löwdin composition. In **Phase `5.5c`**, testing GD shrinkage on real `Olmicro-2.7B` and `Qwen3.5-2B` GDN weights produced an **honest `KILL`**: real trained GDN matrices follow steep **power-law spectra ($\alpha \approx 1.16\text{–}1.31$, `erank 10–20%`, zero MP bulk)**, so GD shrinkage amputated real long-tail associative bindings and degraded KL by `-5.01%` to `-17.39%` (`Olmicro`) and `-0.92%` to `-1.42%` (`Qwen3.5`). **The surprise bonus:** unshrunk **raw Löwdin `sym_norm`** scaled cleanly as `#1` up to **`K = 16`** (`-18.57%` KL vs. `decay_blend` on `Olmicro`; `24.74 ms` cold / `1.35 ms` warm CUDA on `Qwen4`, cutting giant-repo scout calls `-73.2%` while over-fragmenting short `26k–169k` repos — keeping `K <= 4` `decay_blend` and `K = 8` `sym_norm` as production defaults). For protecting anchored/spec slices inside `K >= 8` attention layers without smearing verbatim recall, pair Löwdin GDN composition with pie-preserving **`Keystone-KVB`** `O(N)` 3-way FlashDecoding + scalar GDN damping (`gamma_gdn`, [`kvlink/keystone_kvb.py`](../../../kvlink/keystone_kvb.py); see [M08 Track 7](M08_frontier_math_capstones.md)).
2. **Why FP64 Matters in Warp-Level Cyclic Jacobi (Numerical Linear Algebra Trap):**  
   At `K=8`, if two bricks share `0.999` cosine similarity (e.g., two heavily overlapping log slices), the Gram matrix $C$ has condition number $\kappa(C) \approx 2 \times 10^3$, and squaring/subtracting inner products in FP32 (`~1e-7` machine epsilon) introduces `1e-4` eigenvector rotation jitter that breaks permutation invariance across threads. Computing both the Gram inner products (`Kernel 10`) and the cyclic Jacobi rotations (`Kernel 11`) in **FP64** costs `< 0.08 ms` on Blackwell (the solve matrix is only `8 × 8`!) while locking `max_rel_err <= 7.83e-8` against CPU double-precision reference.
3. **Stiefel Manifold / Polar-Factor Interpretation (Law L2):**  
   Löwdin symmetric orthogonalization $\tilde{D} = C^{+/2}\hat{D}$ is literally the **orthogonal polar factor** of $\hat{D}$: among all matrices $Q$ on the Stiefel manifold $Q Q^\top = I_K$, it uniquely minimizes $\|\hat{D} - Q\|_F^2$. Every other orthogonalization (including MGS) lies farther away from the original brick states and distorts later bricks disproportionately.

### Mini-16-Mode Self-Check

1. **Counterfactual:** Suppose a model's GDN heads had $d_k = d_v = 128$ and you wanted to compose $K = 32$ bricks. Which step in the 3-kernel pipeline (`gram`, `solve`, `apply`) changes scaling fastest with $K$, and at what $K$ does the `K × K` shared-memory budget per warp exceed registers?
2. **Adversarial / Broken Near-Match:** You compose two *identical* bricks `[S_1, S_1]` using a buggy Löwdin implementation that replaces `eigvals > eig_tol` with `eigvals.clamp(min=1e-12).rsqrt()` (forgetting to zero out the nullspace eigenvalue). What happens to the composed vector when tiny floating-point asymmetry (`1e-7`) perturbs `S_1`?
3. **Inversion (How Could This Fake Success?):** Suppose a colleague claims that `jepa_gdn_ortho_sym_norm` improves accuracy by `+15pp` over `decay_blend` at `K=8`, *but* their benchmark placed the answer exclusively in Brick 1 of every document. What experiment would you run to distinguish true multi-brick composition from a pure Brick-1 recency artifact?
