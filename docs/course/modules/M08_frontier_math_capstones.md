# Module 8 (`M08`) — Frontier Math & Open Research Capstones

> **Prerequisites:** `M02` (GDN Composition & Löwdin Geometry), `M05` (`SIGReg` Isotropy & `AST-CoW`), `M06` (`CacheBridge X1–X5`), `M07` (Long-Horizon Agents & `.kvcore`).  
> **Primary Laws:** **L1** (Honest Measurement), **L2** (Curved Geometry > Flat Euclidean), **L3** (Boundaries & Local-to-Global Gluing), **L5** (Behavioral Target > Surface Norm).  
> **Interactive Lab:** [M08_frontier_math_capstones.ipynb](../notebooks/M08_frontier_math_capstones.ipynb) (`<5s` CPU default `SCALE="cpu_fast"`, plus `"cpu_deep"` and `"cuda_chonk"` toggles).  
> **Code Anchors:** `kvlink/arch/base.py`, `kvlink/studio/hippocampal_index.py`, `kvlink/studio/auto_router.py`, `kvlink/studio/agent_gateway.py`, `kvlink/studio/memory_core.py`, `helios/src/kvlink/kvb2_fp8_mrope_shift.cu`.  
> **Continue Onward (Systems Deep-Dive Track):** [M09: BPE Seams, KVB3, FP8 MRoPE & Cross-Arch →](M09_lowlevel_kernels_and_arch.md) · [M10: KV-OS v3 Coherency & Time-Machine](M10_kvos_coherency_and_timemachine.md) · [M11: Execution Loops & Harnesses](M11_execution_loops_and_harnesses.md).

---

## Beat 1 — Core Text: Turning Deep Pure Math Into 5–10 Minute Falsifiable Probes

### 0. The Anti-Hype Discipline: Why Pure Math Fails When It Skips the Kill-Switch

By Module 7, you have seen every major breakthrough in KVDeck trace back to one of five first-principles laws (**L1–L5**):
- **Löwdin symmetric orthogonalization** (`M02`) turned `K=8` GDN interference into a `+12.5pp` gain running in `1.38 ms` on CUDA.
- **LeJEPA `SIGReg` isotropy** (`M05`) crushed Block-4 key cone collapse by `54.2×` (`0.77 → 0.014`) in `0.336 ms` of pure NumPy.
- **Forward-KL curvature** (`M06`, `Exp X4`) moved `W_K` by just `6.6%` RMS and vaulted cross-scale verbatim recall from `3.1% → 96.9%`.
- **Deterministic `canonical_ast_hash`** (`M05`/`M07`) replaced a failed unsupervised neural norm detector (`VoE-CoW`, AUROC `0.22–0.58`) with a `1.000` AUROC gate skipping `50%` of live refreshes.

Notice the pattern: **good math is never decorative.** Every surviving technique in KVDeck began as a *concrete broken seam* observed in real lab telemetry, and every candidate mathematical fix faced a **5–10 minute falsifiable micro-probe** with a **pre-registered KILL gate** before anyone wrote a CUDA kernel or burned an overnight 31B run.

> **The 4-Part KVDeck Micro-Probe Contract**
> 1. **Named Seam & Mechanism:** State the exact failure boundary in the current stack (e.g., `X3` frozen Ridge stalling at `3.1%` EM; `K=16` GDN noise blowup; untouched caller files escaping single-file `ast_hash`).
> 2. **5–10 Minute Minimal Probe:** Isolate the mechanism on frozen activations or a controlled synthetic regime before touching full serving infrastructure.
> 3. **Adversarial Placebo Control (Law L1):** Pair every mathematical operator against an equal-budget null (shuffled KV prefix, random singular-value mask, greedy top-$k$ cosine, or length-matched cosmetic refactor).
> 4. **Pre-Registered PASS & KILL Gates:** Write down the exact threshold that promotes the idea *and* the exact threshold that kills it cleanly — just as we killed `VoE-CoW`, `K=2 LICL`, and `MRoPE Reordering` (`p = 0.75`).

Below are **five open Phase 5+ frontier capstones** where pure mathematics directly attacks the next real bottlenecks of KVDeck. Each track gives you the physical intuition, exact math, a builder-ready code sketch, and a pre-registered 5–10 minute micro-probe you can run today.

---

### Capstone Track 1 — Information Geometry (Fisher-Rao): Fisher-Weighted Closed-Form `CacheBridge`

#### The Broken Seam (`M06` → `L2`, `L5`)
In `M06`, `Exp X3` proved that a closed-form Euclidean MSE Ridge projector from `Gemma-4-12B-QAT` to `Gemma-4-31B-QAT` achieved reasonable variance explained ($R^2 = 0.34$) and preserved coarse topic distributions out to `16k` (`-5.59` nats vs. shuffled), yet collapsed to **`3.1%` verbatim symbol recall** past the sliding-window boundary. Then `Exp X4` unfroze the 10 Global linear projectors under `31B` forward-KL backprop: the key projection matrix $W_K$ moved by **only `6.6%` RMS**, yet verbatim recall jumped to **`96.9% / 90.6% / 90.6%`** (`2k/4k/8k`, holding `87.5%–90.6%` even under Zero-SWA-Leakage Needle-Free SWA vs. `0.0%` shuffled).

Why did a `6.6%` perturbation unlock a `30×` jump in verbatim recall? Because **attention keys do not live in flat Euclidean space** (Law **L2**). Most variance in $K^*$ encodes high-norm syntax/style directions with low downstream sensitivity; exact needle retrieval lives in a low-norm, high-curvature subspace where small key errors shift softmax attention logits dramatically. Euclidean MSE treats all 128 dimensions with identity weight $I$, starving the razor-sharp addressing directions.

#### Exact Math: Second-Order Fisher-Rao Metric on KV Space
Let $p_\theta(y \mid K)$ denote the receiver model's next-token distribution conditioned on a Global attention key/value cache $K$. Expanding the forward KL divergence around the native 31B target cache $K^*$ to second order yields the **Fisher-Rao Riemannian metric**:
$$D_{\mathrm{KL}}\!\left(p(\cdot \mid K^*) \,\|\, p(\cdot \mid \hat{K})\right) \;\approx\; \frac{1}{2}\,(\hat{K} - K^*)^\top \, F(K^*) \, (\hat{K} - K^*)$$
where the local Fisher information matrix (equivalently, the Generalized Gauss-Newton curvature of the cross-entropy loss) is:
$$F(K^*) \;=\; \mathbb{E}_{y \sim p(\cdot \mid K^*)}\!\left[\nabla_K \log p(y \mid K^*) \, \nabla_K \log p(y \mid K^*)^\top\right] \;=\; J_K^\top \, \operatorname{Cov}_p(h) \, J_K.$$
For a linear bridge $\hat{K}_n = W X_n$ mapping 12B source keys $X_n \in \mathbb{R}^{d_s}$ to 31B target keys $Y_n = K^*_n \in \mathbb{R}^{d_t}$, replacing unweighted MSE with the Fisher-Rao quadratic form produces **Fisher-Weighted Closed-Form Ridge**:
$$\hat{W}_F \;=\; \arg\min_W \sum_{n=1}^{N} \left\| F_n^{1/2}\,(W X_n - Y_n) \right\|_2^2 + \lambda \|W\|_F^2.$$

Full $d_t \times d_t$ Fisher matrices per token are unnecessary: because attention reads keys through queries $a_t = Q_t K^\top / \sqrt{d}$, the empirical curvature along key coordinates is well-approximated by a **diagonal + rank-$r$ K-FAC / Hutchinson-Lanczos sketch** $F_n \approx D_n + U_n U_n^\top$ (or a token-level scalar curvature weight $w_n = \|\nabla_{K_n} \log p(y \mid K^*)\|_2^2$ measuring how strongly token $n$ affects output logits, which reduces directly to weighted normal equations!):
$$\hat{W}_F \;=\; \left(\sum_{n=1}^{N} w_n Y_n X_n^\top\right) \left(\sum_{n=1}^{N} w_n X_n X_n^\top + \lambda I\right)^{-1} \qquad \text{(scalar token-curvature case)}$$
and in the coordinate-wise diagonal Fisher case $F_n = \operatorname{diag}(f_{n,1}, \dots, f_{n,d_t})$, each row $j$ of $\hat{W}_F$ solves an independent $d_s \times d_s$ Cholesky system in milliseconds:
$$\hat{w}_{F,j}^\top \;=\; \left(\sum_{n=1}^N f_{n,j}\, y_{n,j} X_n^\top\right)\left(\sum_{n=1}^N f_{n,j}\, X_n X_n^\top + \lambda I\right)^{-1}.$$

#### Builder Code Sketch (5-Second Closed-Form Solver)
```python
import numpy as np

def fit_diagonal_fisher_ridge(
    X: np.ndarray,       # [N, d_src] 12B DeRoPE keys
    Y: np.ndarray,       # [N, d_tgt] 31B DeRoPE target keys
    F_diag: np.ndarray,  # [N, d_tgt] empirical squared-grad curvature per key coord
    lam: float = 1e-2,
) -> np.ndarray:
    """Solve per-output-dim Fisher-weighted Ridge without gradient descent."""
    N, d_src = X.shape
    d_tgt = Y.shape[1]
    W = np.zeros((d_tgt, d_src), dtype=np.float64)
    eye = lam * np.eye(d_src, dtype=np.float64)
    for j in range(d_tgt):
        w = np.clip(F_diag[:, j], 1e-6, None)
        Xw = X * w[:, None]
        lhs = Xw.T @ X + eye
        rhs = Xw.T @ Y[:, j]
        W[j] = np.linalg.solve(lhs, rhs)
    return W
```

#### Pre-Registered 5–10 Minute Micro-Probe
- **Setup:** Freeze `12B-QAT` and `31B-QAT` on 256 needle-bearing calibration passages (`4k` context). Run **one** backward pass per sequence on the target answer tokens to accumulate empirical Fisher diagonal `F_diag` (zero optimizer steps!). Fit $\hat{W}_F$ in `< 5s` on GPU/CPU and plug directly into `Exp X4`'s `2k / 4k / 8k` Needle-Free SWA evaluation harness.
- **Placebos (Law L1):** (a) Unweighted Euclidean Ridge (`X3` baseline, `3.1%` EM), (b) shuffled-key `F_diag` (randomly permuting Fisher weights across coordinates to prove gain comes from *which* coordinates are upweighted, not just effective regularization scale), (c) shuffled-prefix KV control (`0.0%` EM).
- **PASS Gate:** Verbatim Needle-Free SWA EM $\ge 80\%$ at `4k` (`> 25×` Euclidean Ridge), `0.0%` on shuffled prefix, `< 0.50` nats KL, and `< 10s` total solve time (eliminating hours of `Exp X4` backprop when onboarding new model pairs!).
- **KILL Gate:** If exact diagonal + rank-16 Fisher Ridge stalls `< 50%` EM while `Exp X4` hits `90%+`, **KILL** single-shot local Fisher approximation — proving that cross-layer multi-head co-adaptation (non-local curvature beyond a fixed $K^*$ Taylor expansion) is strictly required. Keep `Exp X4` E2E KL training.

---

### Capstone Track 2 — Random Matrix Theory & Free Probability: Gavish-Donoho Shrinkage for `K=16/32` GDN States

#### The Broken Seam (`M02`, `M03` → `L2`)
In `M02`, we discovered the **Production `K`-Regime Law**:
- `K <= 4`: `decay_blend` holds `74.1%` cleanly.
- `K = 8`: `decay_blend` collapses ($0.65^7 \approx 0.049$ early-brick erasure), while **Löwdin Symmetric Orthogonalization** (`jepa_gdn_ortho_sym_norm`, `1.38 ms` FP64 CUDA) recovers `+12.5pp`, cuts MeanGen `-51.6%`, and powers our `K=8` Super-Scouts across `40/40` `>786k` LongBench v2 documents (`-48.2%` scout calls).

Why can't we simply run raw Löwdin `sym_norm` at `K=16` or `K=32` (`512k–1M` tokens per scout!)? Because each brick's GDN recurrent delta state $\Delta S_k \in \mathbb{R}^{D \times D}$ ($D = 128$ in Qwen4) is **not** a noiseless low-rank memory:
$$\Delta S_k \;=\; S_k^{\text{sig}} + \sigma Z_k$$
where $S_k^{\text{sig}}$ is a low-rank associative table of salient `(key, value)` bindings from brick $k$, and $\sigma Z_k$ is high-rank background token chatter behaving like an isotropic random matrix.

When you compute the $K \times K$ Gram matrix $G_{ij} = \langle \Delta S_i, \Delta S_j \rangle_F$ across $K = 16$ or $32$ noisy bricks:
1. Noise variance adds an $O(D^2 \sigma^2)$ ridge to the diagonal and $O(D \sigma^2)$ random cross-correlations off-diagonal.
2. When Löwdin applies $G^{-1/2}$ to orthogonalize all $K$ states simultaneously, the **noise bulk consumes subspace degrees of freedom**, dragging down the minimum eigenvalue $\lambda_{\min}(G)$ and amplifying $\sigma Z_k$ when inverted!
3. Meanwhile, **Free Probability** tells us that adding $K$ asymptotically free noisy matrices widens the singular-value bulk via **free additive convolution** ($\mu_1 \boxplus \dots \boxplus \mu_K$), scaling the noise floor by $\sqrt{K}$ while each planted fact's signal stays $O(1)$ — so raw SNR drops as $1/\sqrt{K}$ unless you strip the bulk *before* composition!

#### Exact Math: Marchenko-Pastur Bulk & Gavish-Donoho Optimal Shrinkage
For a square $D \times D$ matrix ($\beta = D/D = 1$) corrupted by i.i.d. zero-mean noise with entry standard deviation $\sigma$, the Marchenko-Pastur (MP) law dictates that pure-noise singular values $s_i$ concentrate strictly inside $[0, \, 2\sigma\sqrt{D}]$, with upper bulk edge:
$$s_+ \;=\; 2\,\sigma\sqrt{D}.$$
When $\sigma$ is unknown (as in real GDN states), Gavish & Donoho (2014, 2017) estimate $\sigma$ robustly from the **empirical median singular value** $s_{\mathrm{med}}(\Delta S_k)$:
$$\hat{\sigma} \;=\; \frac{s_{\mathrm{med}}(\Delta S_k)}{\sqrt{D\,\mu_1}}, \qquad \sqrt{\mu_1} \approx 0.807946 \quad (\text{exact solution to } 2\theta + \sin 2\theta = \tfrac{\pi}{2},\; \mu_1 = 4\sin^2\theta).$$
Normalizing each singular value by the bulk scale, $y_i = s_i / (\hat{\sigma}\sqrt{D})$, the **Gavish-Donoho Optimal Frobenius Shrinker** (Gavish & Donoho 2017) for square matrices ($\beta = 1$) has a strikingly clean closed form:
$$\eta_F^*(y; \beta=1) \;=\; \begin{cases} \sqrt{y^2 - 4} & \text{if } y > 2, \\ 0 & \text{if } y \le 2, \end{cases} \qquad \hat{s}_i \;=\; \hat{\sigma}\sqrt{D}\cdot \eta_F^*(y_i; 1).$$
Compare this to naive hard thresholding ($\tau_{\mathrm{hard}} = \frac{4}{\sqrt{3}}\hat{\sigma}\sqrt{D} \approx 2.858\, s_{\mathrm{med}}$):
- Every singular value inside the MP bulk ($y \le 2$) is **zeroed cleanly**, deleting high-rank chatter before the $K \times K$ Gram matrix is ever formed!
- Every spike above the bulk ($y > 2$) is **continuously shrunk** by $\sqrt{y^2 - 4}$ to correct for the **BBP phase-transition inflation** (Baik-Ben Arous-Péché: random noise pushes genuine signal singular values *outward* and rotates their singular vectors).
- For large spikes ($y \gg 2$), $\sqrt{y^2 - 4} \to y$, preserving strong associative facts virtually untouched!

The upgraded composition pipeline is strictly 2 stages:
$$\Delta S_k \;\xrightarrow{\;\text{GD Optimal Shrinkage}\;}\; \widehat{\Delta S}_k = U_k \operatorname{diag}(\hat{s}_k) V_k^\top \;\xrightarrow{\;\text{Löwdin } G^{-1/2} + \text{norm\_preserve}\;}\; S_{\text{composed}}.$$

#### Builder Code Sketch (Pure NumPy)
```python
import numpy as np

MP_SQRT_MEDIAN_BETA1 = 0.807946  # exact sqrt(mu_1) for square MP law

def gavish_donoho_shrink_square(S: np.ndarray) -> np.ndarray:
    """Optimal Frobenius singular-value shrinkage for a square D x D GDN state."""
    D = S.shape[0]
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    sigma_hat = float(np.median(s)) / (np.sqrt(D) * MP_SQRT_MEDIAN_BETA1)
    scale = sigma_hat * np.sqrt(D)
    if scale <= 1e-12:
        return S.copy()
    y = s / scale
    s_shrunk = np.where(y > 2.0, scale * np.sqrt(np.maximum(y * y - 4.0, 0.0)), 0.0)
    return (U * s_shrunk[None, :]) @ Vt
```

#### Pre-Registered 5–10 Minute Micro-Probe
- **Setup:** First, inspect real `Qwen4-35B-A3B` 30-layer GDN delta matrices $\Delta S_k \in \mathbb{R}^{128 \times 128}$ dumped from `K=16` LongBench v2 bricks: plot the empirical singular-value histogram against the MP density to verify whether a genuine noise bulk + BBP spikes exist! Second, evaluate `K=16` and `K=32` composition (`GD-shrink + sym_norm` vs. raw `sym_norm` vs. `decay_blend`) on synthetic & live bricks (you will run the full synthetic permutation sweep right now in **Probe 2** of the `M08` notebook!).
- **Placebo (Law L1):** **Random-Mask Shrinkage** — drop the *exact same count* of singular values at random instead of thresholding the MP bulk. If random masking matches GD shrinkage, the win is merely rank regularization, not RMT denoising.
- **PASS Gate:** `K=16` multi-brick QA accuracy beats raw `sym_norm` by $\ge +5\text{pp}$ (or preserves `K=8` parity at `2×` wider scout context, halving `40/40` Hive scout calls again!) with `< 3 ms` added offline/brick-compile SVD cost (note: per-brick shrinkage can run **once at brick compile time**, adding **`0.00 ms`** to live mount latency!).
- **KILL Gate:** If real Qwen4 GDN singular spectra are smooth power-laws with no MP bulk edge (so stripping small singular values drops recall $\ge 2\text{pp}$ even at `K=8`), **KILL** spectral truncation and stick with `K=8` Super-Scouts + hierarchical Hive waves.

#### Live Verified Verdict — Phase `5.5c` Honest `KILL` + `K=16` Raw Löwdin Bonus & Wave 8 `40/40 × 2` Census
We ran the pre-registered micro-probe directly on real hybrid GDN weights across **two independent architectures** (`Olmicro-2.7B`, `24` GDN layers `128×256` $\beta = 0.5$; `Qwen3.5-2B-Base`, `18` GDN layers `128×128` $\beta = 1.0$; `144` paired runs across `K ∈ {4, 8, 16}`):
- **Gavish-Donoho Verdict — HONEST `KILL`:** Every GD shrinkage variant (`gd_hard`, `gd_opt`, `gd_opt_post`) significantly **degraded** next-token KL relative to raw Löwdin `jepa_gdn_ortho_sym_norm` across `K = 4, 8, 16` on **both** architectures (`Olmicro` `K=16`: `-5.01%` to `-17.39%`, Wilcoxon $p \le 2.1\times 10^{-4}$; `Qwen3.5` `K=16`: `-0.92%` to `-1.42%`, $p = 0.0386$).
- **Exact Spectral Root Cause (Zero MP Bulk):** Inspecting real GDN singular spectra revealed that trained GDN states are **NOT** spike-plus-i.i.d.-MP matrices (synthetic MP has `IQR ≈ 2.0–3.2×`, `erank ≈ 82%`). Real GDN states follow steep **low-rank power laws with $\alpha = 1.16\text{–}1.31$** (`Olmicro` $\alpha = 1.163\text{–}1.180$, `Qwen3.5` $\alpha = 1.288\text{–}1.306$, `erank` only `10.4%–19.9%` of max rank, top-10 SVs = `93.5%–98.4%` energy, `IQR = 14.1–21.6×`). Because there is **zero Marchenko-Pastur bulk**, MP thresholding slices real long-tail associative bindings!
- **Bonus Positive Result (`K=16` Raw Löwdin Scaling):** Unshrunk **raw Löwdin `jepa_gdn_ortho_sym_norm`** scaled cleanly to **`K = 16`** as the #1 composer on **both** families (`Olmicro` `-18.57%` KL vs. `decay_blend` $p=1.5\times 10^{-4}$, `-50.48%` vs. MGS $p=3.1\times 10^{-5}$; `Qwen3.5` `-2.69%` vs. `decay_blend`, `-6.16%` vs. MGS $p=0.0131$; exact `0.000000` `permGDN` KL!). On live `Qwen4-35B-A3B` SM120 CUDA (`KVB2_GDN_ORTHO_MAX_K = 32`), `K=16` (`512k`/scout) cut giant-repo scout calls `-73.2%` vs. `K=4` (`276 → 74`, `11/16 = 68.8%`, cold mount `24.742 ms`), while `K=8` remains the accuracy sweet spot.
- **Wave 8 Exhaustive `40/40 × 2 = 80`-Trial LongBench v2 `>786k` Census (`806k–4.52M` tok, Flat `0/80`):** **`K=8 jepa_gdn_ortho_sym_norm` = `60/80` (`75.00% ± 3.54%`, Cluster Perm $p = 5\times 10^{-6}$ vs. `25%`)** vs. `K=4 decay_blend` `56/80` (`70.00% ± 10.61%`, `Δ = +5.00pp`, `-48.2%` scout calls `1,178 → 610`, `-23.7%` total generated tokens, cold SM120 CUDA mount `9.252 ms`, `0` cutoffs, `0` leaked pages). The single cross-document entanglement regression (`nchive_15_mdqa`: `2/2 → 0/2` under `K=8`) is now guarded directly in `kvlink/studio/auto_router.py` + `hippocampal_index.py` via **`recommend_hive_scout_width()`** — holding `K=8 sym_norm` on coherent code/table/LICL corpora and stepping down automatically to **`K=4 decay_blend` (doc-aligned)** whenever inter-brick cosine coherence drops below `0.22`!

---

### Capstone Track 3 — Sheaf Theory ($H^1$ Cohomology): `Sheaf-CoW` Cross-File & Cross-Agent Contradiction Detector

#### The Broken Seam (`M05`, `M07` → `L3`, `L5`)
In `M05` and `M07`, we killed unsupervised neural norm change detection (`VoE-CoW`, AUROC `0.22–0.58`) because `local_var_rename` perturbed hidden states `3.1×` more than an `off_by_one` bug, and replaced it with **`canonical_ast_hash`** (`1.000` AUROC, `< 1 ms`, skipping `50%` of live CoW refreshes across 10 resets).

**Where does single-file `canonical_ast_hash` hit its hard boundary?**
1. **Cross-file silent breaks:** An agent edits `schema.py` (`brick b0`), changing `timeout` from milliseconds to seconds or changing a returned dict key. `router.py` (`brick b1`) is **never edited** — its `canonical_ast_hash` is bit-for-bit identical! Single-file CoW refreshes `b0` and skips `b1`, leaving `b1`'s cached KV beliefs about `b0`'s contract silently stale.
2. **Multi-agent cyclic contradictions:** Agent A edits `b0`, Agent B edits `b1`, Agent C edits `b2`. Every single file passes its own local lint/AST check, and every pairwise edge looks locally plausible — yet gluing the three bricks around the dependency cycle `b0 → b1 → b2 → b0` produces an impossible global state!

This is literally the textbook definition of a **local-to-global gluing obstruction** (Law **L3**), and mathematics built an entire discipline to detect and localize it: **Cellular Sheaf Cohomology**.

#### Exact Math: Cellular Sheaves, Coboundary $\delta^0$, and Sheaf Laplacian $L_{\mathcal{F}}$
Represent a repository (or multi-agent brick workspace) as an undirected graph $G = (V, E)$ where vertices $v \in V$ are `.kvb` bricks and edges $e = (u, v) \in E$ are shared interfaces (imports, shared schemas, RPC contracts, or shared tests). A **cellular sheaf** $\mathcal{F}$ assigns:
- A **vertex stalk** $\mathcal{F}(v) = \mathbb{R}^{d_v}$ to each brick $v$ (its state vector $x_v$: e.g., `SIGReg` 128-d embedding concatenated with typed interface contract features).
- An **edge stalk** $\mathcal{F}(e) = \mathbb{R}^{d_e}$ to each shared interface $e = (u, v)$.
- Linear **restriction maps** $\mathcal{F}_{u \trianglelefteq e}: \mathbb{R}^{d_u} \to \mathbb{R}^{d_e}$ and $\mathcal{F}_{v \trianglelefteq e}: \mathbb{R}^{d_v} \to \mathbb{R}^{d_e}$ that project each brick's private state onto what it *claims* about the shared interface $e$.

Crucially, private internal coordinates of brick $u$ (like local variable names!) lie in the **kernel** $\ker(\mathcal{F}_{u \trianglelefteq e})$ — they vanish completely under restriction!

Choose an arbitrary orientation $e = (u \to v)$ for each edge and define the **coboundary operator** $\delta^0: \bigoplus_v \mathcal{F}(v) \to \bigoplus_e \mathcal{F}(e)$:
$$(\delta^0 x)_e \;=\; \mathcal{F}_{u \trianglelefteq e}\, x_u \;-\; \mathcal{F}_{v \trianglelefteq e}\, x_v.$$
Then:
- The **0-th cohomology** $H^0(G; \mathcal{F}) = \ker(\delta^0)$ is the subspace of **globally consistent workspaces** where every shared interface agrees exactly.
- The **Sheaf Laplacian** is the symmetric positive semidefinite operator $L_{\mathcal{F}} = (\delta^0)^\top \delta^0$, giving the global **cohomological disagreement energy**:
  $$E_{\mathcal{F}}(x) \;=\; x^\top L_{\mathcal{F}} x \;=\; \|\delta^0 x\|_2^2 \;=\; \sum_{e=(u,v) \in E} \underbrace{\left\| \mathcal{F}_{u \trianglelefteq e}\, x_u - \mathcal{F}_{v \trianglelefteq e}\, x_v \right\|_2^2}_{E_e(x) \;\ge\; 0}.$$
- When a dependency cycle has **twisted holonomy** (non-trivial transport around `b0 → b1 → b2 → b0`), no nonzero constant section can satisfy all edges simultaneously: the obstruction lives in **$H^1(G; \mathcal{F}) = C^1 / \operatorname{im}(\delta^0)$**, and $E_{\mathcal{F}}(x) > 0$ immediately flags the contradiction — while per-edge energies $E_e(x)$ tell KVDeck **which exact untouched neighbor bricks** must be CoW-refreshed!

#### Builder Code Sketch (Pure NumPy Coboundary & Sheaf Laplacian)
```python
import numpy as np

def build_sheaf_coboundary(n_nodes: int, d_node: int, edges: list[tuple[int, int, np.ndarray, np.ndarray]]) -> np.ndarray:
    """Assemble coboundary matrix B = delta^0 for edges (u, v, F_u_to_e, F_v_to_e)."""
    rows = []
    for u, v, Fu, Fv in edges:
        d_e = Fu.shape[0]
        block = np.zeros((d_e, n_nodes * d_node), dtype=np.float64)
        block[:, u * d_node : (u + 1) * d_node] = Fu
        block[:, v * d_node : (v + 1) * d_node] = -Fv
        rows.append(block)
    return np.vstack(rows)

def sheaf_energy(B: np.ndarray, x_concat: np.ndarray) -> tuple[float, np.ndarray]:
    """Return global obstruction energy x^T L_sheaf x and residual vector delta^0 x."""
    residual = B @ x_concat
    L_sheaf = B.T @ B
    energy = float(x_concat.T @ L_sheaf @ x_concat)
    return energy, residual
```

#### Pre-Registered 5–10 Minute Micro-Probe
- **Setup:** Construct a 24-pair cross-file Python repo mutation suite: 12 silent cross-file semantic breaks (unit/schema/signature change in `b0` while caller `b1` is untouched) vs. 12 cosmetic refactors in `b0` across the same import edges. Compare (1) single-file `canonical_ast_hash` (blind to untouched `b1`), (2) raw hidden-state cosine drift, and (3) `Sheaf-CoW` edge energy $E_e(x)$ using restriction maps trained on typed AST interface exports + `SIGReg` features. (You will test the exact 3-brick cycle + cosmetic-invariance + $H^1$ holonomy detector in **Probe 3** of the `M08` notebook!).
- **Placebo (Law L1):** Length-matched cosmetic refactor in `b0` (`local_var_rename`, docstrings) — must produce $E_e \approx 0$ (no false-positive cascade into untouched `b1`).
- **PASS Gate:** Cross-file break AUROC $\ge 0.90$ on untouched callers at `< 5%` false-refresh rate on cosmetic edits and `< 2 ms` CPU graph evaluation.
- **KILL Gate:** If neural restriction maps inherit `VoE-CoW`'s syntax sensitivity (AUROC `< 0.70` on cosmetic vs. semantic), **KILL** neural restriction maps immediately and build a **symbolic AST-interface sheaf** (typed function signatures / JSON schema contracts as the edge stalk), keeping `suffix_logit_kl` (`9.24×` Sem/Cos) as the semantic escalation layer!

#### Live Verified Symbolic Bridge — Phase `5.5a-v2` Static Cross-Brick AST Dependency Scanner (`agent_gateway.py`)
Following the symbolic-first rule above, Phase `5.5a-v2` implemented a pure-stdlib Python `ast` cross-brick dependency scanner (`45.2 ms` mean CPU latency, `0` GPU cost, `0` prompt leakage) that detected **`1,005` direct cross-brick symbol references across `15/16` repositories**. Feeding its compact `<cross_brick_impact>` summary (`<= 350` tokens) into 1-brick contrastive $\Delta_{\text{goodies}}$ L3 patching lifted cross-module synthesis accuracy by **`+12.50pp`** (`50.0% → 62.5%`) while maintaining **`100.0%` (`48/48`)** post-mutation exactness and **`0.0%`** staleness at `1.76×–11.54×` speedup over full re-distillation. This scanner is live in `kvlink/studio/agent_gateway.py::scan_cross_brick_dependencies()` and wired directly into `incremental_patch_l3_section()`.

---

### Capstone Track 4 — Determinantal Point Processes (DPPs) & Repulsive Attention in Isotropic `SIGReg` Space

#### The Broken Seam (`M05`, `M03` → `L2`)
In `M05`, `SIGReg` (`λ=1.0, D=128`) eliminated anisotropic cone collapse (`cos_collapse: 0.77 → 0.014`, `erank` `4.12×`), putting all bricks nearly uniformly on $\mathbb{S}^{127}$. Yet standard **greedy top-$k$ cosine routing** still makes a classic failure mode on real multi-file repos and long document collections: **cluster collapse**.

Suppose a query requires 3 distinct facts:
- **Topic A** (the main API module): covered by **4 redundant bricks** (`b0, b1, b2, b3`) that all score `0.85–0.90` relevance.
- **Topic B** (an edge-case exception handler): covered by **1 unique brick** (`b4`) scoring `0.78`.
- **Topic C** (a config override): covered by **1 unique brick** (`b5`) scoring `0.75`.

With budget $k = 3$, greedy top-$k$ picks `{b0, b1, b2}` — **100% Topic A, 0% Topic B, 0% Topic C**! Worse still, mounting 3 nearly colinear bricks degrades GDN Löwdin conditioning because their Gram matrix $G_S$ becomes nearly singular ($\det(G_S) \approx 0$).

#### Exact Math: $L$-Ensemble DPPs & Parallelotope Volume
A **Determinantal Point Process (DPP)** defines a probability distribution over subsets $S \subseteq \{1, \dots, N\}$ via the principal minor of a positive semidefinite kernel matrix $L \in \mathbb{R}^{N \times N}$:
$$L_{ij} \;=\; q_i \, (\phi_i^\top \phi_j) \, q_j, \qquad q_i \;=\; \exp\!\big(\beta \, s(q, b_i)\big), \qquad \|\phi_i\|_2 = 1$$
where $s(q, b_i)$ is the brick's Dual-Channel relevance score (`L1 IDF + L1.5 SIGReg`), $\beta \ge 0$ tunes relevance vs. diversity, and $\phi_i \in \mathbb{S}^{127}$ is the brick's isotropic `SIGReg` embedding. Then:
$$P(S) \;\propto\; \det(L_S) \;=\; \left(\prod_{i \in S} q_i^2\right) \cdot \det(G_S) \;=\; \left(\prod_{i \in S} q_i^2\right) \cdot \operatorname{Vol}^2\!\big(\{\phi_i : i \in S\}\big).$$
Three properties make DPPs extraordinarily well-suited to KVDeck:
1. **Fermionic Repulsion:** If brick $j$ is redundant with an already selected brick $i$ ($\phi_j \approx \phi_i$), the parallelotope collapses ($\operatorname{Vol} \to 0 \implies \det(L_S) \to 0$). The router automatically skips redundant clones in Topic A and grabs orthogonal evidence from Topics B and C!
2. **Submodular Fast Greedy MAP (`< 0.1 ms`):** Because $f(S) = \log \det(L_S)$ is submodular, incremental Cholesky updates (Chen et al., NeurIPS 2018) select a $(1 - 1/e)$-optimal $k$-brick subset in **$O(k^2 N)$** time: at step $t$, each candidate's marginal gain is simply $\log(d_i^2)$ where $d_i^2$ is its remaining squared norm orthogonal to the already chosen bricks!
3. **Unifying Bridge to `M02` (Löwdin Stability!):** Notice that $\det(G_S) = \prod_{m=1}^k \lambda_m(G_S)$. Maximizing $\det(L_S)$ doesn't just diversify retrieved evidence — it **maximizes the conditioning of the Gram matrix $G_S$**, directly preventing eigenvalue blowup inside Löwdin's $G_S^{-1/2}$ during `K=8` GDN composition!

#### Builder Code Sketch (Fast Cholesky Greedy MAP DPP)
```python
import numpy as np

def dpp_greedy_map(Phi: np.ndarray, scores: np.ndarray, k: int, beta: float = 1.5, eps: float = 1e-12) -> list[int]:
    """Fast O(k^2 N) incremental-Cholesky greedy MAP DPP selection (Chen et al. 2018)."""
    N = Phi.shape[0]
    Phi_norm = Phi / np.maximum(np.linalg.norm(Phi, axis=1, keepdims=True), eps)
    q = np.exp(beta * (scores - float(np.max(scores))))
    B = Phi_norm * q[:, None]             # L = B @ B.T
    di2 = np.sum(B * B, axis=1).copy()    # residual squared norm orthogonal to selected set
    cis = np.zeros((k, N), dtype=np.float64)
    selected: list[int] = []
    for step in range(min(k, N)):
        j = int(np.argmax(di2))
        if di2[j] <= eps:
            break
        selected.append(j)
        if step == k - 1:
            break
        dj = np.sqrt(di2[j])
        # Compute new Cholesky row for all candidates i
        eis = (B @ B[j] - (cis[:step, j] @ cis[:step, :] if step > 0 else 0.0)) / dj
        cis[step] = eis
        di2 = np.maximum(di2 - eis * eis, 0.0)
        di2[j] = -1.0  # exclude already chosen
    return selected
```

#### Pre-Registered 5–10 Minute Micro-Probe
- **Setup:** Plug `dpp_greedy_map` into `HippocampalIndex.route_dual_channel()` (`kvlink/studio/hippocampal_index.py`) and evaluate on multi-hop MDQA + `40/40` Hive scout-routing logs, sweeping $k \in \{2, 3, 4, 8\}$ and $\beta \in \{0.5, 1.5, 3.0, 6.0\}$. (Run the full synthetic cluster-collapse permutation sweep in **Probe 1** of the `M08` notebook!).
- **Placebos (Law L1):** (a) Standard greedy top-$k$ cosine, (b) uniform random-$k$ subset (checks whether pure randomness beats greedy without relevance $q_i$), (c) $\beta \to \infty$ sanity check (must recover exact greedy top-$k$).
- **PASS Gate:** Multi-hop all-evidence coverage improves $\ge +8\text{pp}$ on clustered corpora with `0.0pp` regression on single-hop code queries and `< 0.5 ms` added CPU routing latency.
- **KILL Gate:** If real repo brick embeddings have low intra-topic redundancy (coverage lift `< +1pp` or single-hop code precision drops `> 2pp`), **KILL** global DPP default and gate DPP strictly to multi-doc / Hive Scout diversity mode.

#### Live Verified Verdict — Phase `5.5b-v2` Ungated DPP `KILL` vs. Collinearity-Gated `λ_min < 0.12` Rescue
Testing `q_i^(β) = exp(cos_i / β)` live on `Qwen4-35B-A3B` (`MDQA-16 × 2 = 32` trials/arm, `decay_blend`, `max_tokens = 262,144`, `0` cutoffs) proved the exact boundary between global diversity and surgical collinearity gating:
- **Ungated Softer `β ∈ {0.3, 0.5}` — HONEST `KILL` (`-12.50pp`):** Baseline `greedy_db` scored **`23/32` (`71.88%`)**, while ungated `dpp_beta03_db` and `dpp_beta05_db` **both** fell to **`19/32` (`59.38%`, `-12.50pp`)** despite raising mean $\lambda_{\min}$ by `1.23×–1.27×` — replacing relevant top-K bricks on already well-conditioned documents hurts precision!
- **Collinearity-Gated `λ_min < 0.12` (`β = 1.0`, `select_bricks_dpp_gated`):** Invoking Cholesky-DPP **strictly when greedy top-K Gram $\lambda_{\min} < 0.12$** (firing on `7/16` collinear docs while leaving `9/16` well-conditioned docs bit-for-bit identical to greedy top-K) preserved **`12/12` (`100%`) Easy** and **`22/32` (`68.75%`)** overall (`p = 1.0`), doubled worst-doc $\lambda_{\min}$ (`0.04888 → 0.09904`, **`2.03×`**), reduced overall `MeanGen` by **`-19.04%`** (`9,037.9 → 7,317.2`), and cut thinking tokens by **`-57.17%`** across `15/16` documents (`167,705 → 71,832` tok, excluding one hard outlier `xdom_25_mdqa_66efa466`). Production helper: `kvlink/studio/hippocampal_index.py::select_bricks_dpp_gated()`.

---

### Capstone Track 5 — Action-Conditioned `Edit-JEPA`, `Tree-JEPA` & Symplectic / Null-Space Continual Learning

#### The Broken Seam (`M03`, `M05`, `M07` → `L2`, `L4`, `L5`)
Modules `M03–M07` gave an agent bounded-VRAM memory (`4.5M` streaming hives), isotropic brick routing (`SIGReg`), and tamper-evident adapting memory cores (`.kvcore`). Three open scaling & agency bottlenecks sit right beyond `M07`:
1. **Expensive Trial-and-Error Edits:** Coding agents currently spend thousands of thinking tokens + full `pytest` cycles to discover whether a proposed diff breaks a distant invariant.
2. **Flat Routing Beyond `10,000` Bricks:** Scanning every brick's `SIGReg` vector linearly works effortlessly at `N = 256` (`0.336 ms`), but scaling a lifelong workspace to `50M+` tokens (`N = 10,000–100,000` bricks) needs hierarchical routing.
3. **Catastrophic Forgetting in `.kvcore` Reflexes:** As a `.kvcore` cartridge accumulates `ReflexState` / `Glue LoRA` updates over hundreds of sessions (`M07`), unconstrained gradient steps overwrite earlier skills and drift Base-KV KL.

#### Exact Math: Three Tightly Coupled Latent Mechanisms

##### 5a. Action-Conditioned `Edit-JEPA` (Latent Edit → Outcome Planning)
Instead of autoregressively simulating every changed token, train a tiny energy/predictor network $f_\theta$ strictly inside the **`128`-d isotropic `SIGReg` space** (`M05`):
$$\hat{z}_{t+1} \;=\; f_\theta(z_t, a_t) \;\in\; \mathbb{R}^{128}, \qquad \mathcal{L}_{\mathrm{Edit\text{-}JEPA}} \;=\; \left\| \hat{z}_{t+1} - \operatorname{sg}(z_{t+1}) \right\|_2^2 + \lambda_{\mathrm{SIGReg}}\,\mathcal{R}_{\mathrm{iso}}(\hat{z}_{t+1}) + \mathcal{L}_{\mathrm{BCE}}\!\left(g_\psi(\hat{z}_{t+1}),\, y_{\mathrm{test}}\right)$$
where $z_t$ is the current workspace `SIGReg` summary, $a_t$ is an encoded candidate unified diff / AST edit action, $\operatorname{sg}(\cdot)$ is stop-gradient (or EMA target encoder), and $g_\psi(\hat{z}_{t+1})$ predicts test-suite pass probability. Because `SIGReg` enforces isotropy, the latent predictor cannot collapse to trivial constants even without negative pairs — letting an agent roll out `M = 16` candidate edit trajectories in `< 2 ms` of latent space before committing a single expensive generation!

##### 5b. `Tree-JEPA` Hierarchical `256k` Super-Cluster Routing Over `4.5M+` Hives
Build a recursive $B$-ary tree ($B = 8$, matching our `K=8 sym_norm` `256k` Super-Scouts from `M03`!) over brick embeddings $\{z_1, \dots, z_N\}$:
- **Leaf nodes:** Individual `32k` `.kvb` bricks with `256 B` FP16 `SIGReg` vectors.
- **Internal nodes (`256k` Super-Clusters):** Each parent node $P$ aggregates its $K=8$ children via a learned isotropic pooling projection $z_P = \operatorname{norm}(W_{\mathrm{pool}} \sum_{c \in P} \alpha_c z_c)$ trained with `SIGReg` to preserve query inner-product bounds.
- **Beam + DPP Descent:** At query time, descend the top-$b$ branches at each tree level using **DPP repulsive selection** (Track 4) so Scouts explore orthogonal super-clusters in $O(B \log_B N)$ time rather than scanning all $N$ bricks!

##### 5c. Null-Space Projection & Symplectic Continual Updates for `.kvcore` Reflexes
When a `.kvcore` updates its low-rank `Glue LoRA` / `ReflexState` weight matrix $W \leftarrow W + \Delta W$ on a new session while preserving anchored core behaviors (whose input activations span the top-$r$ singular subspace $U_r \in \mathbb{R}^{d \times r}$ of $C_{\mathrm{anchor}} = \sum_i x_i x_i^\top$), project the update onto the **orthogonal complement (null space)** $P_\perp$:
$$P_\perp \;=\; I - U_r U_r^\top, \qquad \Delta W_{\mathrm{safe}} \;=\; \Delta W \, P_\perp \implies \Delta W_{\mathrm{safe}}\, x_i \;=\; 0 \quad \forall x_i \in \operatorname{span}(U_r).$$
Going one step deeper, view long-horizon `.kvcore` weight/memory evolution as a **Hamiltonian dynamical system** with state $q_t$ (fast reflex weights) and conjugate momentum $p_t$ (consolidated episodic trace) governed by energy $H(q, p)$:
$$q_{t+1} = q_t + \eta\,\nabla_p H(q_t, p_t), \qquad p_{t+1} = p_t - \eta\,\nabla_q H(q_{t+1}, p_t) \qquad (\text{symplectic Euler / leapfrog}).$$
Unlike dissipative exponential decay (which caused `decay_blend`'s $0.65^7$ erasure in `M02`!), a **symplectic integrator** preserves phase-space volume ($\det(\partial(q_{t+1}, p_{t+1}) / \partial(q_t, p_t)) = 1$, Liouville's theorem), preventing runaway norm blowup *and* dissipative memory collapse over hundreds of adaptation cycles!

#### Builder Code Sketch (Null-Space Orthogonal Complement Projector)
```python
import numpy as np

def nullspace_project_update(delta_W: np.ndarray, X_anchor: np.ndarray, energy_keep: float = 0.99) -> np.ndarray:
    """Project a .kvcore reflex update delta_W onto the null space of anchored activations."""
    _, s, Vt = np.linalg.svd(X_anchor, full_matrices=False)
    cum = np.cumsum(s * s) / max(float(np.sum(s * s)), 1e-12)
    r = int(np.searchsorted(cum, energy_keep)) + 1
    U_r = Vt[:r].T  # [d_in, r] orthonormal basis of anchored core inputs
    return delta_W - (delta_W @ U_r) @ U_r.T  # exact delta_W @ (I - U_r U_r^T)
```

#### Pre-Registered 5–10 Minute Micro-Probes (3 Sub-Gates)
| Sub-Track | 5–10 Min Probe Setup | Adversarial Placebo | PASS Gate | KILL Gate |
|---|---|---|---|---|
| **5a · `Edit-JEPA`** | Train 2-layer `128`-d MLP predictor on 500 `(z_t, diff_embed, pytest_pass)` tuples from `KV-OS v3` logs; evaluate on unseen repos. | Diff-length + file-count logistic baseline (no latent state $z_t$). | Unseen-repo pass/fail AUROC $\ge 0.78$ and $\ge +0.10$ over diff-length placebo. | AUROC `< 0.65` (latent `128`-d state lacks syntactic fidelity to predict test breaks → keep AST + fast memoized `pytest`). |
| **5b · `Tree-JEPA`** | Build 2-level $64 \times 64 = 4,096$-brick (`16M`-tok) isotropic hierarchy; compare beam-DPP descent vs. flat exact scan. | Random cluster tree (no `SIGReg` semantic clustering). | $\ge 95\%$ top-8 recall parity vs. flat scan at $\le 15\%$ dot-product FLOPs. | Recall `< 85%` even with beam width 8 (flat FP16 SIMD scan at `N=4,096` is still `< 2 ms`, so skip tree complexity until `N > 50k`). |
| **5c · Null-Space `.kvcore`** | Run 5 sequential `r=4` `Glue LoRA` session adaptations with vs. without $P_\perp$ projection on `DualCoreSessionRunner`. | Unconstrained SGD + isotropic weight decay. | Anchor Base-KV KL drift $\le 0.02$ nats across all 5 tasks while retaining $\ge 90\%$ new-task gain. | Null space saturates (`r ≈ d`) by task 3, choking new-task adaptation (`< 50%` gain) → switch to rank-growing orthogonal LoRA blocks. |

---

### Capstone Track 6 (Hardware Physics Verification) — Protocol `W5` SM120 CUDA Green Contexts & The Third Roofline (`250 W` Max-Q TDP)

#### The Broken Seam (Systems Roofline Blindspot → `L1`, `L4`)
Textbook GPU roofline analysis models only **two** axes: memory bandwidth (`GB/s`) and tensor compute (`TFLOP/s`). That 2D model predicts that co-scheduling a memory-bandwidth-bound autoregressive decoder (`AR`, `15–19%` tensor util) alongside a compute-bound DiT GEMM (`15–19%` mem util) inside disjoint **SM120 hardware CUDA Green Contexts** (`cuda.bindings.driver`, root-free on Driver `610.57.04`!) should yield combined throughput efficiency $E = \frac{R_{\text{AR,co}}}{R_{\text{AR,solo}}} + \frac{R_{\text{DiT,co}}}{R_{\text{DiT,solo}}} \ge 1.33\text{–}1.40$.

#### Live Verified Verdict — Protocol `W5` (`RTX PRO 6000 Blackwell Max-Q`, `188` SMs, `128 MiB` L2, `250 W` TDP)
| Regime & Arm (`blackforge` GPU 1, `SM120`) | AR Rel Speed | DiT Rel Speed | **Combined `E`** | AR `p99 / solo` | Power / SM Clock | Verdict |
|---|---:|---:|---:|---:|---|---|
| Solo-on-Partition Ceiling (`20/80 → 50/50` SMs) | `0.495 → 0.769` | `0.836 → 0.634` | **`1.331 → 1.403`** | `1.00×` | `250 W` / `1,522–2,122 MHz` | 2D Roofline Ceiling |
| **Saturated Equal Streams (`B4_bf16`)** | `0.123` | `0.842` | **`0.9643`** | `8.315×` | `250.0 W` / `1,342 MHz` | **`KILL`** |
| **Saturated GreenCtx `35/65` (`72/116` SMs, `B4_bf16`)** | `0.475` | `0.423` | **`0.8979`** | `2.468×` | `250.0 W` / **`1,095 MHz`** | **`KILL`** |
| **Saturated GreenCtx `50/50` (`96/92` SMs, `B1_bf16`)** | `0.500` | `0.355` | **`0.8550`** | **`2.037×`** | `250.0 W` / **`1,087 MHz`** | **`KILL`** |
| Temporal Dead-Time Scavenging (`50 ms` on / `150 ms` idle) | `0.801` | `0.594` | **`1.3950`** | `1.552×` steady | `250 W` ramp | `PARTIAL` |
| **Arm 5 Host-Bound Sidecar (`Olmicro-2.7B` `B4` + DiT, GreenCtx `35/65`)** | **`0.944`** | **`0.624`** | **`1.568`** | **`1.042×` (`+4.2%`)** | **`< 80 W` sidecar** | **`PASS` (Niche)** |

**Two Coupled Physical Laws Uncovered by `W5`:**
1. **The Hidden Third Roofline — Package TDP (`250.0 W` Max-Q Rail) Kills Saturated Spatial Co-Residency:** Solo GDDR7 streaming already draws **`247.3 W`** and solo Tensor-Core GEMM draws **`250.0 W`**. Co-scheduling both on disjoint SMs forces the hardware power governor to slash SM clocks by **`-28% to -48%`** (`2,122 → 1,065–1,102 MHz`) while both streams contend on the shared `128 MiB` L2 crossbar and GDDR7 memory controllers — driving **every** saturated spatial arm strictly below `E = 1.00` (`E <= 0.964`, `p99 >= 2.04×` vs. `< 1.15×` gate).
2. **Validated Green Context Niche (`< 80 W` Host-Bound Sidecars):** When a lightweight eager-Python sidecar (`Olmicro-2.7B` / router / voice probe drawing `< 80 W`) leaves TDP and SM headroom, isolating it inside a **`35/65` (`72/116` SM) CUDA Green Context** eliminates head-of-line stream starvation (`4.324× → 1.042×` p99, `+4.2%`) and delivers **`E = 1.568`**. Operational rule: **keep strict 1-heavy-job-per-GPU** serialization in `slot_broker.py` for saturated production engines (`Qwen4-35B-A3B`, `Helios`, training); allow root-free SM120 Green Contexts strictly for `< 80 W` host-bound auxiliary sidecars.

---

### Checkpoint 8 Update · Track 7: Pie-Preserving `Keystone-KVB` FlashDecoding & `Reverse-REAP` Dead-Zone Control

Two algebraic invariants graduated directly into production modules in Checkpoint 8:

1. **Exact $O(N)$ 3-Way / Multi-Tier `Keystone-KVB` FlashDecoding (`kvlink/keystone_kvb.py`, [`docs/KEYSTONE_KVB_FLASHDECODING_SPEC.md`](../../KEYSTONE_KVB_FLASHDECODING_SPEC.md)):**
   - **Attribution:** Originated by **`roycho87/geiru_context_suite`** as the pie-preserving $S = p_K + p_C$ Keystone Attention split on MiniMax-H3 video continuation, and back-transferred by KVDeck to hybrid LLM `.kvb` brick composition (`Protocol W3` **`24/24` PASS**, `Protocol W3b` **`0% → 80% / 70%`** split-brick anchor recovery).
   - **Exact $O(1)$-Overhead Epilogue:** Partitioning paged KV slices into Anchor (`K`), Carried (`C`), and Rest (`R`) gives $\alpha_K = \frac{b(z_K + z_C)}{b z_K + z_C}$, $\alpha_C = \frac{z_K + z_C}{b z_K + z_C}$ — preserving $p'_K + p'_C = p_K + p_C = S$, leaving $p'_R = p_R$ bit-for-bit untouched, self-gating automatically ($\alpha_C \to 1$ whenever $p_K \to 0$), and bypassing bit-identically at $b = 1.0$ with **zero extra GDDR7 KV reads**.
   - **Task-Adaptive GDN Damping (`Exp X7`):** On verbatim lexicon composition, **`100%` QSA-only (`gamma_gdn = 0.0`, `3.24×` NLL sharpening) vs. `0%` GDN-only** proves Keystone reweighting must target full-attention / QSA layers **only**, paired with optional scalar damping $\gamma_{\text{gdn}} \in [0, 1]$ on composed GDN recurrent states.
2. **Unified `Reverse-REAP` Predictive-Coding Dead-Zone Law (`kvlink/voe_controller.py`, `B8`):**
   - Enforces the hard dead-zone invariant $\text{surprise} \le \tau_{\text{deadzone}} \implies \alpha \equiv 0.0$ (`CALM_ZERO`, exact zero perturbation) with hysteresis-gated escalation solely above $\tau_{\text{escalate}}$ across text/KV (`mount_kvb_keystone`), `80 ms` voice (`barge_in_reflex`), video (`trigger_17f_burst`), and 3DGS Spatial-CoW (`spatial_cow_rebake`).

---

### Capstone Track 8 — Cross-Family Multi-Hop Reasoning, Live Edits & The 3-Tier `5M → 10M` Coding Fallback Ladder (`A12c` / `A12d` / `A12e–A12g` + `Hippo-v3`)

> [!NOTE]
> **Alpha / Research Preview Caveat (Tracks 8 & 9):** Every `2M–10M` reasoning/SWE receipt and persistent video world-memory run below includes paired blind/shuffled/official controls and 100% `.qwen-audit/` verification. Both `10M` real-world SWE-Bench coding (`A12f`/`A12g` 3-seed `N = 36`) and multi-room `MiniMax-H3` / `ComfyUI-MAINodes` video memory remain **alpha research subsystems** undergoing broader benchmark proofing and community GPU generalization.

#### The Broken Seam & Causal Progression (`A11c → A12/A12b → A12c-v1/v2 → A12c-v3 → A12d`)
Single-hop retrieval (`Hop-1`) over a multi-million-token repository finds files named directly in the prompt, **but misses downstream chained dependencies** (`file A → imports B → configures C`) buried millions of tokens away. Four sequential lab checkpoints proved *why* **Two-Stage Neural MMU → Single-Contiguous Working-Set Promotion** is the exact production law:
- **Single-Hop Retrieval Fits Sparse `2,048`-Tok QSA (`A11c-Code5M`, Table 59):** Retrieving a single `~200`-tok code invariant across **`5,000,000` real codebase tokens** (`153 × 32k` bricks, `4.77×` beyond `1M` native) hit **`10/10` (`100.0%`) live verbatim EM** (`0.0085` NLL, **`5.96 ms`** FP8 Stage-1 scan, `0/10` blind & shuffled).
- **Multi-File Coupled Synthesis Breaks Single-Stage Fragmented QSA (`A12-Reason2M` / `A12b-500k`, Tables 62 & 63):** On `3`-file coupled `pytest` synthesis (`~1,500` tok across 3 bricks), `500k` Raw Linear RoPE found **`0.00/3`** bricks even inside `1M` native, while single-stage `2,048`-tok dynamic `<think>` re-paging hunted down `5/6` peak (`2.33/3` mean) yet failed `pytest` (`0/6`) because 64-tok page eviction clipped spec lines and mid-`<think>` swaps destabilized reasoning.
- **Whole-Brick Dilution vs. Tiny-Slab Header Seams (`A12c-v1` Table 62b, `Gemma-4-31B` Table 68, `A12c-v2` Table 62c):** Mounting `4 × 32k = 131k` whole bricks solved `3/3` explicit triad at `2M` (`1,835 tok/s`) but drowned unnamed chained bricks (`0/3`) — proven by dense `Gemma-4-31B` (`4/6` parity at `54.9k` vs. `3.25k`, `16.93×` compression) to be specifically a **sparse-QSA window dilution law**! Meanwhile, mounting separate `192–576`-tok micro-slabs via `/v1/kv/mount` (`A12c-v2`) exposed a **repeated-`<|im_start|>user` + tiny-slab GDN seam bug** (`11/12` calls saw only the final slab).
- **The Production Cure (`A12c-v3` & `A12d`):** Use the `0.35–1.18 ms` blind Stage-1 Neural MMU (`Hop-1 → Hop-2`, `1,506×–1,662×` compression) to locate the coupled slabs and pack them into **ONE contiguous working-set prefix** (`0` duplicate headers, `0` GDN seams) on compiled RAM-PLE `flare-h7-lightning-5m` — and handle live `5M` edits via `0.867 ms` `.kvcore/` `RetconShear` *(B10)* tombstoning with zero `5M` re-prefill!

#### Live Verified Receipts: Cross-Family 3-Seed `A12c-v3` (`2M + 5M`) & `A12d-5M-DynamicEdit` Phase 1
1. **Triple-Crown 3-Seed `A12c-v3` Replication (`n = 72` Paired Trials, `360` Audited C8 Calls Across `Qwen4-35B`, `Gemma-4-31B` & `Gemma-4-12B`, Tables 62e, 86 & 93):**
   - **`Qwen4-35B-A3B` (`2M + 5M`, `3` Seeds `[42, 101, 202]`, `180/180` Audited C8 Calls, `2,116 tok/s`, `0/180` Cutoffs, Table 62e):** Two-stage blind `Hop-2` (`arm2_twostage_hop2_contiguous`) scored **`29/36` (`80.56% ± 4.81%`)** (`15/18` @ `2M`, `14/18` @ `5M`, `3.00/3` slabs hit) = **`100.0%` Oracle retention (`29/29`)**, beating `Hop-1` (`23/36`, `+6/-0`, exact two-sided McNemar `p = 0.0312`) and blind/shuffled (`0/36`, `p = 3.73e-9`).
   - **`Gemma-4-31B-QAT` TP=2 (`2,097,152` tok = `8.0×` Beyond `256k` Native, `3` Seeds, `90/90` Audited C8 Calls, `0/90` Cutoffs, `1.175 ms` Stage-1 `790×↓`, Table 86):** `arm2` scored **`12/18` (`66.67% ± 0.00%`, `4/6` every seed)** = **`100.0%` Oracle retention (`12/12`)**, beating `Hop-1` (`9/18`, `+3/-0`) and blind/shuffled (`0/18`, `p = 4.88e-4`).
   - **`Gemma-4-12B-QAT` TP=1 (`2,097,152` tok = `16.0×` Beyond `128k` Native, `3` Seeds, `90/90` Audited C8 Calls, `2/90` genuine 12B runaway cutoffs, `3.699 ms` Stage-1 `790×↓`, Table 93):** `arm2` scored **`11/18` (`61.11% ± 9.62%`)** = **`91.67%` Oracle retention (`11/12`)**, beating blind/shuffled (`0/18`, `p = 9.77e-4`).
   - **Triple-Crown Pooled Power (`n = 72`):** **`52/72` (`72.22%`) = `98.11%` Oracle retention (`53/72`)**, **`+12/-1` over `Hop-1` (`41/72`, exact two-sided McNemar `p = 0.00342`)**, and **`52/0` vs. blind & shuffled (`p = 4.44e-16`)**!
2. **`A12d-5M-DynamicEdit` Phase 1 — 18 Coupled 3–4-File Tasks at `5,013,504` Tokens (`4.78×` Beyond `1M` Native, Table 79):**
   Across `153 × 32k` bricks spanning `6` domains (`108/108` audited C8 calls on compiled RAM-PLE `flare-h7-lightning-5m`, `1,719.9 tok/s` E2E, `0/108` cutoffs):

   | Arm (`5,013,504` Tokens, `18` Coupled 3–4-File Tasks) | Pass@1 | Explicit (`9`) / Chained (`9`) | Slabs Hit & Compression | `MeanGen / MaxGen / Cut` | Exact McNemar vs. `arm2` |
   |---|---:|---:|---:|---:|---|
   | `arm0_blind` / `arm_neg_shuffled` | `0/18` (`0.0%`) | `0/9` / `0/9` | `0.00/3` | `68–215 / 570 / 0` | `17/0` (**`p = 1.53e-5`**) |
   | `arm1_hop1_only` | `10/18` (`55.56%`) | `9/9` / `1/9` | `2.22/3` (`1,054×`) | `1,211.1 / 3,446 / 0` | `8/1` (**`p = 0.0391`**) |
   | **`arm2_a12cv3_hop2` (`0.562 ms` blind Stage-1)** | **`17/18` (`94.44%`)** | **`8/9` / `9/9` Chained!** | **`3.00/3` (`1,505.7×`)** | `1,551.8 / 2,706 / 0` | **`94.44%` Oracle (`p = 1.0`)** |
   | `arm3_oracle` | `18/18` (`100.0%`) | `9/9` / `9/9` | `3.00/3` (`5,660.5×`) | `1,517.1 / 2,352 / 0` | Ceiling |

   Paired with **Phase 2** (`0.867 ms` live mid-session `.kvcore/` `RetconShear` *(B10)* contract edit @ `5M` with **ZERO `5M` re-prefill**: **`6/6` `100%` `v2` pass & `0/6` bleed** vs. `0/6` untombstoned `66.7%` bleed, `p = 0.03125`; see [M07 §7.4](M07_agentic_memory_and_kvcores.md)), KVDeck organizes `5M → 10M` coding workloads into a **3-Tier Coding Fallback Ladder** (detailed in [M07 §7.5](M07_agentic_memory_and_kvcores.md) and [M11 §5.C](M11_execution_loops_and_harnesses.md)):
   - **Tier 1 (`A12c` / `A12d`):** Blind `5M` Stage-1 Neural MMU (`0.562 ms`) → Contiguous `.kvb` Working-Set Promotion (`17/18 = 94.44%`, `9/9` chained multi-hop, Triple-Crown `52/72 = 98.11%` Oracle retention across `Qwen4-35B`, `Gemma-4-31B` & `Gemma-4-12B`).
   - **Tier 2 (`A12e-SWE-5M` → `A12f/A12g-SWE-10M` 3-Seed `N = 36`, Tables 96, 123 & 130 — Proven Past `10M` Real Tokens & Exceeding Oracle Ceiling!):**
     - **`5M` Single-Seed Proof (`A12e-SWE-5M`, Table 96):** `5,013,504` tok (`4.78×` native, `153 × 32k` bricks / `1,696` files / `12` repos, `70/70` C8 calls, `0` cutoffs) hit **`5/12 (41.67%) = 125.0%` Oracle** (`0/12` blind/shuf `p_1s = 0.03125`, `3.06 ms` MMU, `5.54 ms` excision, `0.027 ms` traceback-hop).
     - **`10M` 3-Seed Scale-Up (`A12f-SWE-10M`, Table 123):** Scaling `2×` to **`10,027,008` real tokens (`9.56×` beyond `1M` native, `306 × 32k` bricks / `3,105` files / `24` repos, `N = 36` paired tasks across Seeds `[42, 101, 202]`, `209/209` audited C8 calls @ `1,601.7 tok/s`, `0/209` cutoffs, `0` leaks)** held **`3.481 ms`** blind Stage-1 MMU with **`0%` recall loss scaling `5M → 10M`** and hit **`10/36 (27.78%) = 90.91%` Oracle Retention** (`10/11` vs. Oracle `11/36`, `p = 1.00`; **`10/0` vs. `0/36` blind & shuffled, `McNemar p_2s = 0.00195`**), while diagnosing working-set dilution (`K = 6` `33.6k` tok vs. Oracle's `10.3k` on `psf__requests-6028`) and an R1→R2 overwrite on noisy self-generated `<repro>`.
     - **`10M` Focused Working-Set + `CrossCheck` Cure (`A12g-SWE-10M-Focused-CrossCheck`, Table 130, `102/102` C8 calls, `0/102` cutoffs, `0` leaks):** Adding a **`1.021 ms` Stage-1.5 Focus Filter** (`K <= 3`, shrinking working set **`33.6k → 11.3k` tok [`-66.3%`, `885.0×` compression] at `100%` recall parity**) vaulted **`arm_b` (`Focused + RetconShear` *(B10)*)** to **`12/36 (33.33%) = 109.09%` Oracle Retention** (**`4/12` on every single seed `42/101/202`**, **`36/36` patch-applied**, **`4` B10 rescues / `0` regressions**, `sympy-19783` `3/3`, **`12/0` vs. blind & shuffled `McNemar p_2s = 4.883e-4`**)! Clean-room blind **`CrossCheck` *(B4/B9)*** hit **`11/36 (30.56%) = 100.00%` Oracle** (`p_2s = 9.766e-4`) and locked the exact engineering rule: gate **ONLY** noisy self-generated `<repro>` triggers with blind `CrossCheck`, never override deterministic `visible_pre_tests` repairs ([M11 §5.A & §5.C](M11_execution_loops_and_harnesses.md)). Cross-family **`K-NANO-SWE5M` (`Table 149`, `NemoChonk-Nano`, `5.01M` tok)** also verified `37/37` true zero-copy NoPE mounts (`alloc=0`, `1.298 ms` compose, `731.3 tok/s` C8, `0` SSD writes) and `2/12 = 66.7%` Oracle blind (`0/12` blind/shuf; solving `psf__requests-6028`!) while isolating its raw Pass@1 gap strictly to preview `SEARCH/REPLACE` format adherence (`66.7%` vs. `Qwen4` `100%`).
   - **Tier 3 (`Hippo-v3 + L3`):** Scattered `8×2k` micro-bricks (`margin_mode="top_m_vs_median"`, Löwdin `jepa_gdn_ortho_sym_norm`, `65.62%` vs. Dense-RAG `62.50%` at `-86.89%` query prefill) paired with `0%`-VRAM `L3` Concept Maps when evidence is widely dispersed.

---

### Capstone Track 9 — Persistent Multi-Room Video World Memory (`MiniMax-H3`) & `ComfyUI-MAINodes`

#### The Broken Seam (Video Diffusion Amnesia, Ghost Respawn, Pink-Elephant Negation & `ContextNoise × KeystoneAttention`)
Autoregressive video DiTs (`MiniMax-H3`, `24 fps`) suffer four coupled memory traps whenever a camera leaves a room and later returns:
- **Sliding-Window Amnesia (`arm0`):** Dropping Room A from the sliding window causes Room A's architecture and even the protagonist to vanish upon return (`DINOv2 = 0.068–0.258`).
- **Stale Keyframe Ghost Respawn (`arm1` & Full Official `Geiru Best`):** Anchoring return clips to Room A's initial `t = 0` keyframe restores the room's walls, **but resurrects deleted/picked-up objects back onto bare surfaces (`5/5` ghost respawns)** — or erases newly placed objects (**ghost-deletion**)!
- **The Pink-Elephant Negation Law vs. True `.kvcore/` `RetconShear` *(B10)* Entity Omission (`W2c-v3`):** Writing `"no apple on the desk"` in the text prompt *still* injects the token `"apple"` into cross-attention and causes the DiT to hallucinate a red apple back onto the desk! True **`.kvcore/` `RetconShear` Entity Omission** — stripping tombstoned entities completely from the conditioning prompt and anchoring strictly to the verified post-mutation latent `lat_post` + `capstone back` doorway lock — cures both failures simultaneously.
- **The `ContextNoise × KeystoneAttention` (`mask < 0.5`) Donor-Pool Interaction:** In paired testing against Full Official `Geiru Best`, enabling `ContextNoise` sets `mask >= 0.6` on latents `1..3` — which **shrinks `KeystoneAttention`'s `mask < 0.5` donor pool by `50%` (`6 → 3` latents)** on cross-room returns! Understanding that exact mask threshold interaction explains why naive `ContextNoise` stacking degrades cross-room return conditioning unless donor latents remain cleanly below `mask < 0.5`.

#### The Shipped `ComfyUI-MAINodes` v4 Architecture (`kvdeck_text_bricks.py` @ `aeb0df4`, `10` Nodes, `28/28` `-W error`, Zero Edits to ComfyUI Core)
The standalone `ComfyUI-MAINodes` (`kvdeck-text-bricks` v4, including v3 `threading.RLock()` re-entrant deadlock cure `aa42a5d` + v4 `MAINodes_H3SurgicalRetake` `aeb0df4`) packages KVDeck's memory primitives directly into **10 ergonomic ComfyUI nodes** for `MiniMax-H3` (`Qwen3-VL-32B`, `50` layers) with zero pickle I/O, full **`--lowvram` / consumer `16–32 GB` Kijai `list`-handoff block-streaming safety**, and a ready-to-import drag-and-drop workflow (`examples/kvdeck_retconshear_world_workflow.json`):
1. **3-Lane Storyboard Memory Bus (`KVDeckSceneBank` / `MAINodes_H3SceneBankStore`):**
   - **Lane `T0` (`pinned_t0`):** Immutable Cast / World / Camera bricks compiled with automatic `T0` sink-primer stripping (`411×` error cure: `14,803 → 36.0`) and pinned across every shot.
   - **Lane `T1` (`locations_t1`):** Named swappable Location slots (`SceneLocationSlot`, e.g., `"room_a"`, `"hallway_b"`) storing the compiled `KVDECK_TEXT_BRICK`, its post-mutation exit keyframe `LATENT` (`lat_post`), and its SHA-256 `retconshear_receipt`. When the camera leaves Room A → Room B → Room A, `yoink_to_ram("room_a")` offloads Room A's text KV + latent cleanly to CPU RAM and `select_location("room_a")` reloads it intact upon return — zero re-encoding, zero background drift!
   - **Lane `T2` (`MAINodes_H3TextBrickAssemble`):** Live `[Shot Action]` suffix stitched onto `T0 + T1` via an exact rectangular causal mask (`build_rectangular_causal_mask`), emitting standard ComfyUI `CONDITIONING` with exact `minimax_token_tags`, `minimax_refs`, and `kvdeck_brick_spans`.
2. **First-Class `MAINodes_H3RetconShear` *(B10)* Excision Node:**
   - Enforces **true entity omission** (stripping tombstoned prop clauses without pink-elephant negation words while preserving `S1` `doorway_geometry`), supports **bidirectional `ADD → DELETE`** (tombstone beats stale `added_entities`), auto-selects **`lat_post` (`select_exit_frame`, `exit_frame_index=-1`)** with a warning on stale `lat=0`, runs an **eye-safe connected-component residual gate (`verify_zero_residual`)** filtering isolated speckles/character features while catching contiguous ghost clusters, emits a deterministic SHA-256 `retconshear_receipt`, and inspects `video_latent["noise_mask"]` / `context_noise_strength` to warn whenever `effective_mask >= 0.50` would halve `GeiruKeystoneAttention`'s donor pool!
3. **Disk Persistence, `RetconShear` Prompt-Card Patching & Chain-Safe `Top-8` DiT Dual-Keystone:**
   - `MAINodes_H3TextBrickCompile` + `MAINodes_H3TextBrickSaveLoad` persist zero-pickle `.kvb.safetensors` + `.kvb.json` bricks (`max_abs = 0.0` in `1.73–1.99 ms`), while `MAINodes_H3PromptCardPatcher` applies canonical hashing + `RetconShear` entity tombstones to single prompt cards.
   - `MAINodes_H3DiTBrickKeystone` (`apply_text_brick_keystone_sdpa`) defaults to **`block_mode = "top8_strided"` (`16,20,24,28,32,36,40,44`)**, cutting DiT overhead from `2.81×` (`all_50`) down to **`1.14×–1.29×`** (`1.71×` faster than All-50) while preserving `100%` Room-A lock (`SSIM 0.800 / Wall 0.822 / Door 0.964`, Table 95). Crucially, it fixes the naive `attn.forward` overwrite bug (which wiped `13/13` `GeiruKeystoneAttention` `KA(20)` hooks and cost `-0.121` SSIM in `W2k` Part 2!) via **chain-safe additive composition**: because `"text"` and `"video"` key rows are strictly disjoint, on overlapping blocks (`{32,36,40,44}`) it runs upstream `KA(20)` intact (`y_prev = W_o(out_base + Δ_video) + b_o`) and adds ONLY `+ W_o Δ_text` (no double `b_o` bias!), preserving **`13/13` `KA(20)` lighting blocks** (`9/13` disjoint + `4/13` additive)!
4. **Zero-Mask Dynamic Subject Room Brick (`v3`, `aa42a5d`) & Surgical Intra-Clip Video Re-Take (`v4`, `aeb0df4`):**
   - **`MAINodes_H3XAttnSalienceTap`:** Read-only, bit-exact internal `Q_video × K_text` cross-attention tap on Top-8 blocks during Clip 1 (`< 150 MB` transient VRAM, **`~75 KB`** CPU `H3_SALIENCE_HANDLE` with `threading.RLock()` thread safety @ `aa42a5d`, **ZERO SAM, ZERO DINO, ZERO manual boxes**!).
   - **`MAINodes_H3DynamicRoomBrick`:** Wires after `H3ClownKeyframe` (`placement="capstone front"`), ships **`5` creator presets** (`wide_lock_free_subject` [default `arm3`], `cinematic_reframe`, `loose_story_beat`, `static_tripod_lock`, `custom`), emits a live `salience_preview` `IMAGE`, and stays **`100%` consumer `16–32 GB` `--lowvram` / Kijai `list`-handoff block-streaming safe** (via `x.pop()`, zero persistent per-block GPU weight caches, `try/finally` step cleanup, and head-chunked SDPA).
   - **`MAINodes_H3SurgicalRetake` (`10th` Node, `v4 @ aeb0df4`, `h3_surgical_retake_math.py` zero-`torch` pure math):** Zero-SAM, zero-retraining intra-clip variable-stiffness surgical video re-take combining a **2D Connected-Component satellite pruner (`min_component_ratio = 0.10`)**, **3 creator stiffness presets** (`micro_tweak 0.45`, `surgical_retake 0.65`, `bold_reperformance 0.78`), and a reusable **`H3RoomKVBank`** (`0.017 s` prep reuse across retakes!).

#### Live Verified Receipts (Every Clip Eyeball-Verified + Quantitative)
1. **Zero-Decay `70.5 s` 12-Clip Multi-Room Cinema Rollout (`W2e-Cinema70s`, `1,692` Frames, Table 83):**
   Across 3 full zero-cut multi-room cycles (`Study → Conservatory → Copper Kitchen → Study`, `Clips 4..12`, `W2d` 2-object mutation in Table 81):
   - **Room-A 4-Revisit Persistence (`Clips 4, 7, 10, 12` → `t = 70.5 s`):** **`SSIM = 0.797 → 0.811`** (mean **`0.8053`**, slope **`+0.00132/clip`** — **zero decay!** vs. sliding `0.2472`, `+0.558` gain), **`Wall SSIM = 0.8520`**, **`4/4` `BOTH_CLEARED_ROOM_A_LOCKED`** (`Max Red = 0.0008 / Blue = 0.0014` across all 4 revisits!), Room B `0.982` & Room C `0.952` `DINOv2`, **`100%` (`9/9`) `VoE α = 0`** static write-skip, and **`1.873×`** cumulative `Mode 2A` `Qwen3-VL-32B` text-brick speedup at `cos = 1.0000000`.
2. **Bidirectional `ADD → DELETE` World-State Lifecycle (`W2i`, Table 91):**
   Full `Empty → ADD → 100% Off-Camera Room B → PERSISTS → DELETE → 100% Off-Camera Room B → BARE AGAIN` passed **`100%` on BOTH transitions**: Phase-1 `ADD` persisted the crimson box (`1.0345` vs. naive initial-KF ghost-deletion `0.0000`), and Phase-2 `DELETE` restored a `100%` bare desk (`0.0000` vs. stale `ADD`-KF ghost-respawn `0.9752`), with live Mode-2A `1.59–1.63×` @ `cos = 1.0000000`.
3. **`N = 5` Diverse Worlds Generalization & Full Official `Geiru Best` Steelman (`W2f`, `W2g`, `W2d-GeiruBest`, `W2j`, Tables 81b, 88, 90, 92):**
   - Across `5` distinct worlds with zero per-environment tuning (`cyber_lab`, `alchemy_tower`, `kyoto_teahouse`, `starship_bridge`, `paris_patisserie`), `KVDeck SceneBank + RetconShear` swept **`5/5`** structural wins (`SSIM = 0.704 ± 0.150` vs. `0.290`, `p = 0.00338`, `dz = 2.79`; Doorway `0.810`, `p = 0.00046`), and `W2g`'s full-frame object-exit gate cured `env2_alchemy_tower` to **`0.0000` ghost / `0 px` cobalt (`-100%`)**.
   - **Paired Steelman vs. Full Official `Geiru Best` (`Arm 1b`, Table 92):** Official `Geiru Best` (`ContextNoise 1.0` + full Clip 1 `front=0, back=40`) suffered **`5/5` (`6/6` incl. empty-hand cart-drop) surface ghost respawns** (`1.045 ± 0.138`), whereas **`KVDeck SceneBank + RetconShear/DeGhost` (`Arm 2`) cut ghosts `-99.1%` (`0.010 ± 0.019`, `5/5` unanimous, `t = -16.40`, `p = 0.000081`, `dz = -7.33`)**, won `5/5` Doorway (`p = 0.0208`) + `+0.190` Wall SSIM (`p_1s = 0.0469`), and exposed why `ContextNoise` (`mask >= 0.6` on latents `1..3`) shrinks `KeystoneAttention`'s `mask < 0.5` donor pool by `50%` (`6 → 3` latents) on cross-room returns (honestly crediting `Geiru Best` for edging `Flow` `0.267 vs. 0.241`).
4. **Shipped `ComfyUI-MAINodes` v2 `3.40×` Crossover, `W2k` Two-Factor Zero-Cobalt Law & `W2l` Voiced Penguin+Clown `Ref2VA` (`W2b-v2`, `W2g`, `W2k`, `W2l`, Tables 82, 90, 95 & 97):**
   - **Length Crossover on `Qwen3-VL-32B NVFP4` (`256 → 4,096` tokens, `80%` cached prefix):** All shipped nodes passed live (`0` pickle, `max_abs = 0.0` `.kvb.safetensors` in `1.73–1.99 ms`, `T0` primer **`411×`** cure `14,803 → 36.0`, `Mode 2A` `cos = 0.99996` visual twin). At **`4,096` tokens**, **`Mode 2A` hits `3.40×`** (`cos = 0.99944`, `>1.0× / >2.0×` crossovers at `256t / 869t`), **`Mode 1B` hits `3.03×`** (`374t / 1,603t`), and **`Mode 2B` (`10%` CacheBlend) hits `2.60×`** (`520t / 1,966t`).
   - **Chain-Safe `Top-8` Selective DiT Dual-Keystone (`W2g` & `W2k` Part 2, Tables 90 & 95):** Default `top8_strided` (`16,20..44`) runs at **`1.14×–1.29×`** (`1.71×` faster than All-50 `1.95×–2.81×`) while keeping `100%` Room-A lock (`SSIM 0.800 / Wall 0.822 / Door 0.964`) and preserving all `13/13` `KA(20)` lighting blocks via `+ W_o Δ_text` additive composition (fixing All-50's `-0.121` SSIM overwrite).
   - **`W2k` Two-Factor Zero-Cobalt Early-Transition Law (`3` Seeds, Table 95 — Extended Ritual #6 auditing BOTH early `f=10..65` AND settled `f=120..140`):** Auditing early transition frames caught two subtle leaks missed by settled-frame-only checks: an open-cart Clip-2 tail (`88.3 px/f` cobalt) triggered a `1,487 px` early blue puddle (`W2g`), and a `432 px` doorway-hand residual in raw `Exit40` leaked on `2/3` seeds (`0 / 0 / 757 px` early, `4.54 / 0.00 / 3.85` settled). Pairing **(1) a Closed-Chest Clip-2 tail** + **(2) a `0.44%` zero-px hand-clean exit anchor** delivered **`3/3` seeds `0.0 ± 0.0 px` early puddle AND `0.000 ± 0.000` settled ghost** vs. `3/3` Official `Geiru Best` respawns (`1.216 ± 0.079`, **`t = -26.71`, `p = 0.0014`, `dz = -15.42`**)!
   - **`W2l` Voiced Dual-Character `Ref2VA` Crossover & Eye-Safe Connected-Component Filter (Table 97):** On live `896×512×141f`, `24 fps`, `48 kHz` stereo `MiniMax-H3 Ref2VA` starring Archmage Penguin (`p302` voice) + Pink-Hair Santa Clown Lady (`clown_AUDIO_128` voice), `Geiru Alone` ghost-respawned the full glowing cobalt flask in the stone bowl (`6,129 px`, `0.929` ratio), whereas **`Geiru + KVDeck RetconShear`** held a **100% visually bare stone bowl (`141 px` = `-97.7%` ROI px, `0.021` ratio, `0` flask)** with **Penguin's cobalt eyes 100% untouched** via `verify_zero_residual`'s eye-safe connected-component cluster filter and crisp word-for-word synced `48 kHz` comedy dialogue *(honest minor blemish logged via Ritual #6: a tiny transient floating hat tuft at early `f=45`, gone by `f=65..135`)*.
5. **Live GPU Proof of Shipped `ComfyUI-MAINodes` v2 (`W2m`, Table 98) & `20`-Clip `117.50 s` ≈ 2-Minute Zero-Decay Cinema Endurance (`W2n`, Table 99):**
   - **`W2m` Live GPU Proof (`7e4c969`, Table 98):** Directly importing shipped `ComfyUI-MAINodes` v2 on GPU proved chain-safe `+ W_o Δ_text` composition delivers **`+0.124` full SSIM recovery on `All-50` (`0.679 → 0.803`)** while preserving **`13/13` `KA(20)` hooks intact** (`13/13` chained; honest note: `13/13` `KA(20)` tightly anchors lighting `dY = -0.14%`, so stronger relighting should intentionally dial `KA` balance down rather than clobbering hooks). Default **`top8_strided` (`8` blk)** hit **`SSIM = 0.808` / `Wall 0.825` / `Door 0.954`** (`DINO 0.832`, spotless `0.001/0.001` bare desk) at **`1.18×` steady (`1.79×` faster than `All-50`)**.
   - **`W2n` `20`-Clip `117.50 s` (`2,820` Frames) Zero-Decay Multi-Room Cinema Endurance (Table 99):** Across `5+` full 3-room cycles (`6` Room-A revisits `C4,7,11,14,18,20`), `KVDeck + RetconShear` sustained **zero-decay `DINOv2 = 0.7635` with positive slope `+0.0281/min`** vs. Arm 0 sliding amnesia `0.4955` (`-0.1600/min`, `+0.2680` gain; all-17 mean `DINO 0.8707 / Seam SSIM 0.7984`; Room B `0.9711`, Room C `0.9359`), **`100%` mid-rollout bidirectional `ADD → DELETE`** (`ADD` red box `2.000` [`2,547/2,504 px`] vs. Arm 0 lost `0.280` → post-`DELETE` bare desk `0.034 → 0.002`, **`1 px` @ `117.5 s`**!), **`100.0%` (`15/15`) `VoE α = 0`** static-clip skip (vs. `26.7%`), and **`1.713×` steady `Mode-2A` `Qwen3-VL-32B` speedup at `cos = 1.0000000`** (`1.510×` net incl. compile).
   - **`W2l-v2` Airtight Sanctum ↔ `100%` Off-Camera Holiday Gift-Wrap `2×2` Quad Crossover (Table 115):** On visually separated `896×512×141f`, `48 kHz` `Ref2VA` (`tail_vs_room_a_ssim = 0.1781`), `arm0` sliding mashed the Christmas cabin into the Sanctum (`DINO 0.368`) and Official `Geiru Alone` ghost-respawned the glowing cobalt flask in the bowl (`42,936 px`, `0.879` ratio, popping out at `f=140`), while **`Geiru + KVDeck RetconShear`** held a **`100%` visually bare silver bowl across ALL early and settled frames (`f=45..140`)**, **`DINOv2 = 0.576` (`+0.220` vs. `Geiru Alone` `0.356`)**, and **`24.2×` lower blue proxy (`1,776 px`)** with crisp dual-voice comedy.
6. **The Two Exact MiniMax-H3 Dynamic Subject Decoupling Laws (`W2l-v3` & `W2l-v3b`, Tables `142` & `142b`, Clean `20`-Step Base, Raw `lat=40`, ZERO SAM/DINO/Manual Masks):**
   Always-on `KA(20)` (`arm0`) locks the wide room (`SSIM 0.892`) **but freezes subjects in their Clip-1 pose (`0.489×` freedom) and yanks characters back out the doorway at `f=140` (`0.0861` yank)**, while delaying `KA` to `25%` (`W2l-v3` `arm1/arm2`) freed the subject (`2.62×`) at the cost of camera zoom-in (`SSIM 0.284`). Paired `W2l-v3b` ablations (`Table 142b`, Ritual #6 vision-eyes verified) locked **two exact laws**:
   - **Decoupling Law #1 — Static Room Geometry MUST Lock From Step 0 (`swap = 0`):** Even `2` unpinned early steps (`arm5`, `0%–10%`) zoom the camera in (`SSIM 0.263`) and hallucinate an extra chalice (`bowl = 636 px`)!
   - **Decoupling Law #2 — Front-Only Anchor + All-50-Block Exact Additive Softmax Logit Bias `log(0.01) = -4.605` (`arm3_step0_pure_autoshear_front_only`, WINNER):** Replacing multiplicative `K * w` with exact additive softmax logit bias $\log(w_{\text{eff}}) = \log(0.01) = -4.605$ ($\exp(s + \log w) = w\exp(s)$ with zero sign-flip when $q \cdot k < 0$) across all `50` DiT blocks + front-only `placement="capstone front"` locks the **pixel-exact wide Sanctum (`SSIM = 0.594`, `>2.1×` over `arm1/2`, `0` zoom-in, `1` bare empty bowl `259 px`)** while **freeing the subject `2.321×` (`4.75×` over `arm0`!)** and cutting doorway yank **`8×` (`0.0861 → 0.0108`)** — whereas adding a back capstone (`lat = -1`, `arm4`) still pulls `f=130..140` backward (`0.0899` yank) despite `log(0.01)` shear!
7. **Live Multi-World Proof of Shipped `MAINodes` v3 (`W2l-v4`, Table 152), Fair `Ref2V` Room-Ref `MAINodes_H3SurgicalRetake` v4 (`Tables 156, 159 & 172`), `PlatoKey v2` + `PlatoKey-VL v2` (`Tables 164, 166, 172 & 175`), & `TAEH3` Step-4 Live Eye (`Table 175`):**
   - **Shipped `MAINodes` v3 Live Cross-World Proof (`W2l-v4`, Table 152):** Live execution of shipped `MAINodes_H3DynamicRoomBrick` matched `W2l-v3b` to **bit-exact `L1 = 0.000000`** (`< 2.6 ms` overhead) and generalized zero-mask to a brand-new Moonlit Clockwork Observatory↔Greenhouse world (**`SSIM 0.2224 → 0.8083` = `3.63×`**, `Static L1 3.91×↓`, `6.9×↓` doorway yank, `0 px` ghost orb, open door revealing sunlit greenhouse on re-entry!) while catching & immediately fixing a real `H3SalienceHandle.summary()` re-entrant `threading.RLock()` deadlock (`aa42a5d`).
   - **Shipped `MAINodes_H3SurgicalRetake` v4 vs. Fair `Ref2V` Room-Ref Baseline (`Tables 156, 159 & 172`, `aeb0df4`, Wave 2 HF: `MATLOWAI/kvdeck-world-memory-mainodes`):** Across Observatory & Sunlit Botanical Greenhouse (20-step clean base, zero SAM/DINO), 2D CC satellite pruning (`min_component_ratio = 0.10`) erased `-25.5% / -27.8%` stray islands (`3.97×↓` right-door L1) and delivered **`SSIM_pre = 1.0000`, `Room_SSIM_out = 0.9998`, `63.05×–82.17×` selectivity, `1.45×–1.57×` faster wall time, and `0.017 s` reusable `H3RoomKVBank` prep** (vs. text-only re-roll `1.37×–2.59×` and clip-anchored hard inpaint `33.88×` @ `0.96×`). Head-to-head against a **Fair `Ref2V` Room-Ref baseline (`<Picture 1> = Base f=0`, `Table 172`)**, `MAINodes_H3SurgicalRetake` still crushed it across BOTH worlds:
     - **Greenhouse (`61.4 s` vs. `94.3 s` = `1.54×` faster):** `SSIM_pre = 1.0000` (vs. `0.7193`), **`Room_SSIM_out = 0.9995` (`88×↓` room drift** vs. `0.7268`), and **`77.01×` selectivity (`20.7×` sharper** vs. `3.72×`)!
     - **Observatory (`83.5 s` vs. `89.6 s`):** `SSIM_pre = 1.0000` (vs. `0.7904` early flipper lift), **`Room_SSIM_out = 0.9990` (`37.7×↓` room drift** vs. `0.8715`), and **`71.41×` selectivity (`14.2×` sharper** vs. `5.03×`)!
   - **`PlatoKey v2` (`50.3 MB`) → `PlatoKey-VL v4` (`84.59 MB`, `211×` Smaller Than `17.45 GiB` `32B`) & Nonlinear Riemannian Pullback Geometry (`Tables 164, 166, 172, 175, 183, 186 & 200`, Arc 2 — 100% Closed!):**
     - **Why Flat Euclidean Conditioning MSE Fails (`Tables 186 & 200`):** Measuring the nonlinear DiT pullback metric $g_c = J_D(c)^\top J_D(c)$ through frozen `MiniMax-H3` (`condition_proj → TokenRefiner → DiTBlock[0,1]`, `cos = 0.999995` parity) across noise scales $t \in \{0.2, 0.5, 0.8\}$ reveals that static linear `condition_proj` sensitivity has only **`0.1534` cosine similarity** with true nonlinear curvature, effective perceptual rank collapses **`5,120 → 73.9`**, and **`80.30%` of curvature energy lives in the top `64` off-diagonal coupled eigenmodes** (`p99/p01 = 1.38 × 10⁷×`, full 50-block DiT causal JVP `4.78×/3.76×/3.20×`). In our controlled 5-rung causal ablation (`Table 200`, identical Tikhonov floor + trace norm), an exact **isospectral Haar shuffle (`Δspec = 4.3e-14`)** scored dead last (`0.84980`), while full nonlinear pullback `R4` decisively beat Shuffled (`boot p = 0.0008`, `24/32` Held-Out-32 `p = 0.012`), Diagonal `R3` (`p = 0.0042`), and Euclidean `R1` (`p = 0.0018`, cutting Red Fox Pixel MSE `-26.3%` to `0.01630`!) — proving flat MSE wastes `~98%` of weight on perceptually dead directions!
     - **`PlatoKey-VL v4 (Qwen4-35B → H3 · 84.59 MB)` (`Tables 183, 186 & 200`, HF: `MATLOWAI/platokey-qwen4-35b-to-h3`):** Composing frozen `50.28 MB` `PlatoKey v2` (`0.00000000` pure-text delta) + `21.86 MB` 4-depth ViT `[20,23,25,26]` + `7.54 MB` suffix + **`4.91 MB` 1-step self-correcting H3-KV polish** under $g_c$ cuts `OOD-8` real H3 DiT `(K_text, V_text)` MSE **`-16.1% to -17.1%`** (`32/32` Held-Out-32 unanimous `p < 1e-9`!), lifts Observatory `DINOv2 vs Native` **`+18.78 pts` (`0.6466 → 0.8344`)**, slashes unseen Red Fox Pixel MSE vs. Native **`-35.8%`** (`0.9368` DINOv2), and preserves `12/12` & `13/13` verbatim `p302` dialogue while dropping the separate `17.45 GiB` `32B` encoder!
   - **Closed-Loop Perceptual Gauge Holonomy ($F_{\mu\nu}$), Commitment Horizon & 3-Brain Triangle Holonomy ($F_\triangle$) (`Tables 175, 190, 204 & 207`, Arc 2 — 100% Closed!):**
     - **`N = 100` Step-4 Dual-Gate (`25.14 ms`, Zero External Encoders, `Table 204`):** Pairing `8.81 ms` `TAEH3` (`771×` faster than full H3 VAE) + `16.34 ms` frozen `Qwen4-VL` ViT at Step 4/20 (`4.17×–4.96×` early DiT) combines zero-label **Z-Scored Perceptual Gauge Holonomy (`0.8816` AUROC, Step-20 `DINOv2 ρ = -0.8309, p = 1.08e-26`)** with the **Step-4 Semantic Eye (`0.8882` AUROC)** into a **Dual-Gate hitting `0.9344` AUROC (Max) / `0.9324` (Sum)** (`FPR@90% = 0.160`) — beating both components (`p = 0.031 / 0.041`) and crushing External `CLIP` (`0.7680, p = 4.93e-5`) and `DINOv2` (`0.7924, p = 6.92e-5`)!
     - **High-Sigma Commitment Horizon (`σ >= 0.9855` → Step-4 Abort → Clean `R4` Reroute, `Table 204B`):** Live adaptive `R5 → Step-4 Eye → R4` routing revealed that high-sigma Steps 1–4 (`σ >= 0.9855`) already lock prop hue (so a Steps 5–20 hot-swap leaves Red Fox's lantern amber), whereas **Step-4 Abort → Clean `R4` Reroute** (`24` vs. `40` blind retry steps, saving `80%` of wasted `R5` steps!) **100% visually recovers the bright emerald-green lantern** (`PxMSE -29.3%` to `0.01630`, `DINO/Nat = 0.9397`, `SSIM = 0.502`) while Observatory `ACCEPT`s on Step 4 (`0` restarts)!
     - **3-Brain `Qwen4 → Igor → MiniMax-H3 → Qwen4` Vectorial Triangle Commutator $F_\triangle$ (`N = 64` Renders, `Table 207`):** Closing the full 3-brain loop with live `C8` `Igor` (`56/56` HTTP 200 @ `701.82 tok/s`, `0` cutoffs, `25.58 ms` sensor), the **Vectorial Triangle Commutator $F_\triangle$** (canceling modal-projection + 2-brain bias to first order) catches pure subtle/prop-color `Igor` drift (`N = 36`) at **`0.8765` AUROC (`DeLong p = 4.30e-5` vs. Shuffled)** — beating External `DINOv2 (0.6975)` and `CLIP (0.6914)` by **`+0.179 / +0.185` AUROC**, with full `N = 64` **`0.8096` AUROC (`p = 1.02e-4`)**, paired within-scene jump **`+5.70 σ_MP` (`p = 1.67e-6`)**, and an honest `F4_bridge_dropped` static-echo catch proving geometric holonomy and the Step-4 Semantic Eye are orthogonal complements!
     - **Epitaxial `E8 ∩ E2M1` DiT Quantization, Narrow-Calibration OOD Catch-and-Cure, SM120 Dual-Triton v2 (`3.08×–3.32×` > BF16), `16D` Barnes-Wall $\Lambda_{16} \cap \text{E2M1}$, & The 22-Frame Temporal Motion Catch:**
       - **Zero-Training `H`-SVD + 8D-LDLQ & The Textbook `token_refiner` WAY-OOD Catch-and-Cure:** Upgrading data-free `E8 ∩ E2M1 18b` (`0.00000000` `E2M1` cast err; `15.8×` DINOv2 over plain 2-bit RTN) to block-sequential zero-disk Hessian calibration (`1.05 GiB` peak VRAM, `0 B` disk) + 3-pass alternating `H`-SVD + exact 8D Block-Cholesky `LDLQ` + quantized-activation propagation (`6.25 GB`, `2.45 bpw`) initially beat `11.42 GB` `NVFP4` on the 3-scene calibration suite (`DINOv2 0.7999` vs. `0.7625`, `CLIP 0.9256` vs. `0.9157`, `SSIM 0.3852` vs. `0.3799`). **Crucially, running a strictly disjoint 0%-overlap 4-domain WAY-OOD stress test caught severe prompt-subject amnesia (`DINOv2 0.2488` vs. `NVFP4 0.7530`)** because `token_refiner.blocks.0..1` (`8` linears) had been calibrated on only 3 fantasy Ref2VA scenes (`70%` vision-pad tokens, rank-deficient!). **Cure (`Alpha v0.2`, live on public HF `MATLOWAI/minimax-h3-e8-e2m1-hsvd-ldlq-alpha` with `v0.1` archived in `deprecated/`):** Protecting `token_refiner.blocks.0..1` in BF16 + calibrating the `200` DiT linears on `N = 32` strictly disjoint 8-domain T2VA prompts (`damp_frac = 0.20`, `7.65 GB` / `3.01 bpw`, `1.49×` smaller than `NVFP4`, `0.00000000` `E2M1` err) vaulted **WAY-OOD DINOv2 `0.2488 → 0.7362` (`2.96×`)** and **WAY-OOD CLIP `0.6909 → 0.8874` (beating `11.42 GB` `NVFP4`'s `0.8858`!)**, beat `NVFP4` on 2D Cel-Shaded Anime (`0.686 / 0.877` vs. `0.589 / 0.808`), and restored the disjoint Greenhouse Penguin to **`DINOv2 0.760` (beating `NVFP4`'s `0.738`)**!
       - **Honest Single-Step Velocity QAD `HOLD/KILL` & `2×2` `W4A4` vs. `W4A16` Isolation (`Tables 213, 213b, 213c & 213d`):** Attempting to sharpen 22-frame motion via `48`-trajectory frozen-crystal Rank-32 `(U, V)` single-step velocity QAD (`200/200` bit-identical SHA-256 crystals, `12–14 GiB` peak QAD VRAM) yielded real per-scene wins after fixing `33.75×` SVD `(U, V)` norm asymmetry (`max_rel_uv_err = 8.40e-8` curing `2D Anime` mech drift `0.453 → 0.653` and cutting `Neon Tokyo` flicker `-37.8%`), **yet completing the full `2×2` `W4A4` vs. `W4A16` isolation falsified single-step QAD as a release upgrade:** across both `W4A4` (`0.694–0.699` DINO) and matched `W4A16` (`0.680–0.696` DINO), `48`-trajectory single-step QAD overfit OOD layout relative to **untouched zero-training `Alpha v0.2` (`0.7362` DINO / `0.8874` CLIP / `0.0659` `d2_abs` in `W4A16`; and `0.6989` DINO / `0.8780` CLIP / `0.0684` `d2_abs` at `2.12×` faster native `W4A4` `2.53 it/s` vs. `1.19 it/s`!)**. Result: honest `HOLD/KILL` on single-step QAD — zero-training `Alpha v0.2` remains champion!
       - **Clean-Room Apache-2.0 `Block-Stratified YaRN-in-Time (0–24)` Zero-Training Video Retiming, `Table 214d` + `P06` Live `720p` 3-Shot Showcase & Honest `Table 214` Step-2 v1 Goodhart Catch (`Tables 214–214d`, `ComfyUI-MAINodes @ 5ca7e86`, ZERO `CC-BY-NC`):** Auditing `MiniMax-H3`'s `16` temporal RoPE bands (`θ_t = 10,000`) proved that bands **`k = 0, 1, 2`** have wavelengths **`3.77f, 6.70f, 11.92f` — strictly inside one `17`-frame `(1, 4, 4, 4, 4)` VAE crystal**! Scaling all 16 bands uniformly (`Uniform TrueClock`) collapses adjacent Phase-0 single-frame tokens (`0 mod 17`), driving `>100%` `b40` velocity shock and blinding **`5.48×–12.06×`** checkerboard strobes! Applying a smooth $C^1$ cosine YaRN ramp (`k_lo = 2.0, k_hi = 5.0`) ONLY on macro-motion blocks `0..24` eradicated strobe (`6.1×–7.6×` lower late-$\sigma$ `v_out` shock) with zero training — **and revealed a crisp wavelength cutoff law:** `k_lo = 2.0` scaled only wavelengths `> 56f` (`k = 5..15`), leaving real speed near `0.92×–1.24×`. Sweeping **`k_lo ∈ {0.5, 1.0, 1.5, 2.0}` on full `56f` (`2.33 s`) clips (`Table 214c`)** confirmed exact wavelength physics $\lambda_k = 2\pi / \theta_k$: **`Blocks 0–24, k_lo = 0.5 (k_hi = 3.5)`** pins the `k = 0` (`3.77f`) crystal anchor while engaging the within-clip `k = 1..4` (`6.7f–37.7f`) motion carriers, delivering **`32/32 (100%)` strobe-free renders (`d2 = 0.904×–1.274×`)** and unlocking a **`2.35×` monotonic speed-control span (`2.95×` Active Top10: `1.509×` @ `2.0×` vs. `0.641×` @ `0.5×`)** with exact `0.0` identity diff at `1×` and zero training!
         - **`Table 214d` + `P06` Live `720p` (`1344×768 × 73f`) ComfyUI Showcase (`ComfyUI-MAINodes @ 5ca7e86`):** Running live `P04 GuardedSpark 25%` + Kijai Stock `comfy_kitchen` Video VAE verified (1) **3-Arm Swordswoman `TrueClock YaRN` (`0.57×` / `1.0×` / `1.65×`)** at `~63 s/clip` with crisp 1:1 cel linework and zero strobe (`d2 = 0.99×` / `1.00×` / `1.18×`); and (2) **Live 3-Shot `P06` Prior-Scene World Memory** (`H3TextBrickAssemble` + `PlatoReadR512Projector` + `SnapWorldMemoryRecord` + `Step4HolonomyGate` + `H3SurgicalRetake`), where **`MAINodes_Step4HolonomyGate` caught Shot 2's live geometry drift (`cos_dist = 0.1432 > 0.05`, `pass_gate = False`)** when a raw latent bypassed `H3ClownKeyframe`, and verified Shot 3's `H3SurgicalRetake` (`cos_dist = 0.0212 < 0.05`, `pass_gate = True`, `snap_world @2` SHA-256 OK)!
         - **Honest `Table 214` Step-2 v1 Goodhart Catch → `T214e` → `Table 214f` → `Table 214g` Complete Cure & `ComfyUI-MAINodes @ 8b45b20` (`Tables 214e/f/g, 242b-v3, 242c, 246`):** See the full engineering case study immediately below for **`Table 214g` (`0.5×` Half-Time Silky Flow Cure)** (`G2` `8/8` winner `Flow Jerk = 0.0870`, `0` valleys; `G3` `C_4 = 0.2993`). In parallel, **`ComfyUI-MAINodes @ 8b45b20`** verified the full `brick_dials/` + `H3DiffBranchCache` stack on real SM120 silicon and live `720p` video:
           - **`Table 242c` (Live `2.33 s` `56f` `720p` Smoke):** `H3DiffBranchCache` `stride=2` delivered **`1.54×` (`1.5357×`) live DiT speedup** (`56.27 s → 36.64 s`, `16/25` computed, `9` skipped, `0` fallbacks, `4f = 1.1060×`, `17f = 1.1041×`, `0` frozen, `0.0` clip, `SSIM outside = 0.99835` = `2.1×` tighter outside), verified `H3ProKvE8pBrickCodec` (`6.714×` vs. BF16, `max_rel_err = 7.08e-7`), and caught a live P0 packed-3D `(1, 1, 1651008)` `ValueError` in `_apply_active_mask_lock` when ComfyUI `SamplerCustomAdvanced` packs `NestedTensor((z_v, z_a))` before `model_function_wrapper` — immediately fixed via `latent_shapes` unpack/repack in `8b45b20`.
           - **`Table 242b-v3` (`ComfyUI-MAINodes @ 8b45b20` SM120 Proof — `4/4` STRICT PASS, `0 B` Leak Across `40/40` Cycles):** Verified (1) live packed-3D `(1, 1, 1651008)` AV + 3D SAM2 mask (`0` `ValueError`, `0.0` outside-mask video drift, `0.0` computed-step audio error), (2) WeakRef room-brick cache (**`0/20` aliasing collisions**, `20/20` live hits, `0.0` error), (3) `H3ProKvE8pBrickCodec` chunked encode dropping peak VRAM **`1.6092 → 0.7960 GiB` (`2.02×` lower)** and cutting encode time **`1.98×` (`454.01 → 229.01 ms`)**, and (4) KV length mismatch fail-closed + `720p` `56f` tiled LSE (`2.4959 GiB`, parity `< 1e-5`).
           - **`Table 246` (`PROMOTE` — `H3DiffBranchCache` Phase-2 Active-Token FFN/MLP Packing):** On real MiniMax-H3 `720p` dimensions (`D_hidden = 5,376, D_mlp = 14,336, S = 17,372, H = 56, D_head = 128`, `13/13` CPU real-contract tests in `1.48 s`), keeping attention 100% exact (avoiding `52–68.9 GiB` frozen-K/V OOMs) while packing only active tokens through the SwiGLU FFN (`52.6%` of 1-block latency under Spark-25%) delivered **`5.10×` FFN / `1.73×` E2E 1-block speedup at `20%` active** (`1.99×` E2E at `5%`, **`>= 1.25×` E2E up to `61.0%–61.5%` active** under Spark-25%, and up to `49.3%–51.7%` under Full Dense SDPA), **`4.43×` lower FFN transient VRAM** (`1,900.1 → 428.8 MiB`), `0.27–0.58 ms` gather+scatter overhead, exact **`0.0` outside-mask drift**, and **`0 B` CUDA leak** across `10` cycles!
       - **SM120 Blackwell `16D` Barnes-Wall $\Lambda_{16} \cap \text{E2M1}$ (`7.570 GB`, `2.77 it/s`), Co-Rotated `INT8` / `ConvRot` (`+8.6 dB` > FP8), Mechanistic Interpretability → All-Time-Record `Alpha v0.3` (`8.251 GB`) & Crystal-Preserving Multi-LoRA (`Tables 215–215c, 219-Probe, 219b, 219c, 219e, 219g & 219h`):**
         - **Full `50`-Block `16D` $\Lambda_{16} \cap \text{E2M1}$ (`7.570 GB`, `Table 215b`) & Co-Rotated `INT8` / `ConvRot` (`Table 215c`):** Scaling the `subblock_4x4` `4×4D` algebraic unpacker (`1.33–4.21 KB` pure L1 SRAM vs. `E_8`'s `1.05 MB` L2 LUT; naive 16-stage DP & per-16D `E4M3/16` honestly killed) across all `50` MiniMax-H3 blocks built a **`7.570 GB` crystal (`2.405` bulk bpw, `0.0` `E2M1` err, `2.767 it/s` W4A4 TC = `+9.4%–14.8%` over `E_8`)** that cured Arctic aerial tilt and beat `Alpha v0.2` on Macro Glass, Anime, Arctic `W4A16`, and all `3` Fantasy scenes. Meanwhile, on extreme outlier layers (`B38–B42`), **Co-Rotated `RHT-256 INT8`** and **Double-Hadamard `ConvRot INT8`** crushed EVERY `FP8` / `MXFP8` variant by **`+8.6 dB` (`7.2×` lower MSE, `37.1–37.3 dB` W8A8 / `39.9–40.0 dB` W8A16 vs. `28.5 dB` FP8)** at **`2.09×–2.42×` BF16 speed** (`torch._int_mm`), with `ConvRot` slashing `attn.out_proj` max-abs error **`-48%` to `-59%`**!
         - **Mechanistic Interpretability "4-Wings" Autopsy (`Tables 219-Probe & 219b`):** Measuring post-`RHT-256` FP4 activation error across disjoint ROIs (`Crane 9.470% / Mech 9.466% / Sky 9.467%`) **falsified differential FP4 activation outlier clipping to 3 sig figs**! Instead, a 3-rival mechanistic probe across all `2,800` heads & `50` blocks on BOTH `E_8` and $\Lambda_{16}$ crystals proved **unanimous `Rival B` (`High-σ Structural Topology Bifurcation`, `0.600`/`0.608`, peak FTLE at `s02`, `80%` spatial-x RoPE MSE)** + **`B48–B49` `Velocity Lens` `formed_then_erased` cliff (`29.6 → 5.36–8.99 dB`)**, and crowned **`Top-2%` Causal Heads (`56/2,800`, `AQI 36.6 / IoU 0.764 / HaloFW 23.40%`)** global champion — beating full top-4 blocks (`AQI 33.7`) at **`8.5×` less RAM**!
         - **All-Time-Record `Alpha v0.3` (`8.251 GB`, `27.7%` Smaller Than `11.42 GB NVFP4`, `Table 219c`):** Combining `192` $\Lambda_{16}$ linears + `8` `B48–B49` `RHT/ConvRot INT8` linears + `51` deduplicated `Top-2%` Causal Heads in `INT8` (`248/248` reload SHA-256, `17/17 -W error`, Parent Ritual `#6` Direct-Eyes `STRONG PROMOTE`) unlocks **3 live modes from ONE single `8.251 GB` `.safetensors` file**:
           1. **`W4A4+W8A8` Fast (`2.452 it/s` = `1.63×` BF16):** `0.7390` 4-OOD DINOv2 (**beats `Alpha v0.2 W4A16`** at **`2.06×` the speed**!), `AQI 34.39`, clean frontal white mecha + 2-winged cranes;
           2. **`Early-σ` Hybrid (`b >= 0.70`, `1.743 it/s` = `1.16×` BF16):** **Beats `11.42 GB NVFP4` on BOTH 4-OOD DINOv2 (`0.7622` vs. `0.7530`) AND CLIP (`0.8903` vs. `0.8858`)** with `-22%` lower `d2_abs`;
           3. **`W4A16+W8A16` HQ (`1.102 it/s`):** **All-time record `0.7725` 4-OOD DINOv2 (`+0.0195 > NVFP4`, `+0.0363 > Alpha v0.2`)** & `0.8897` CLIP (`AQI 34.51`, zero Arctic tilt)!
         - **Crystal-Preserving Multi-LoRA, `P04 GuardedSpark` (`1.75×–1.92×`), `T219af/ai` Fused SwiGLU+K-Concat (`2.04×`), `Table 234+236` `Alpha v0.5b` (`7/7` Win), `T237–239` & `Table 230` Real-35B MoLoRA (`Tables 219e–219ax, 230, 234–239`, `ComfyUI-MAINodes @ 5417f30+`):** Zero-requantization `(V_base | √α A, U_base | √α B)` concatenation preserves **`0.00000000` base crystal SHA-256 mutation** (`+298.2 MB`/Rank-32 LoRA, `1.3–3.7 ms` 200-linear hot-swap, `pad_rank = 96` **`0`-recapture CUDA Graph**, `exact_thin_qr` SVD re-pack retaining **`99.97%` energy**, `DopeRef` sparse `"diff"`, `0 B` SM120 `--lowvram` leak). Building directly on `Table 219m`'s `W4A16` error attribution (`W4` weights drive `99.6%` of `W4A8` MSE), **`Table 219f-r`** validated **`Alpha v0.4-Surgical` (`9.14 GB`, `33.1 s` zero-cal repack, `34` `INT8 ConvRot` layers)** head-to-head against live **`Stock-Core INT8 ConvRot` (`20.97 GB`)**: **`1.11×–1.17×` faster on `6/8/12 GB --lowvram` with `0 GB` swap thrash on `16 GB` host RAM** + **Council Save `#9` `Aud=W4A8` hook**. Next, **`P04 GuardedSpark`** (`comfy_kitchen.sol_attn` + dynamic Audio/Text Guard) delivered **`1.75×–1.92×` live ComfyUI E2E speedup (`60.5–66.6 s` vs `116.4 s`, `LogMelCos 0.906–0.917`)** with honest large-card parity (`1.00×` 25% / `1.07×` 15% vs INT8+GuardedSpark); **`Tables 219af/ai`** fused `RMSNorm+AdaLN` + `SwiGLU -> NVFP4` + `γ`-balanced `H_32` `K`-concat single-GEMM (`-2.69..-3.66 ms/blk`, `1.206×–1.233×` MLP, projecting **`2.01×–2.04×`** live E2E at `Δ SQNR <= +0.0038 dB`); and after `Alpha v0.5-AWR` honestly held `HOLD/MIXED` on the live audio floor, **`Table 234 + 236` (`Alpha v0.5b`)** isolated the exact **`blocks.5.attn.out_proj` silence-anchor root cause** and applied **`Text+Audio=W4A8` (`<0.8%` tokens)** to sweep **`7/7` wins at `1.001×–1.003×`**! Meanwhile, **Standing Rule `#9` & `Table 219t`** scrapped our slower standalone VAE (`1.37×–2.00×` behind Kijai stock `comfy_kitchen` VAE), **`Table 219x` (`PlatoRead` `5.11×` shrink, `cos=0.9974`) + `Table 219ac` (`S_dual_H` `r=+0.9962`, `AUROC=0.9900`, `49.2 ms`)** closed the spectral organ-audit loop, **`Tables 237/238/239`** delivered **`GO_FOR_T224` `P3`**, an honest **`CGRA` kill**, and **`Dual-Erank COP` (`0/41` sign flips)**, and **`Table 230` (`PROMOTE_SHARED_CORE_PLUS_ROUTED_MOLORA`, `6/6 -W error`)** validated Phase 2.3 MoLoRA + ETM DPO on **real `Qwen4-35B-A3B-NVFP4`**: a pooled **`7.04 MiB` Rank-16 QSA adapter** hit **`100.00%` (`59/59`, `100%` EFF / `100%` ASF, `Δlogp = +5.00`, `KL12 = 0.040`, `code2k KL = 0.031`)** on held-out unseen papers — proving constructive procedural alignment (`S_dual_H = 0.4546`, `87.3%` off-diag == `88.4%` diag) plus live 35B verification of **`T219ap H^{1/2}` COP (`-228.6×` KL vs. Sum)** & **`T219ac Dual-H` (`0.043 ms` hot-swap, `+25.4 pp` whitened routing)** *(honest caveat: open-ended generation **`T230b`** remains pending; full SM120 kernel mechanics in [M09 §4.6](M09_lowlevel_kernels_and_arch.md))*.

#### Track 9 Case Study: `Table 214g` — True-24fps `0.5×` Half-Time Silky Frame-Flow Cure *(Shipped Recipe)*

Achieving cinema-grade, true-24fps **`0.5×` half-time slow motion** on a `(1, 4, 4, 4, 4)` causal Video VAE DiT (`MiniMax-H3`, `1344×768`, `158f = 17×9+5`, `32 kHz` stereo) required a textbook **3-stage causal debugging arc** where every intermediate metric looked good on paper until direct-eyes 1:1 frame inspection exposed the deeper physical mechanism:

1. **Stage 1 — `Table 214` Step-2 v1/v2 (`6 Hz` Video VAE Staircase Catch):** A clean-room latent upscaler (`CleanroomPhasePullbackUpscaler`, `18.20 MiB`, exact `hold == 1` identity `0.00000000`) slashed latent MSE `-55.7% / -56.0%`, yet direct-eyes inspection of decoded frames caught a blinding **`6 Hz` 4-frame VAE staircase strobe (`4f_staircase = 2.3700×` FAIL** vs. `1.1600×` GT) whenever stretched latents were decoded directly through the Video VAE without DiT refinement.
2. **Stage 2 — `Table 214e` (2-Stage DeRoPE + `TrueClock YaRN` Strobe Cure → On-Twos Burst-Jam Catch):** Adding Stage-2 DeRoPE DiT polish (`b0..24, k2..5, inject=0.48`, `12/25` steps) crushed `4f_staircase` to **`1.0792×` PASS** (`17f_seam = 0.9566×`, `mean_flow = 1.591 px`, `0.48×` speed), **yet** direct contact-strip inspection caught a **`9.15×` `p90/p50` burst-jam** (`2` frozen frames) amplified from the anime source's native on-twos animation (`mod2 = 5.09×`).
3. **Stage 3 — `Table 214f` (True-24fps Live-Action + `2×` Double-Time `D2` Mirror → Latent Pullback Valley Diagnosis):** Switching Stage-1 to true-24fps 35mm live-action (`73f`, `mod2 = 1.03×`, `p90/p50 = 1.70×`, `Flow Jerk = 0.098`, `C_4 = 0.0522`, `3.830 px`) cut `p90/p50` **`4.26×`** (`9.15× → 2.15×`) and proved that **`2×` Double-Time requires the 2-stage mirror `D2`** (`158f → 73f` smooth decimation + Stock Video VAE encode + Stage-2 DeRoPE `b0..41, k1..5, inject=0.28` → **real `1.893×` double-time speed** `4.002 px` vs. `2.114 px` matched `1×` source, `p90/p50 = 1.83×`, `mod2 = 1.01×`, `Flow Jerk = 0.189`, `0` frozen; whereas 1-stage `D1` direct YaRN failed at `0.852×` slower!). Crucially, `T214f` exposed why ALL three `0.5×` arms (`H1/H2/H3`) still failed strict smoothness: **`21–25` periodic dead-motion valleys (`< 0.15 px`, `min_flow_px = 0.018–0.030 px`)**, **`0.727–1.096` Flow Jerk**, and **`C_4 = 0.5213–0.8562`** locked onto the exact same token-crystal positions — all inherited from latent-space pullback!

##### The `Table 214g` Complete Cure (Mathematical & Pipeline Recipe — 100% Apache-2.0)

Replacing latent-space pullback with the exact pixel-space mirror of `D2` eradicated **100% of dead-motion valleys (`21–25 → 0`)**, then used Stage-2 DeRoPE DiT polish to heal optical-flow occlusion ghosting into razor-sharp 35mm cinema:

1. **Uniform-$\Delta u$ Fractional Timestamps (`73f → 158f`):** Synthesize exact `158f = 17×9+5` (`T = 47, A = 263, 6.5833 s @ 24 fps`, `1344×768`) from `73f = 17×4+5` at exact constant step:
   $$u(t) = t \cdot \frac{72}{157}, \quad t \in \{0, \dots, 157\} \quad (\Delta u = 0.45859873\text{, zero integer beat!})$$
2. **Bidirectional Occlusion-Aware DIS Pixel-Space Optical-Flow Pre-Warp (CPU, `OMP_NUM_THREADS=8`, `78.0 s`):**
   - For each source interval $(i, i+1)$, compute bidirectional full-resolution (`1344×768`) optical flow $F_{i \to i+1}, F_{i+1 \to i}$ using OpenCV `DISOpticalFlow` (`PRESET_MEDIUM`, `finest_scale = 0`, `variational_iters = 5`).
   - Compute Brox/Sundaram forward-backward consistency visibility masks $\text{vis}_0, \text{vis}_1 \in [0, 1]$ (`mean_vis0 = 0.7859`, `mean_vis1 = 0.7864`, out-of-bounds masked to `0.0`).
   - Forward-splat both flows to intermediate time $u(t) = i + \alpha$ with **foreground-priority Z-weighting** $w_Z = (\text{vis} + 0.05)\exp(0.15 \cdot \min(\|F\|, 35))$ (so fast-moving katana/dancer beats occluded background at splat collisions), falling back smoothly to SuperSloMo Eulerian intermediate flow in disoccluded holes.
   - Backward-warp $I_i, I_{i+1}$ with cubic `cv2.remap` and blend via occlusion-aware weights $w_0 = \frac{(1-\alpha)\,\text{vis}_{0,t}}{(1-\alpha)\,\text{vis}_{0,t} + \alpha\,\text{vis}_{1,t} + \epsilon}$ → **`Flow Jerk = 0.055`, `0` valleys, `0` frozen, `C_4 = 0.1753`, `4f = 0.9975×`, `17f = 0.9988×`**.
3. **Stock Kijai Video VAE Encode + `H3AudioSmear` (`< 5 GiB` Host RSS):** Stream `158f` `uint8` frames directly to GPU `float32` (avoiding `2 GiB` CPU `float32` spikes; host `MemAvailable >= 16.0 GiB`), encode via Stock Kijai `comfy_kitchen` INT8-ConvRot Video VAE (`12.31 s`, `8.08 GiB` peak VRAM, `144` quantized linears, `ck_int8_attention = True`), and phase-vocode the `32 kHz` stereo audio via `H3AudioSmear` + `VAEEncodeAudio` (`A = 263`).
4. **Why `G0` (Pixel-Flow + VAE Only) Still Fails Visually — and Why Stage-2 DeRoPE DiT Polish Heals It:** `G0` (zero DiT) passes all `8/8` numerical gates (`Flow Jerk = 0.055`, `C_4 = 0.2028`), **yet 1:1 PNG contact-strip inspection (`f=34..41`, `f=69..76`) reveals classic optical-flow occlusion ghosting** (double sword blade on `f=34..36`, ghosted red sash/arm on `f=36`, ghosted head/ribbon during spin on `f=39..41`). Running **Stage-2 DeRoPE DiT polish** (`Stock-Core INT8 ConvRot` + `P04 GuardedSpark 25%`, `TrueClock YaRN`, `~7.9–8.1 s/step`, `26.61 GiB` peak VRAM) erases 100% of optical-flow occlusion ghosting into razor-sharp 35mm cinema while keeping motion silky-smooth (`min_flow_px = 0.87–1.00 px`, a **`49×`** jump over `T214f`'s `0.018–0.030 px`!).

##### Side-by-Side `Table 214g` Scorecard (`Stage-1 1×` vs. `T214f H1/H2/H3` vs. `T214g G0/G1/G2/G3`)

| Arm / Method | Frames | `4f_staircase` (`<= 1.25×`) | `17f_seam` (`<= 1.25×`) | `p90/p50` (`<= 2.5×`) | `mod2` (`<= 1.35×`) | Flow Jerk (`<= 0.25`) | Mean Flow (`px`) & Speed | `VAE-Rhythm C_4` (`<= 0.35`) | Dead Valleys (`<0.15px`) | Frozen (`== 0`) | `32 kHz` Audio (RMS / Peak / Clip) | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref: Stage-1 Live-Action `1×`* | `73f` | `1.0096×` | `1.0009×` | `1.70×` | `1.03×` | `0.098` | `3.830` (`1.000×`) | `0.0522` | `0` | `0` | `-13.97 / -0.98 dBFS / 0.0` | Ref |
| *Ref: `T214f` `H1` (`b0..24, k2..5, inj=0.48`)* | `158f` | `0.9044×` | `1.1235×` | `2.15×` | `1.29×` | `0.727` | `1.787` (`0.467×`) | `0.8562` | `21` | `2` | `-14.26 / -0.00 dBFS / 2e-6` | FAIL |
| *Ref: `T214f` `H2` (`b0..49, k1..5, inj=0.36`)* | `158f` | `0.9173×` | `1.2548×` | `3.42×` | `1.13×` | `1.096` | `1.206` (`0.315×`) | `0.5213` | `25` | `0` | `-14.89 / -0.00 dBFS / 2e-6` | FAIL |
| *Ref: `T214f` `H3` (`b0..41, k1..5, inj=0.52`)* | `158f` | `0.9774×` | `1.0852×` | `2.35×` | `1.17×` | `0.751` | `1.976` (`0.516×`) | `0.8234` | `24` | `3` | `-13.99 / -0.76 dBFS / 0.0` | FAIL |
| **CPU Pixel-Flow Pre-Warp (`Δu=0.4586`)** | `158f` | `0.9975×` | `0.9988×` | `1.81×` | `1.00×` | `0.055` | `1.752` (`0.457×`) | `0.1753` | `0` | `0` | — | Pre-warp |
| **`G0` Stock Video VAE Round-Trip (Zero DiT)** | `158f` | `1.0207×` | `1.0109×` | `1.80×` | `1.00×` | `0.055` | `1.743` (`0.455×`) | `0.2028` | `0` | `0` | `-15.58 / -0.00 dBFS / 2.4e-5` | PASS (ghosts) |
| **`G1` `D2`-Mirror Light (`b0..41, k1..5, inj=0.28`, `7/25`)** | `158f` | `1.0308×` | `1.0243×` | `1.60×` | `1.01×` | `0.083` | `1.831` (`0.478×`) | `0.4184` | `0` | `0` | `-15.63 / -0.89 dBFS / 0.0` | 7/8 (`C_4`) |
| **`G2` Medium Polish (`b0..41, k1..5, inj=0.38`, `10/25`) ★** | **`158f`** | **`1.0256×`** | **`1.0285×`** | **`1.60×`** | **`1.00×`** | **`0.087`** | **`1.867` (`0.488×`)** | **`0.3465`** | **`0`** | **`0`** | **`-15.44 / -1.68 dBFS / 0.0`** | **PASS (8/8) ★** |
| **`G3` Full-Band RoPE (`b0..49, k0..5, inj=0.38`, `10/25`)** | **`158f`** | **`0.9649×`** | **`1.0021×`** | **`1.62×`** | **`1.00×`** | **`0.124`** | **`1.811` (`0.473×`)** | **`0.2993`** | **`0`** | **`0`** | **`-15.56 / -2.12 dBFS / 0.0`** | **PASS (8/8)** |

- **Winning Shipped Recipes:**
  - **`G2` ★ Winner (`8/8` Gates, `79.1 s` DiT + `9.0 s` VAE):** `Flow Jerk = 0.0870` (**`8.4×` smoother than `T214f H1`** and smoother than native `1×` `0.098`!), `0` dead valleys, `0` frozen, `p90/p50 = 1.60×`, `mod2 = 1.00×`, `4f = 1.0256×`, `17f = 1.0285×`, `C_4 = 0.3465`, `0.488×` exact half-time speed, uniform L1 progression across 4f boundaries (`0.0303–0.0341` on `f34..41`, `0.0349–0.0432` on `f69..76`), clean `32 kHz` stereo (`0.0` clip), and zero optical-flow ghosting.
  - **`G3` Full-Band RoPE (`8/8` Gates, Lowest `C_4`, `79.0 s` DiT + `11.3 s` VAE):** Lowest DiT **`VAE-Rhythm C_4 = 0.2993`** and **`17f_seam = 1.0021×`** (`4f = 0.9649×`, `Flow Jerk = 0.1243`, `0.473×` speed, `0` valleys, `0` frozen, `0.0` clip).
- **Multimodal Video & Audio Audit Methodology (Why Numbers Alone Are Never Enough):** Inspecting `.mp4` files with a ~1 fps video reader hides `6 Hz` VAE strobes and frame-adjacent occlusion ghosts. Every video claim in this course MUST be verified by (1) extracting **1:1 native-pixel tiled PNG contact strips** stamped with exact `f=<idx> / t=<sec>s | L1` across `>= 8` consecutive frames spanning two 4-frame `(1, 4, 4, 4, 4)` Video VAE token boundaries (e.g. `f=34..41`, `f=60..67`, `f=69..76`), paired with quantitative `4f_staircase_ratio <= 1.25×` and `17f_seam_ratio`, AND (2) inspecting the **separate extracted `32 kHz` `.wav` audio** alongside RMS / peak / clipping / silence telemetry (see also [M00](M00_measurement_hygiene.md)).

---

### Master Capstone Synthesis Matrix

| Track | Math Discipline | Broken Seam Addressed | Unifying Laws | Live KVDeck Code Seam | Verified Status (Dec 20, 2026) |
|---|---|---|---|---|---|
| **1** | Information Geometry (Fisher-Rao) | `X3` Euclidean Ridge `3.1%` EM vs. `X4` `96.9%` EM | L1, L2, L5 | `x3/x4/x6` `CacheBridge` projectors | **`X6` `4.98s` `PARTIAL_WIN`** (`49.0%` NF / `93.8%` Port @ `4k`; warm-start for `X4` `96.9%`) |
| **2** | RMT & Free Probability | `K=16/32` GDN noise bulk under Löwdin $G^{-1/2}$ | L1, L2 | `kvlink/arch/base.py`, `auto_router.py` | **GD `KILL`** ($\alpha=1.16\text{–}1.31$, zero MP bulk); **Raw Löwdin `K=16` PASS** + **Wave 8 `40/40×2` Census `60/80` (`75.00%`)** + Adaptive-`K` Guard |
| **3** | Sheaf Theory ($H^1$ Cohomology) | Cross-file / multi-agent breaks invisible to single-file `ast_hash` | L1, L3, L5 | `agent_gateway.py::scan_cross_brick_dependencies` | **Symbolic AST Scanner `PARTIAL`/`LIVE`** (`45.2 ms`, `1,005` refs, `+12.5pp` synthesis) |
| **4** | Determinantal Point Processes | Greedy top-$k$ cluster collapse + Löwdin ill-conditioning | L1, L2 | `hippocampal_index.py::select_bricks_dpp_gated` | **Ungated `β∈{0.3,0.5}` `KILL` (`-12.5pp`)**; **Gated `λ_min<0.12` LIVE** (`12/12` Easy, `-57.2%` tok on `15/16` docs) |
| **5** | `Edit/Tree-JEPA` & Null-Space/Symplectic | Latent edit planning, `50M`-tok routing, `.kvcore` forgetting | L1, L2, L4, L5 | `memory_core.py`, `hippocampal_index.py` | Open Capstone Frontier |
| **6** | Hardware Roofline Physics (`SM120` GreenCtx, Epitaxial Crystals, `PRO-KV`, Attention/Reality Gates) | Dual-slot AR+DiT TDP wall; cold `.kvb` hydration; Blackwell DiT crystals, `10.1 s/step` attention wall, SM120 ArXiv reality gates & `30B–35B` bridge training | L1, L4 | `slot_broker.py`, `prokv_e8p_triton.py`, `brick_mount_guard.py`, `ComfyUI-MAINodes` (`5417f30+`) | **Arc 1 CLOSED + `T232/232b/242a-v2` & `T234–239`:** Real SM120 `@triton.jit` **`PRO-KV` + `E8P-18b A3_folded`** (`4.20×` Igor zero-trig NoPE `103–127 µs`, `3.49×` Qwen4 `25%`-Partial-RoPE, `48`-bit Pure-FP32 Dekker FMA dodging 5090 `1:64` FP64 stall, `12.0×` key MSE cut, `+7.16 dB` SQNR, `KVLink @ 2de837d`); **`T234+236` `Alpha v0.5b`** (`blocks.5.attn.out_proj` + `Text+Audio=W4A8` `<0.8%` tokens `7/7` win at `1.001×–1.003×`); **`T237/238/239`** (`GO_FOR_T224` `P3`, `CGRA` kill, `Dual-Erank COP` `0/41` flips); **`T219ao–ax`** SM120 falsifiers (`COP-Unlearning` `284.88×`, `TreeWY` `0.0` leak, SM120 `cc=12.0` NO `tcgen05` TMEM + `R_ws`); **`P04 GuardedSpark` (`1.75×–1.92×` E2E)**; `Igor-Ear Turbo 63.2×` & `FastNativeQwen4NVFP4 54.04×` |
| **7** | Pie-Preserving Softmax Algebra & Dead-Zone Control | `K>=8` anchor dilution (`W3`/`W3b`), GDN smearing (`X7`), cross-modal surprise perturbation (`B8`) | L1, L2, L3, L5 | `kvlink/keystone_kvb.py`, `kvlink/voe_controller.py` | **LIVE** (`W3` `24/24`, `W3b` `0%→80%/70%`, `X7` `100%` QSA vs `0%` GDN / `3.24×` NLL, `B8` exact `α==0.0` dead-zone; `roycho87/geiru_context_suite` lineage) |
| **8** | Two-Stage Multi-Hop, Focused WS, Tombstone Dynamics & Routed MoLoRA (`2M–10M`) | Chained multi-file recall, live edits, SWE coding up to `9.56×` past `1M` native, exact lineage-cascade tombstones & real-35B procedural MoLoRA | L1, L3, L4 | `hippocampal_index.py`, `memory_core.py`, `crosscheck.py` | **LIVE + `T230` & `T239` PROMOTE:** Triple-Crown `A12c-v3` `52/72 = 98.11%` Oracle; `A12d-5M` `17/18` + `0.867 ms` edit; 3-Seed `10M` `A12g` `12/36 = 109.09%` Oracle; `T219ad/ae` Tombstone Power Law (`AUROC=1.0000` `10/10`); **`T230` Real `Qwen4-35B-NVFP4` MoLoRA (`7.04 MiB` `100.00%` `59/59`, `T219ap` `-228.6×` KL, `0.043 ms` hot-swap; `T230b` pending) + `T239` `Dual-Erank COP` (`0/41` sign flips)** |
| **9** | Video SceneBank, `RetconShear` *(B10)*, `SurgicalRetake` v4, Nonlinear Pullback `PlatoKey-VL v4`, `YaRN-in-Time`, `Table 214g` Flow Cure & `ComfyUI-MAINodes` | Multi-room amnesia, ghost respawn, pose freeze, surgical retake, `-17.45 GiB` TE elimination, Step-4 holonomy, `0.5×` half-time flow cure, active-token FFN packing & single-owner brick dials | L1, L2, L3, L5 | `ComfyUI-MAINodes` (`8b45b20`) | **LIVE · ARC 2 CLOSED + `8b45b20`:** **`Table 214g` `0.5×` Half-Time Silky Flow Cure (`G2` `8/8` winner `Flow Jerk = 0.0870` `8.4×↓`, `0` valleys, `0.488×`; `G3` `C_4 = 0.2993`)**; **`T242c` live `1.54×` `56f` `720p` smoke + `T242b-v3` (`8b45b20` `4/4` SM120 PASS `0 B` leak, packed-3D fix, WeakRef `0/20`, `H3ProKvE8p` `0.796 GiB`)**; **`T246` `PROMOTE` Phase-2 FFN Packing (`5.10×` FFN / `1.73×` E2E @ `20%`, `4.43×↓` VRAM, `0.0` outside drift)**; `PlatoKey-VL v4` `84.59 MB` $g_c$ `p=0.0008`; `N=100` Dual-Gate `0.9344`; 3-Brain $F_\triangle$ `0.8765`; `T234+236` `Alpha v0.5b` (`7/7` win); `T232b` 3D-RoPE LUT (`3.73×`/`6.74×`) |

---

## Beat 2 — Interactive Permutation Notebook (`M08_frontier_math_capstones.ipynb`)

Open and execute [M08_frontier_math_capstones.ipynb](../notebooks/M08_frontier_math_capstones.ipynb) to run **three live, falsifiable mathematical micro-probes** with systematic parameter sweeps:

1. **Probe 1 — Greedy Top-$k$ vs. DPP $\det(L_S)$ Diversity Selection:** On a clustered synthetic brick corpus (4 redundant bricks on Topic A + 2 orthogonal bricks on Topics B & C), sweep $k \in \{2, 3, 4\}$ and temperature $\beta \in \{0.5, 1.5, 3.0, 6.0\}$. Watch greedy top-$k$ collapse onto Topic A (`1/3` coverage) while Cholesky-DPP captures **all 3/3 topics** and lifts $\log\det(G_S)$ volume and $\lambda_{\min}(G_S)$!
2. **Probe 2 — Gavish-Donoho Optimal Singular-Value Shrinkage on $K \in \{4, 8, 16\}$ Noisy GDN States:** Permute noise level $\sigma$ and $K$, comparing `decay_blend` vs. raw Löwdin `sym_norm` vs. **Gavish-Donoho Denoised + Löwdin `sym_norm`** vs. an adversarial **Random-Mask Placebo**. Watch Marchenko-Pastur bulk stripping rescue `K=16` planted-fact recall SNR!
3. **Probe 3 — Toy Sheaf $H^1$ Restriction Mismatch Detector:** Build a 3-brick dependency cycle (`schema.py – router.py – handler.py`) with explicit coboundary matrix $B = \delta^0$ and Sheaf Laplacian $L_{\mathcal{F}} = B^\top B$. Verify exact `0.000000` energy on both consistent workspaces **and** large private cosmetic refactors (solving the `VoE-CoW` trap!), vs. sharp positive obstruction + exact broken-edge localization on silent cross-file bugs and cyclic $H^1$ holonomy contradictions!

> **Compute Scale Toggle (`Cell 1`):** Flip `SCALE` (or set `KVDECK_COURSE_SCALE`) between:
> - `"cpu_fast"` *(default CI)* — `<5s` on CPU, **zero `torch` import verified**.
> - `"cpu_deep"` — larger dimensions and denser parameter sweeps (`~1–2 min` CPU).
> - `"cuda_chonk"` — lazy-imports PyTorch CUDA only inside that branch to scale DPP matrices, `K=16/32` `128×128` Gavish-Donoho SVD, and large Sheaf Laplacians on GPU!

---

## Beat 3 — Go Deeper & Curated Reading Map

If one of these five tracks clicks with you, skip pop-math blog posts and go straight to the foundational primary sources below:

### 1. Information Geometry & Second-Order Curvature
- **Shun-ichi Amari**, *Information Geometry and Its Applications* (Springer, 2016) — the canonical textbook on the Fisher-Rao metric, natural gradients, and dually flat manifolds.
- **James Martens & Roger Grosse**, *"Optimizing Neural Networks with Kronecker-Factored Approximate Curvature (K-FAC)"* (ICML 2015) — practical block-diagonal Fisher approximation directly adaptable to KV linear bridges.
- **James Martens**, *"New Insights and Perspectives on the Natural Gradient Method"* (JMLR 2020) — clears up common misconceptions between Fisher, Generalized Gauss-Newton, and empirical Fisher.

### 2. Random Matrix Theory & Free Probability
- **Matan Gavish & David L. Donoho**, *"The Optimal Hard Threshold for Singular Values is $4/\sqrt{3}$"* (IEEE Trans. Information Theory, 2014) and *"Optimal Shrinkage of Singular Values"* (IEEE Trans. Information Theory, 2017) — exact derivations of $\omega(\beta)$ and $\eta_F^*(y; \beta)$ used in Probe 2.
- **Vladimir A. Marchenko & Leonid A. Pastur**, *"Distribution of Eigenvalues for Some Sets of Random Matrices"* (Mat. Sb., 1967) — the bulk edge law.
- **Jinho Baik, Gérard Ben Arous & Sandrine Péché**, *"Phase Transition of the Largest Eigenvalue for Nonnull Complex Sample Covariance Matrices"* (Annals of Probability, 2005) — why signal spikes above the bulk get pushed outward (the BBP transition).
- **James A. Mingo & Roland Speicher**, *Free Probability and Random Matrices* (Fields Institute Monographs, Springer, 2017) — free additive convolution ($\boxplus$) for sums of independent high-dimensional matrices.

### 3. Cellular Sheaf Theory & Graph Cohomology
- **Jakob Hansen & Robert Ghrist**, *"Toward a Spectral Theory of Cellular Sheaves"* (Journal of Applied and Computational Topology, 2019) — crystal-clear linear-algebraic introduction to $\delta^0$, $L_{\mathcal{F}}$, and opinion/consensus dynamics on graphs.
- **Cristian Bodnar, Francesco Di Giovanni, Benjamin Chamberlain, Pietro Liò & Michael Bronstein**, *"Neural Sheaf Diffusion: A Topological Perspective on Heterophily and Oversmoothing in GNNs"* (NeurIPS 2022) — learning restriction maps end-to-end when graph neighbors disagree.
- **Michael Robinson**, *Topological Signal Processing* (Springer, 2014) — practical engineering applications of sheaves to sensor fusion and consistency verification.

### 4. Determinantal Point Processes & Submodular Diversity
- **Alex Kulesza & Ben Taskar**, *"Determinantal Point Processes for Machine Learning"* (Foundations and Trends in Machine Learning, 2012) — the single best self-contained monograph on $L$-ensembles, quality-vs-diversity decomposition, and geometry.
- **Laming Chen, Guoxin Zhang & Eric Zhou**, *"Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity"* (NeurIPS 2018) — the exact $O(k^2 N)$ incremental Cholesky algorithm implemented in Probe 1.

### 5. JEPA World Models, Isotropy & Continual Geometry
- **Yann LeCun**, *"A Path Towards Autonomous Machine Intelligence"* (2022) & **Randall Balestriero & Yann LeCun**, *LeJEPA / SIGReg* — non-contrastive latent prediction stabilized by isotropic Gaussian regularization.
- **Gobinda Saha, Isha Garg & Kaushik Roy**, *"Gradient Projection Memory for Continual Learning (GPM)"* (ICLR 2021) & **Guanxiong Zeng et al.**, *"Continual Learning of Context-Dependent Processing in Neural Networks (OWM)"* (Nature Machine Intelligence, 2019) — orthogonal null-space projection for zero-forgetting weight updates.
- **Ernst Hairer, Christian Lubich & Gerhard Wanner**, *Geometric Numerical Integration: Structure-Preserving Algorithms for Ordinary Differential Equations* (Springer, 2006) — why symplectic integrators conserve phase-space volume across long trajectories where dissipative schemes collapse.

---

### Mini-16-Mode Self-Check (3 Questions)

Before starting a capstone PR or GPU run, pressure-test your intuition across three scientific modes:

1. **Counterfactual Mode (Track 2 — Gavish-Donoho):**  
   *Suppose you run Gavish-Donoho shrinkage on real `Qwen4-35B-A3B` GDN states and discover that `K=16` recall jumps `+8pp`, **even when** you keep `decay_blend` instead of Löwdin `sym_norm`. What does that counterfactual tell you about the dominant bottleneck — and what single follow-up ablation separates "denoising per brick" from "cross-brick orthogonalization"?*

2. **Adversarial / Broken Near-Match Mode (Track 3 — `Sheaf-CoW`):**  
   *Design a concrete 2-file Python edit pair where `b0` (`pricing.py`) and `b1` (`checkout.py`) share an untouched function signature `def compute_total(cents: int) -> int`, yet `b0` silently switches its semantic convention from tax-exclusive to tax-inclusive. Why would a purely symbolic AST-interface sheaf output $E_{\mathcal{F}} = 0.0$ on this broken near-match — and which KVDeck seam from `M05` catches it?*

3. **Inversion Mode — How Could This Fake Success? (Track 1 — Fisher Ridge & Track 4 — DPP):**  
   *Give one way a benchmark for **Fisher-Weighted Ridge** (Track 1) could look like a `+60pp` win while actually failing in deployment, and one way a **DPP router** (Track 4) could inflate its `log det(G_S)` and topic-coverage metrics while actually **hurting** downstream QA accuracy.*
