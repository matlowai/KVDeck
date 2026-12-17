# Appendix A — Math Primer for KVDeck & Composable Memory

> **Purpose:** A tight, ML-engineer-friendly reference for the 7 linear-algebra, geometry, and statistics tools used across **KVDeck / KVLink** (`M00`–`M08`). Every concept comes with physical intuition, the minimal exact equation, a ~10-line pure-NumPy snippet, and the exact module where it pays rent.
>
> **Unifying Law Connection:** Every tool below enforces either **L1 (Honest Measurement)** or **L2 (Curved Geometry > Flat Euclidean)** from [COURSE_BLUEPRINT.md](COURSE_BLUEPRINT.md).

---

## Quick Reference Map

| Tool | Core Symbol / Formula | Where It Appears in the Course |
|---|---|---|
| **1. Frobenius Inner Product & Norm** | $\langle A, B \rangle_F = \mathrm{tr}(A^T B),\; \|A\|_F = \sqrt{\langle A, A\rangle_F}$ | `M01` (GDN state size), `M02` (`norm_preserve` fixing $\sqrt{K}$ blowup) |
| **2. $K \times K$ Gram Matrix** | $G_{ij} = \langle \Delta S_i, \Delta S_j \rangle_F,\; C_{ij} = \langle \widehat{\Delta S}_i, \widehat{\Delta S}_j \rangle_F$ | `M02` (reducing `[H, D_k, D_v]` orthogonalization to $K \times K$), `M08` (DPP) |
| **3. Löwdin Symmetric Orthogonalization** | $C^{+/2} = V \Lambda^{+/2} V^T,\; w = C^{+/2} n$ | `M02` (`jepa_gdn_ortho_sym_norm`, `0.62–1.38 ms` CUDA, $K!$ order-invariant) |
| **4. Effective Rank (`erank`)** | $\mathrm{erank}(X) = \exp\!\left(-\sum_i p_i \ln p_i\right),\; p_i = \sigma_i / \sum_j \sigma_j$ | `M05` (diagnosing `IDX_K` `19.3%` collapse → `4.12×` `SIGReg` lift) |
| **5. Cosine Collapse** | $\overline{\cos} = \frac{1}{N(N-1)}\sum_{i \neq j} \hat{x}_i^T \hat{x}_j$ | `M05` (Qwen4 NoPE `IDX_K` `+0.7697` → `0.014`, `54.2×` drop) |
| **6. Exact McNemar & Task-Cluster Bootstrap** | $p = \min\!\left(1, 2\sum_{i=0}^{\min(b,c)}\binom{b+c}{i}2^{-(b+c)}\right)$ | `M00` (foundation), `M03`–`M07` (every paired claim) |
| **7. Forward-KL vs. Euclidean MSE Geometry** | $D_{\mathrm{KL}}(p \| q) = \sum_v p(v)\ln\frac{p(v)}{q(v)}$ vs. $\|\hat{K}-K\|_F^2$ | `M06` (`Exp X3` Ridge `3.1%` EM vs. `Exp X4` KL `96.9%` EM), `M08` (Fisher Ridge) |

---

## 1. Frobenius Inner Product & Norm

**Intuition:** A Gated DeltaNet (GDN) recurrent head stores a 2D associative matrix $S \in \mathbb{R}^{d_k \times d_v}$ (e.g. $128 \times 128 = 16{,}384$ floats). When we compare or orthogonalize brick updates $\Delta S_i = S_i - S_{\text{warm}}$, we treat each matrix as a vector in $\mathbb{R}^{d_k d_v}$ equipped with the standard dot product:

$$\langle A, B \rangle_F = \mathrm{tr}(A^T B) = \sum_{r,c} A_{rc} B_{rc}, \qquad \|A\|_F = \sqrt{\langle A, A \rangle_F}.$$

**Why it matters in KVDeck:** Adding $K$ roughly orthogonal brick deltas directly grows the state norm as $\left\|\sum_{i=1}^K \Delta S_i\right\|_F \approx \sqrt{K}\,\overline{\|\Delta S\|_F}$. Downstream GDN projections expect single-brick magnitude, so `compose_recurrent_tensors()` in [kvlink/arch/base.py](../../kvlink/arch/base.py#L470-L482) explicitly rescales the composed delta back to the per-head mean norm $\frac{1}{K}\sum_i \|\Delta S_i\|_F$ (`normR = 1.0`).

```python
import numpy as np

rng = np.random.default_rng(42)
deltas = rng.standard_normal((4, 128, 128))              # K=4 bricks, 128x128 per head
frob_inner = float(np.sum(deltas[0] * deltas[1]))        # <Delta_0, Delta_1>_F
norms = np.linalg.norm(deltas.reshape(4, -1), axis=-1)   # ||Delta_i||_F per brick
naive_sum = deltas.sum(axis=0)
target_norm = norms.mean()                               # mean single-brick norm
norm_matched = naive_sum * (target_norm / np.linalg.norm(naive_sum))
print(f"Naive sum norm={np.linalg.norm(naive_sum):.1f} (~sqrt(4)x) -> matched={np.linalg.norm(norm_matched):.1f}")
```

---

## 2. $K \times K$ Gram Matrices

**Intuition:** Suppose you have $K = 8$ brick updates $\Delta S_1, \dots, \Delta S_K \in \mathbb{R}^D$ where $D = d_k d_v = 16{,}384$. Computing an SVD directly on a $D \times D$ matrix is wasteful ($O(D^3)$). All pairwise geometry between $K$ bricks lives inside a tiny **$K \times K$ symmetric positive semi-definite (PSD) Gram matrix**:

$$G_{ij} = \langle \Delta S_i, \Delta S_j \rangle_F, \qquad C_{ij} = \left\langle \widehat{\Delta S}_i, \widehat{\Delta S}_j \right\rangle_F = \frac{G_{ij}}{\|\Delta S_i\|_F \|\Delta S_j\|_F}.$$

Here $C$ is the **cosine Gram matrix** ($C_{ii} = 1$, $C_{ij} \in [-1, 1]$ for $i \neq j$). In [kvlink/arch/base.py](../../kvlink/arch/base.py#L232-L378), `measure_gdn_interference()` reads the mean off-diagonal entry $\overline{C}_{ij}$ (default overlap threshold `0.55`) as a zero-forward-pass diagnostic separating orthogonal subsystem bricks from competing/overlapping bricks.

```python
import numpy as np

rng = np.random.default_rng(7)
K, D = 8, 16384
X = rng.standard_normal((K, D))                          # [K, D] flattened per-head deltas
X_hat = X / np.linalg.norm(X, axis=-1, keepdims=True)    # unit-norm rows
C = X_hat @ X_hat.T                                      # tiny [8, 8] cosine Gram matrix!
off_diag = C[~np.eye(K, dtype=bool)]
print(f"Gram shape={C.shape}, mean off-diag cos={off_diag.mean():.4f}, max={off_diag.max():.4f}")
```

---

## 3. Löwdin Symmetric Orthogonalization ($C^{+/2}$)

**Intuition:** Sequential Gram-Schmidt (`jepa_gdn_ortho_norm`) depends on brick order: brick 1 keeps 100% of its direction while brick $K$ only keeps whatever residual survives projections onto bricks $1 \dots K-1$. **Löwdin symmetric orthogonalization** (`jepa_gdn_ortho_sym_norm`) finds the **unique nearest orthogonal set** (in Frobenius norm) that treats all $K$ bricks symmetrically — exact invariance under all $K!$ brick permutations!

Given normalized deltas $\widehat{\Delta S} \in \mathbb{R}^{K \times D}$, per-brick norms $n_i = \|\Delta S_i\|_F$, and cosine Gram matrix $C = \widehat{\Delta S}\,\widehat{\Delta S}^T = V \Lambda V^T$:

$$C^{+/2} = V \,\mathrm{diag}\!\left(\lambda_k^{-1/2} \mathbf{1}[\lambda_k > \epsilon]\right) V^T, \qquad w = C^{+/2} n \in \mathbb{R}^K, \qquad \Delta S_{\text{sym}} = \sum_{i=1}^K w_i \widehat{\Delta S}_i.$$

Notice the systems miracle (implemented in [kvlink/arch/base.py](../../kvlink/arch/base.py#L197-L230) and fused into a `0.62–1.38 ms` SM120 CUDA kernel in `M02`): you never materialize orthogonalized $D$-dimensional matrices! Everything collapses to $K$ scalar weights $w = C^{+/2} n$. Duplicate bricks create a zero eigenvalue $\lambda_k = 0$ that `eig_tol` cleanly zeros out instead of double-counting.

```python
import numpy as np

def lowdin_sym_sum(deltas: np.ndarray, eig_tol: float = 1e-6) -> np.ndarray:
    norms = np.linalg.norm(deltas, axis=-1, keepdims=True)      # [K, 1]
    d_hat = np.where(norms > eig_tol, deltas / np.maximum(norms, eig_tol), 0.0)
    C = 0.5 * (d_hat @ d_hat.T + (d_hat @ d_hat.T).T)           # [K, K]
    eigvals, eigvecs = np.linalg.eigh(C)                        # symmetric eigendecomp
    inv_sqrt = np.where(eigvals > eig_tol, eigvals ** -0.5, 0.0)
    C_inv_sqrt = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T      # C^{+/2}
    w = C_inv_sqrt @ norms                                      # [K, 1] scalar weights!
    return (w.T @ d_hat).squeeze(0)                             # [D]

rng = np.random.default_rng(0)
D_mat = rng.standard_normal((4, 256)) + 0.6 * rng.standard_normal((1, 256))
perm = [2, 0, 3, 1]
diff = np.linalg.norm(lowdin_sym_sum(D_mat) - lowdin_sym_sum(D_mat[perm]))
print(f"Permutation drift across brick reorder = {diff:.2e}")   # ~1e-14 (exact invariance)
```

---

## 4. Effective Rank (`erank`)

**Intuition:** A set of $N$ embeddings in $\mathbb{R}^D$ can have full mathematical rank $D$ while still collapsing 95% of its variance into 3 dimensions. **Effective rank** (Roy & Vetterli, 2007) measures how many dimensions are *actually carrying balanced signal* using the Shannon entropy of the normalized singular values $\sigma_1 \ge \dots \ge \sigma_r > 0$:

$$p_i = \frac{\sigma_i}{\sum_{j=1}^r \sigma_j}, \qquad H(p) = -\sum_{i=1}^r p_i \ln p_i, \qquad \mathrm{erank}(X) = \exp\!\left(H(p)\right) \in [1, r].$$

Normalized effective rank $\mathrm{erank}(X) / D \in (0, 1]$ equals `1.0` for a perfectly isotropic spectrum and collapses toward `1/D` when one dominant direction swamps the representation. In `M05`, raw Qwen4 Block-4 NoPE `IDX_K` sits at **`erank = 19.3%`** before `SIGReg` lifts it **`4.12×`**.

```python
import numpy as np

def effective_rank(X: np.ndarray, eps: float = 1e-12) -> float:
    s = np.linalg.svd(X - X.mean(axis=0, keepdims=True), compute_uv=False)
    s = s[s > eps]
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))

rng = np.random.default_rng(1)
iso = rng.standard_normal((256, 64))                            # isotropic
cone = iso * 0.15 + rng.standard_normal((256, 1)) @ rng.standard_normal((1, 64))
print(f"Isotropic erank={effective_rank(iso):.1f}/64 | Collapsed cone erank={effective_rank(cone):.1f}/64")
```

---

## 5. Cosine Collapse (Anisotropic Cone Collapse)

**Intuition:** Pretrained Transformer hidden states and keys famously occupy a narrow cone on the unit hypersphere rather than spreading isotropically. **Mean pairwise off-diagonal cosine** measures cone collapse directly:

$$\overline{\cos}(X) = \frac{1}{N(N-1)} \sum_{i \neq j} \hat{x}_i^T \hat{x}_j, \qquad \hat{x}_i = \frac{x_i}{\|x_i\|_2}.$$

When $\overline{\cos} = +0.7697$ (real Qwen4 Block-4 NoPE `IDX_K`), two completely unrelated documents still have cosine similarity $\approx 0.77$! Thresholding raw cosine scores breaks across domains (Code vs. Prose). Applying LeJEPA `SIGReg` (`λ=1.0`, `D=128` in `M05`) drives $\overline{\cos}$ down **`54.2×` (`0.77 → 0.014`)**, calibrating routing margins uniformly across domains.

```python
import numpy as np

def cosine_collapse(X: np.ndarray, eps: float = 1e-12) -> float:
    X_hat = X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), eps)
    S = X_hat @ X_hat.T
    N = S.shape[0]
    return float((S.sum() - np.trace(S)) / (N * (N - 1)))

rng = np.random.default_rng(2)
base = rng.standard_normal((128, 64))
shared = np.ones((1, 64)) / np.sqrt(64)
collapsed = 0.25 * (base / np.linalg.norm(base, axis=-1, keepdims=True)) + 1.2 * shared
print(f"Isotropic cos={cosine_collapse(base):.4f} | Cone-collapsed cos={cosine_collapse(collapsed):.4f}")
```

---

## 6. Exact McNemar Test & Task-Cluster Bootstrap

**Intuition:** In paired LLM evaluation, System A (Baseline) and System B (Treatment) run on the *exact same* $N$ independent tasks. Only **discordant pairs** carry evidence about which system wins:
- $b = \#\{\text{tasks where B passes and A fails}\}$
- $c = \#\{\text{tasks where A passes and B fails}\}$

Under the null $H_0: P(B>A) = P(A>B)$, $b \mid (b+c) \sim \mathrm{Binomial}(b+c, 0.5)$, giving the **exact two-sided McNemar $p$-value** (provided in [notebooks/_common.py](notebooks/_common.py#L50-L57)):

$$p = \min\!\left(1,\; 2 \sum_{i=0}^{\min(b, c)} \binom{b+c}{i} 2^{-(b+c)}\right).$$

**The Seed-Inflation Trap (`M00`):** If you run $R = 3$ seeds on $N = 16$ tasks and naively feed $N \times R = 48$ rows into McNemar, correlated repeats inside a single task masquerade as independent evidence — inflating false positives from `5%` to `>20%`! When using multi-seed runs, compute per-task mean accuracy $\bar{y}_{i,B} - \bar{y}_{i,A}$ and apply a **task-cluster bootstrap** resampling the $N$ *tasks* with replacement.

```python
import math
import numpy as np

def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))

def task_cluster_bootstrap_ci(task_diffs: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(task_diffs), size=(n_boot, len(task_diffs)))
    means = task_diffs[idx].mean(axis=1)
    return float(means.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

print("Exact McNemar (b=8, c=1):", round(exact_mcnemar(8, 1), 4))
print("Cluster CI:", tuple(round(x, 3) for x in task_cluster_bootstrap_ci(np.array([1,1,0,0,1,-1,0,1,0,0,1,0,1,0,0,1]))))
```

---

## 7. Forward-KL vs. Euclidean MSE Geometry

**Intuition:** Suppose you want to project a 12B model's KV cache into a 31B model's KV space (`M06 CacheBridge`). Minimizing **Euclidean MSE** $\|\hat{K} - K^*\|_F^2$ weights every coordinate equally by raw variance. But Transformer attention maps keys through a steep **softmax** and downstream token logits $p(\cdot \mid x)$ — a curved **information manifold** governed locally by the **Fisher Information Matrix** $F$:

$$D_{\mathrm{KL}}\!\left(p(\cdot \mid x) \,\big\|\, q_\theta(\cdot \mid x)\right) = \sum_{v \in \mathcal{V}} p(v \mid x) \ln \frac{p(v \mid x)}{q_\theta(v \mid x)} \;\approx\; \frac{1}{2} (\theta - \theta^*)^T F (\theta - \theta^*).$$

High-variance background directions can have tiny Fisher curvature (the logits barely care), while a tiny **low-norm needle direction** can have huge Fisher curvature (exact symbol retrieval flips from right to wrong!). That is why in `M06`, closed-form Euclidean MSE Ridge (`Exp X3`) got `R² = 0.34` yet only **`3.1%` verbatim EM**, whereas optimizing `31B` **forward-KL** (`Exp X4`) moved `W_K` by just **`6.6%` RMS** and snapped verbatim EM straight to **`96.9%`**!

```python
import numpy as np

def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def forward_kl(logits_p: np.ndarray, logits_q: np.ndarray, eps: float = 1e-12) -> float:
    p = softmax(logits_p)
    q = softmax(logits_q)
    return float(np.sum(p * np.log(np.maximum(p, eps) / np.maximum(q, eps)), axis=-1).mean())

# Tiny error in the winning logit (high Fisher curvature) vs big error in irrelevant tail logits:
p_logits = np.array([[6.0, 1.0, 0.0, 0.0]])
q_bad_peak = np.array([[4.5, 2.5, 0.0, 0.0]])      # MSE=1.125, flips attention/prediction!
q_bad_tail = np.array([[6.0, 1.0, -3.0, 2.0]])     # MSE=3.250 (3x larger MSE!), tiny peak shift
print(f"Bad peak: MSE={np.mean((p_logits-q_bad_peak)**2):.3f}, KL={forward_kl(p_logits, q_bad_peak):.4f} nats")
print(f"Bad tail: MSE={np.mean((p_logits-q_bad_tail)**2):.3f}, KL={forward_kl(p_logits, q_bad_tail):.4f} nats")
```

---

*Return to:* [README.md](README.md) · [APPENDIX_SYSTEMS_AND_HARDWARE.md](APPENDIX_SYSTEMS_AND_HARDWARE.md) · [M00: Measurement Hygiene](modules/M00_measurement_hygiene.md)
