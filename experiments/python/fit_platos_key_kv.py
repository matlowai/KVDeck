#!/usr/bin/env python3
"""
Strict-OOD Plato's Key Geometry X-Ray & Map Fitter for Qwen4-35B-A3B QSA KV Caches.

- TRAIN (FIT) CORPUS: Unrelated HQ Python files (slot_broker, overnight_watchdog, overnight_runner, export_orithra_fold).
- HELD-OUT OOD TEST CORPUS: HELIOS-9 fictional sci-fi orbital incident dossier (Chunks 2, 3, 4).
  ZERO HELIOS-9 tokens are ever used to fit any mean, basis Q, rotation R, or ridge matrix!

Runs SVD/Procrustes/Ridge/CKA on CUDA GPU 0 (Compute Placement Ladder #1: Free GPU First).
"""
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WORK_DIR = Path("/tmp/plato_kv_lab")
OUT_JSON = Path("/mnt/work/AI/hq/labs/kv_bricks/plato_kv_geometry_ood.json")
QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]


def load_qsa_bin(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = path.read_bytes()
    magic, n_layers, n_tok, idx_dim, kv_h, kv_d = struct.unpack_from("<6I", data, 0)
    assert magic == 0x51534131, f"Bad magic in {path}: {hex(magic)}"
    off = 24
    n_idx = n_layers * n_tok * idx_dim
    idx_raw = np.frombuffer(data, dtype=np.float32, count=n_idx, offset=off).reshape(n_layers, n_tok, idx_dim)
    off += n_idx * 4
    n_kv = n_layers * n_tok * kv_h * kv_d
    attn_k = np.frombuffer(data, dtype=np.float32, count=n_kv, offset=off).reshape(n_layers, n_tok, kv_h, kv_d)
    off += n_kv * 4
    attn_v = np.frombuffer(data, dtype=np.float32, count=n_kv, offset=off).reshape(n_layers, n_tok, kv_h, kv_d)
    return idx_raw, attn_k, attn_v


def load_group(prefix: str, ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idxs, ks, vs = [], [], []
    for i in ids:
        a, b, c = load_qsa_bin(WORK_DIR / f"{prefix}{i}.qsa")
        idxs.append(a)
        ks.append(b)
        vs.append(c)
    return np.concatenate(idxs, axis=1), np.concatenate(ks, axis=1), np.concatenate(vs, axis=1)


def linear_cka_gpu(X: torch.Tensor, Y: torch.Tensor) -> float:
    # Feature-space Gram [D, D] since D <= 256 << N (~10k) — exact and instant!
    xc = X - X.mean(dim=0, keepdim=True)
    yc = Y - Y.mean(dim=0, keepdim=True)
    xty = xc.T @ yc
    xtx = xc.T @ xc
    yty = yc.T @ yc
    num = (xty * xty).sum()
    den = torch.sqrt((xtx * xtx).sum() * (yty * yty).sum() + 1e-12)
    return float((num / (den + 1e-12)).clamp(0.0, 1.0).item())


def eval_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    cos = float(F.cosine_similarity(pred, target, dim=-1).mean().item())
    rel = float(((pred - target).norm() / (target.norm() + 1e-8)).item())
    sse = float(((pred - target) ** 2).sum().item())
    sst = float(((target - target.mean(dim=0, keepdim=True)) ** 2).sum().item()) + 1e-8
    return {"cos": round(cos, 4), "rel_l2": round(rel, 4), "r2": round(1.0 - sse / sst, 4)}


def fit_maps(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor, k_sub: int = 64):
    """Fit Plato's Key variants strictly on (X_tr, Y_tr) and evaluate strictly OOD on (X_te, Y_te).
    Returns metrics dict and (mx, my, M) affine operators [D, D] row-major for procrustes & ridge.
    """
    D = X_tr.shape[1]
    mx = X_tr.mean(dim=0)
    my = Y_tr.mean(dim=0)
    xc_tr = X_tr - mx
    yc_tr = Y_tr - my
    xc_te = X_te - mx

    metrics = {
        "raw": eval_metrics(X_te, Y_te),
        "cka": round(linear_cka_gpu(X_te, Y_te), 4),
    }

    # 1. Pure mean shift (M = I)
    pred_ms = xc_te + my
    metrics["mean_shift"] = eval_metrics(pred_ms, Y_te)

    # 2. Per-channel affine (diagonal M)
    var_x = (xc_tr * xc_tr).sum(dim=0)
    cov_xy = (xc_tr * yc_tr).sum(dim=0)
    lam_c = 0.05 * float(var_x.median().item()) + 1e-6
    scale_c = (cov_xy / (var_x + lam_c)).clamp(-2.0, 3.0)
    pred_ch = xc_te * scale_c + my
    metrics["ch_affine"] = eval_metrics(pred_ch, Y_te)

    # 3. Subspace Plato's Key (Exact Orthogonal Procrustes + isotropic scale in top-k joint PCA, preserving x_orth!)
    k = min(k_sub, D)
    joint = torch.cat([xc_tr, yc_tr], dim=0)
    # Covariance trick [D, D] since D <= 256 (exact and <1ms!)
    cov = joint.T @ joint
    eigvals, eigvecs = torch.linalg.eigh(cov)
    Q = eigvecs[:, -k:].flip(dims=[1])  # [D, k] top-k orthonormal basis
    Zx = xc_tr @ Q  # [N, k]
    Zy = yc_tr @ Q  # [N, k]

    U, S, Vt = torch.linalg.svd(Zx.T @ Zy, full_matrices=False)
    R = U @ Vt  # [k, k] orthogonal rotation
    alpha = float(S.sum().item() / ((Zx * Zx).sum().item() + 1e-8))
    # Full D x D operator: M = I - Q Q^T + alpha * Q R Q^T
    eye_D = torch.eye(D, device=X_tr.device, dtype=torch.float32)
    M_proc = eye_D - (Q @ Q.T) + alpha * (Q @ R @ Q.T)
    pred_proc = xc_te @ M_proc + my
    metrics[f"procrustes_k{k}"] = eval_metrics(pred_proc, Y_te)

    # 4. Subspace Ridge in same k-dim basis (preserving x_orth!)
    lam_r = 0.05 * float((Zx * Zx).sum().item() / k) + 1e-5
    W_r = torch.linalg.solve(Zx.T @ Zx + lam_r * torch.eye(k, device=X_tr.device), Zx.T @ Zy)
    M_ridge = eye_D - (Q @ Q.T) + (Q @ W_r @ Q.T)
    pred_ridge = xc_te @ M_ridge + my
    metrics[f"ridge_k{k}"] = eval_metrics(pred_ridge, Y_te)

    return metrics, (mx, my, M_proc), (mx, my, M_ridge)


def save_plato_map(path: Path, layers_ops: list[dict]):
    n_layers = len(layers_ops)
    with open(path, "wb") as f:
        f.write(struct.pack("<6I", 0x504C4154, n_layers, 128, 192, 256, 2))
        for op in layers_ops:
            for mx, my, M in [op["idx"], op["k0"], op["k1"], op["v0"], op["v1"]]:
                f.write(mx.detach().cpu().numpy().astype(np.float32).tobytes())
                f.write(my.detach().cpu().numpy().astype(np.float32).tobytes())
                f.write(M.detach().cpu().numpy().astype(np.float32).tobytes())


@torch.no_grad()
def main():
    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Fitting Plato's Key maps on {dev} (Train=HQ Python f2..f4, Held-out OOD=HELIOS-9 c2..c4)...")

    tr_gold_idx, tr_gold_k, tr_gold_v = load_group("cal_gold_f", ["2", "3", "4"])
    tr_cold_idx, tr_cold_k, tr_cold_v = load_group("cal_cold_f", ["2", "3", "4"])
    tr_warm_idx, tr_warm_k, tr_warm_v = load_group("cal_warm_f", ["2", "3", "4"])

    te_gold_idx, te_gold_k, te_gold_v = load_group("h9_gold_c", ["2", "3", "4"])
    te_cold_idx, te_cold_k, te_cold_v = load_group("h9_cold_c", ["2", "3", "4"])
    te_warm_idx, te_warm_k, te_warm_v = load_group("h9_warm_c", ["2", "3", "4"])

    print(f"Train tokens (HQ Python): {tr_gold_idx.shape[1]:,} | OOD Test tokens (HELIOS-9): {te_gold_idx.shape[1]:,}")

    report = {
        "train_tokens_hq_python": int(tr_gold_idx.shape[1]),
        "test_tokens_helios9_ood": int(te_gold_idx.shape[1]),
        "qsa_layers": QSA_LAYERS,
        "regimes": {},
    }

    for regime, (tr_idx, tr_k, tr_v), (te_idx, te_k, te_v) in [
        ("cold_to_gold", (tr_cold_idx, tr_cold_k, tr_cold_v), (te_cold_idx, te_cold_k, te_cold_v)),
        ("warm_to_gold", (tr_warm_idx, tr_warm_k, tr_warm_v), (te_warm_idx, te_warm_k, te_warm_v)),
    ]:
        print(f"\n=== REGIME: {regime} (strictly OOD on HELIOS-9) ===")
        proc_ops, ridge_ops = [], []
        layer_stats = []

        for m, il in enumerate(QSA_LAYERS):
            # idx_raw [N, 128]
            m_idx, p_idx, r_idx = fit_maps(
                torch.from_numpy(tr_idx[m]).to(dev), torch.from_numpy(tr_gold_idx[m]).to(dev),
                torch.from_numpy(te_idx[m]).to(dev), torch.from_numpy(te_gold_idx[m]).to(dev), k_sub=64
            )
            # K_nope heads 0 & 1: dims [64:256] (192d, strictly leaving RoPE [0:64] untouched!)
            m_k0, p_k0, r_k0 = fit_maps(
                torch.from_numpy(tr_k[m, :, 0, 64:]).to(dev), torch.from_numpy(tr_gold_k[m, :, 0, 64:]).to(dev),
                torch.from_numpy(te_k[m, :, 0, 64:]).to(dev), torch.from_numpy(te_gold_k[m, :, 0, 64:]).to(dev), k_sub=64
            )
            m_k1, p_k1, r_k1 = fit_maps(
                torch.from_numpy(tr_k[m, :, 1, 64:]).to(dev), torch.from_numpy(tr_gold_k[m, :, 1, 64:]).to(dev),
                torch.from_numpy(te_k[m, :, 1, 64:]).to(dev), torch.from_numpy(te_gold_k[m, :, 1, 64:]).to(dev), k_sub=64
            )
            # V heads 0 & 1: dims [0:256]
            m_v0, p_v0, r_v0 = fit_maps(
                torch.from_numpy(tr_v[m, :, 0, :]).to(dev), torch.from_numpy(tr_gold_v[m, :, 0, :]).to(dev),
                torch.from_numpy(te_v[m, :, 0, :]).to(dev), torch.from_numpy(te_gold_v[m, :, 0, :]).to(dev), k_sub=64
            )
            m_v1, p_v1, r_v1 = fit_maps(
                torch.from_numpy(tr_v[m, :, 1, :]).to(dev), torch.from_numpy(tr_gold_v[m, :, 1, :]).to(dev),
                torch.from_numpy(te_v[m, :, 1, :]).to(dev), torch.from_numpy(te_gold_v[m, :, 1, :]).to(dev), k_sub=64
            )

            proc_ops.append({"idx": p_idx, "k0": p_k0, "k1": p_k1, "v0": p_v0, "v1": p_v1})
            ridge_ops.append({"idx": r_idx, "k0": r_k0, "k1": r_k1, "v0": r_v0, "v1": r_v1})
            layer_stats.append({"layer": il, "idx": m_idx, "k0": m_k0, "k1": m_k1, "v0": m_v0, "v1": m_v1})

            print(
                f"  L{il:02d} | idx_raw: raw={m_idx['raw']['cos']:.3f} (R2={m_idx['raw']['r2']:+.3f}, CKA={m_idx['cka']:.3f}) "
                f"-> proc64={m_idx['procrustes_k64']['cos']:.3f} (R2={m_idx['procrustes_k64']['r2']:+.3f}) "
                f"ridge64={m_idx['ridge_k64']['cos']:.3f} (R2={m_idx['ridge_k64']['r2']:+.3f}) | "
                f"K_nope(h0): raw={m_k0['raw']['cos']:.3f} -> proc64={m_k0['procrustes_k64']['cos']:.3f} | "
                f"V(h0): raw={m_v0['raw']['cos']:.3f} -> proc64={m_v0['procrustes_k64']['cos']:.3f}"
            )

        tag = "cold" if regime == "cold_to_gold" else "warm"
        save_plato_map(WORK_DIR / f"map_{tag}_procrustes_k64.bin", proc_ops)
        save_plato_map(WORK_DIR / f"map_{tag}_ridge_k64.bin", ridge_ops)

        # Compute 10-layer means
        summary = {}
        for comp in ("idx", "k0", "k1", "v0", "v1"):
            summary[comp] = {
                "cka_mean": round(float(np.mean([ls[comp]["cka"] for ls in layer_stats])), 4),
            }
            for method in ("raw", "mean_shift", "ch_affine", "procrustes_k64", "ridge_k64"):
                summary[comp][method] = {
                    "cos": round(float(np.mean([ls[comp][method]["cos"] for ls in layer_stats])), 4),
                    "rel_l2": round(float(np.mean([ls[comp][method]["rel_l2"] for ls in layer_stats])), 4),
                    "r2": round(float(np.mean([ls[comp][method]["r2"] for ls in layer_stats])), 4),
                }
        report["regimes"][regime] = {"summary_10layer_mean": summary, "per_layer": layer_stats}
        print(f"  10-Layer Mean [{regime}] idx_raw: raw cos={summary['idx']['raw']['cos']:.4f} R2={summary['idx']['raw']['r2']:+.4f} "
              f"-> mean={summary['idx']['mean_shift']['r2']:+.4f} -> proc64={summary['idx']['procrustes_k64']['r2']:+.4f} -> ridge64={summary['idx']['ridge_k64']['r2']:+.4f}")
        print(f"  10-Layer Mean [{regime}] K_nope0: raw cos={summary['k0']['raw']['cos']:.4f} R2={summary['k0']['raw']['r2']:+.4f} "
              f"-> mean={summary['k0']['mean_shift']['r2']:+.4f} -> proc64={summary['k0']['procrustes_k64']['r2']:+.4f} -> ridge64={summary['k0']['ridge_k64']['r2']:+.4f}")
        print(f"  10-Layer Mean [{regime}] V_head0: raw cos={summary['v0']['raw']['cos']:.4f} R2={summary['v0']['raw']['r2']:+.4f} "
              f"-> mean={summary['v0']['mean_shift']['r2']:+.4f} -> proc64={summary['v0']['procrustes_k64']['r2']:+.4f} -> ridge64={summary['v0']['ridge_k64']['r2']:+.4f}")

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved OOD Geometry Atlas -> {OUT_JSON} ({time.perf_counter() - t0:.2f}s)")


if __name__ == "__main__":
    main()
