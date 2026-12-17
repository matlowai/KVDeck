"""Unit tests for norm-matched JEPA-GDN-Ortho composition and C_ij interference diagnostics.

Covers mathematical invariants on realistic GDN state shapes `(H, dk, dv)` and `(1, H, dk, dv)`
across `float32` and `bfloat16`, plus full backward compatibility with `decay_blend`,
`naive_last`, and `naive_zero`.
"""
from __future__ import annotations

import json
import math
import unittest

try:
    import pytest

    HAS_PYTEST = True
except ImportError:
    pytest = None  # type: ignore[assignment]
    HAS_PYTEST = False

from kvlink.arch import (
    DEFAULT_GDN_INTERFERENCE_THRESHOLD,
    VALID_RECURRENT_COMPOSE_MODES,
    BrickKVPayload,
    OlmicroNoPEGDNAdapter,
    Qwen4GDNMRoPEAdapter,
    compose_recurrent_tensors,
    measure_gdn_interference,
)

try:
    import torch

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


def _make_orthogonal_brick_states(
    *,
    k: int,
    n_layers: int = 2,
    n_heads: int = 8,
    dk: int = 32,
    dv: int = 32,
    shape_4d: bool = False,
    dtype: "torch.dtype" = None,
    seed: int = 13,
    delta_scale: float = 2.0,
) -> tuple[dict[str, "torch.Tensor"], list[dict[str, "torch.Tensor"]]]:
    """Build `s_warm` and `k` bricks whose centered per-head deltas are mutually orthogonal."""
    assert HAS_TORCH
    if dtype is None:
        dtype = torch.float32
    gen = torch.Generator().manual_seed(seed)
    shape = (1, n_heads, dk, dv) if shape_4d else (n_heads, dk, dv)

    s_warm: dict[str, torch.Tensor] = {}
    q_by_layer: dict[str, torch.Tensor] = {}
    for layer in range(n_layers):
        key = f"rec_{layer}"
        s_warm[key] = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5).to(dtype=dtype)
        # QR over [H, dk*dv, K] yields K orthonormal columns per head.
        raw = torch.randn((n_heads, dk * dv, k), generator=gen, dtype=torch.float32)
        q, _ = torch.linalg.qr(raw)
        q_by_layer[key] = q  # [H, D, K]

    bricks: list[dict[str, torch.Tensor]] = []
    for i in range(k):
        state: dict[str, torch.Tensor] = {}
        for layer in range(n_layers):
            key = f"rec_{layer}"
            delta_i = (q_by_layer[key][:, :, i] * delta_scale).reshape(shape)
            state[key] = (s_warm[key].float() + delta_i).to(dtype=dtype)
        bricks.append(state)
    return s_warm, bricks


def _make_random_brick_states(
    *,
    k: int,
    n_layers: int = 2,
    n_heads: int = 8,
    dk: int = 32,
    dv: int = 32,
    shape_4d: bool = False,
    dtype: "torch.dtype" = None,
    seed: int = 29,
    overlap_weight: float = 0.0,
) -> tuple[dict[str, "torch.Tensor"], list[dict[str, "torch.Tensor"]]]:
    """Build `s_warm` and `k` arbitrary (optionally overlapping) bricks with distinct scales."""
    assert HAS_TORCH
    if dtype is None:
        dtype = torch.float32
    gen = torch.Generator().manual_seed(seed)
    shape = (1, n_heads, dk, dv) if shape_4d else (n_heads, dk, dv)

    s_warm: dict[str, torch.Tensor] = {}
    shared: dict[str, torch.Tensor] = {}
    for layer in range(n_layers):
        key = f"rec_{layer}"
        s_warm[key] = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.4).to(dtype=dtype)
        shared[key] = torch.randn(shape, generator=gen, dtype=torch.float32)

    bricks: list[dict[str, torch.Tensor]] = []
    for i in range(k):
        scale = 0.7 + 0.15 * (i % 5)
        state: dict[str, torch.Tensor] = {}
        for layer in range(n_layers):
            key = f"rec_{layer}"
            uniq = torch.randn(shape, generator=gen, dtype=torch.float32)
            delta_i = scale * (overlap_weight * shared[key] + (1.0 - overlap_weight) * uniq)
            state[key] = (s_warm[key].float() + delta_i).to(dtype=dtype)
        bricks.append(state)
    return s_warm, bricks


class TestJepaGdnOrthoExports(unittest.TestCase):
    """Stdlib-safe API/export checks."""

    def test_valid_modes_exported(self) -> None:
        self.assertIn("jepa_gdn_ortho_norm", VALID_RECURRENT_COMPOSE_MODES)
        self.assertIn("jepa_gdn_ortho_sym_norm", VALID_RECURRENT_COMPOSE_MODES)
        self.assertIn("decay_blend", VALID_RECURRENT_COMPOSE_MODES)
        self.assertIn("naive_last", VALID_RECURRENT_COMPOSE_MODES)
        self.assertIn("naive_zero", VALID_RECURRENT_COMPOSE_MODES)
        self.assertGreater(DEFAULT_GDN_INTERFERENCE_THRESHOLD, 0.0)
        self.assertLess(DEFAULT_GDN_INTERFERENCE_THRESHOLD, 1.0)

    def test_empty_states_returns_none_and_invalid_mode_raises(self) -> None:
        self.assertIsNone(compose_recurrent_tensors([], mode="jepa_gdn_ortho_norm"))
        self.assertIsNone(compose_recurrent_tensors([None, {}], mode="jepa_gdn_ortho_sym_norm"))
        with self.assertRaises(ValueError):
            compose_recurrent_tensors([{"rec_0": 1.0}], mode="not_a_valid_mode")


if HAS_PYTEST:

    @pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for GDN tensor math tests")
    class TestJepaGdnOrthoMath:
        """Exact mathematical invariant verification on realistic GDN state tensors."""

        @pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
        @pytest.mark.parametrize("mode", ["jepa_gdn_ortho_norm", "jepa_gdn_ortho_sym_norm"])
        @pytest.mark.parametrize("use_warm", [False, True])
        def test_k1_identity(self, dtype_name: str, mode: str, use_warm: bool) -> None:
            dtype = getattr(torch, dtype_name)
            s_warm, bricks = _make_random_brick_states(k=1, n_heads=8, dk=32, dv=32, dtype=dtype, seed=101)
            out = compose_recurrent_tensors(bricks, mode=mode, s_warm=(s_warm if use_warm else None))
            assert out is not None
            for key, orig in bricks[0].items():
                assert out[key].dtype == dtype
                assert out[key].shape == orig.shape
                max_err = float((out[key].float() - orig.float()).abs().max().item())
                assert max_err < 1e-5, f"K=1 identity violated for {mode}/{dtype}: max_err={max_err}"

        @pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
        @pytest.mark.parametrize("mode", ["jepa_gdn_ortho_norm", "jepa_gdn_ortho_sym_norm"])
        @pytest.mark.parametrize("use_warm", [False, True])
        def test_duplicate_bricks_zero_double_counting(
            self, dtype_name: str, mode: str, use_warm: bool
        ) -> None:
            """[S1, S1] (and [S1, S1, S1]) must preserve exact S1 with zero norm doubling."""
            dtype = getattr(torch, dtype_name)
            s_warm, bricks = _make_random_brick_states(k=1, n_heads=8, dk=32, dv=32, dtype=dtype, seed=202)
            s1 = bricks[0]
            tol = 1e-5 if dtype == torch.float32 else 2e-2

            for dup_count in (2, 3):
                out = compose_recurrent_tensors(
                    [s1] * dup_count,
                    mode=mode,
                    s_warm=(s_warm if use_warm else None),
                )
                assert out is not None
                for key, orig in s1.items():
                    assert out[key].dtype == dtype
                    assert out[key].shape == orig.shape
                    max_err = float((out[key].float() - orig.float()).abs().max().item())
                    assert max_err < tol, (
                        f"Duplicate-brick ({dup_count}x) drifted for {mode}/{dtype} (warm={use_warm}): "
                        f"max_err={max_err}"
                    )
                    # Verify per-head norm did not double or shrink.
                    w_f = s_warm[key].float() if use_warm else torch.zeros_like(orig.float())
                    orig_norm = torch.linalg.norm((orig.float() - w_f).reshape(8, -1), dim=-1)
                    comp_norm = torch.linalg.norm((out[key].float() - w_f).reshape(8, -1), dim=-1)
                    ratio = (comp_norm / orig_norm).mean().item()
                    assert abs(ratio - 1.0) < (1e-4 if dtype == torch.float32 else 1e-2)

        @pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
        def test_k8_brick1_energy_retention_vs_decay_blend(self, dtype_name: str) -> None:
            """At K=8 orthogonal bricks, symmetric ortho retains equal 1/sqrt(8) weight across all 8 bricks
            vs decay_blend(0.65)'s severe 0.65^7 = 0.04902 Brick-1 attenuation."""
            dtype = getattr(torch, dtype_name)
            k = 8
            s_warm, bricks = _make_orthogonal_brick_states(
                k=k, n_layers=2, n_heads=8, dk=32, dv=32, dtype=dtype, seed=303
            )
            comp_sym = compose_recurrent_tensors(bricks, mode="jepa_gdn_ortho_sym_norm", s_warm=s_warm)
            comp_seq = compose_recurrent_tensors(bricks, mode="jepa_gdn_ortho_norm", s_warm=s_warm)
            comp_dec = compose_recurrent_tensors(bricks, mode="decay_blend", gamma=0.65)
            assert comp_sym is not None and comp_seq is not None and comp_dec is not None

            expected_equal_proj = 1.0 / math.sqrt(k)  # 0.35355
            expected_decay_b1 = 0.65 ** (k - 1)  # 0.04902
            tol = 1e-4 if dtype == torch.float32 else 2e-2

            for key in s_warm:
                w = s_warm[key].float().reshape(8, -1)
                d_sym = comp_sym[key].float().reshape(8, -1) - w
                d_seq = comp_seq[key].float().reshape(8, -1) - w
                d_dec = comp_dec[key].float().reshape(8, -1) - w

                sym_projs = []
                seq_projs = []
                for i in range(k):
                    di = bricks[i][key].float().reshape(8, -1) - w
                    denom = (di * di).sum(dim=-1)
                    sym_projs.append(float(((d_sym * di).sum(dim=-1) / denom).mean().item()))
                    seq_projs.append(float(((d_seq * di).sum(dim=-1) / denom).mean().item()))

                # Every single brick (including Brick 1) retains equal projection ~ 1/sqrt(8).
                for i, p in enumerate(sym_projs):
                    assert abs(p - expected_equal_proj) < tol, f"sym brick {i} proj={p} != {expected_equal_proj}"
                for i, p in enumerate(seq_projs):
                    assert abs(p - expected_equal_proj) < tol, f"seq brick {i} proj={p} != {expected_equal_proj}"

                # Confirm decay_blend attenuates Brick 1 to 0.65^7 ≈ 0.04902 (7.2x weaker!).
                d0 = bricks[0][key].float().reshape(8, -1) - w
                dec_b1_proj = float(((d_dec * d0).sum(dim=-1) / (d0 * d0).sum(dim=-1)).mean().item())
                assert abs(dec_b1_proj - expected_decay_b1) < tol
                assert sym_projs[0] > 6.5 * dec_b1_proj

        @pytest.mark.parametrize("shape_4d", [False, True])
        @pytest.mark.parametrize("overlap_weight", [0.0, 0.45, 0.85])
        def test_order_permutation_invariance_float32(self, shape_4d: bool, overlap_weight: float) -> None:
            """jepa_gdn_ortho_sym_norm(perm(bricks)) matches jepa_gdn_ortho_sym_norm(bricks) to <1e-4
            across arbitrary non-reversal permutations, even on non-orthogonal bricks with varying norms."""
            s_warm, bricks = _make_random_brick_states(
                k=6,
                n_layers=2,
                n_heads=8,
                dk=24,
                dv=24,
                shape_4d=shape_4d,
                dtype=torch.float32,
                seed=404,
                overlap_weight=overlap_weight,
            )
            ref = compose_recurrent_tensors(bricks, mode="jepa_gdn_ortho_sym_norm", s_warm=s_warm)
            assert ref is not None

            perms = [
                [5, 4, 3, 2, 1, 0],  # full reversal
                [2, 5, 0, 4, 1, 3],  # arbitrary shuffle 1
                [3, 1, 4, 0, 5, 2],  # arbitrary shuffle 2
            ]
            for perm in perms:
                perm_bricks = [bricks[i] for i in perm]
                got = compose_recurrent_tensors(perm_bricks, mode="jepa_gdn_ortho_sym_norm", s_warm=s_warm)
                assert got is not None
                for key in ref:
                    max_diff = float((got[key] - ref[key]).abs().max().item())
                    assert max_diff < 1e-4, (
                        f"Order-permutation drift too large (overlap={overlap_weight}, perm={perm}): {max_diff}"
                    )

        def test_order_permutation_invariance_bfloat16(self) -> None:
            """Verify bfloat16 order-permutation invariance stays within bf16 rounding precision (<1e-4 mean)."""
            s_warm, bricks = _make_random_brick_states(
                k=5, n_layers=2, n_heads=8, dk=24, dv=24, dtype=torch.bfloat16, seed=405, overlap_weight=0.5
            )
            ref = compose_recurrent_tensors(bricks, mode="jepa_gdn_ortho_sym_norm", s_warm=s_warm)
            perm_bricks = [bricks[i] for i in [3, 0, 4, 1, 2]]
            got = compose_recurrent_tensors(perm_bricks, mode="jepa_gdn_ortho_sym_norm", s_warm=s_warm)
            assert ref is not None and got is not None
            for key in ref:
                assert got[key].dtype == torch.bfloat16
                mean_diff = float((got[key].float() - ref[key].float()).abs().mean().item())
                assert mean_diff < 1e-4, f"bfloat16 mean permutation drift={mean_diff}"

        @pytest.mark.parametrize("k", [2, 4, 8, 16])
        @pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
        @pytest.mark.parametrize("mode", ["jepa_gdn_ortho_norm", "jepa_gdn_ortho_sym_norm"])
        def test_per_head_frobenius_norm_preservation_zero_sqrt_k_blowup(
            self, k: int, dtype_name: str, mode: str
        ) -> None:
            """Per-head Frobenius norm ratio normR = ||ΔS_comp||_F / mean_i ||ΔS_i||_F stays ~1.0 for K=2,4,8,16."""
            dtype = getattr(torch, dtype_name)
            s_warm, bricks = _make_orthogonal_brick_states(
                k=k, n_layers=2, n_heads=8, dk=16, dv=16, dtype=dtype, seed=500 + k
            )
            comp = compose_recurrent_tensors(bricks, mode=mode, s_warm=s_warm)
            assert comp is not None
            tol = 1e-4 if dtype == torch.float32 else 2e-2

            for key in s_warm:
                assert comp[key].dtype == dtype
                w = s_warm[key].float().reshape(8, -1)
                target_norms = torch.stack(
                    [torch.linalg.norm(b[key].float().reshape(8, -1) - w, dim=-1) for b in bricks],
                    dim=0,
                ).mean(dim=0)  # [H]
                comp_norms = torch.linalg.norm(comp[key].float().reshape(8, -1) - w, dim=-1)  # [H]
                ratios = comp_norms / target_norms
                max_dev = float((ratios - 1.0).abs().max().item())
                assert max_dev < tol, (
                    f"Per-head normR drifted at K={k} ({mode}/{dtype}): max |normR-1|={max_dev}, "
                    f"ratios={ratios.tolist()}"
                )

        @pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
        def test_measure_gdn_interference_separates_orthogonal_vs_overlapping(self, dtype_name: str) -> None:
            """measure_gdn_interference cleanly separates orthogonal (C_ij ~ 0) vs overlapping (C_ij > 0.8)."""
            dtype = getattr(torch, dtype_name)
            n_heads = 8
            s_warm_o, ortho_bricks = _make_orthogonal_brick_states(
                k=4, n_layers=2, n_heads=n_heads, dk=24, dv=24, dtype=dtype, seed=601
            )
            rep_ortho = measure_gdn_interference(ortho_bricks, s_warm=s_warm_o)
            assert abs(rep_ortho["mean_c_ij"]) < (1e-4 if dtype == torch.float32 else 2e-2)
            assert abs(rep_ortho["max_c_ij"]) < (1e-4 if dtype == torch.float32 else 5e-2)
            assert len(rep_ortho["per_head_c_ij"]) == n_heads
            assert rep_ortho["interference_regime"] == "orthogonal"
            assert rep_ortho["n_bricks"] == 4
            assert rep_ortho["n_layers"] == 2
            # Verify full JSON serializability.
            json.dumps(rep_ortho)

            s_warm_ov, ov_bricks = _make_random_brick_states(
                k=4, n_layers=2, n_heads=n_heads, dk=24, dv=24, dtype=dtype, seed=602, overlap_weight=0.92
            )
            rep_ov = measure_gdn_interference(ov_bricks, s_warm=s_warm_ov)
            assert rep_ov["mean_c_ij"] > 0.85, f"Expected high C_ij > 0.85, got {rep_ov['mean_c_ij']}"
            assert rep_ov["max_c_ij"] >= rep_ov["mean_c_ij"]
            assert len(rep_ov["per_head_c_ij"]) == n_heads
            assert all(c > 0.80 for c in rep_ov["per_head_c_ij"])
            assert rep_ov["interference_regime"] == "overlapping"

            # Custom threshold override flips regime cleanly.
            rep_high_thresh = measure_gdn_interference(ov_bricks, s_warm=s_warm_ov, overlap_threshold=0.999)
            assert rep_high_thresh["interference_regime"] == "orthogonal"

            # Also works on bare tensor lists (H, dk, dv) without dict wrapper.
            bare_states = [b["rec_0"] for b in ov_bricks]
            rep_bare = measure_gdn_interference(bare_states, s_warm=s_warm_ov["rec_0"])
            assert rep_bare["mean_c_ij"] > 0.85
            assert len(rep_bare["per_head_c_ij"]) == n_heads
            assert rep_bare["interference_regime"] == "overlapping"

        def test_zero_delta_edge_case_finite_no_nan(self) -> None:
            """All bricks identical to s_warm (zero deltas) must return s_warm cleanly with zero NaN/Inf."""
            s_warm = {"rec_0": torch.randn(4, 16, 16)}
            identical = [{"rec_0": s_warm["rec_0"].clone()} for _ in range(3)]
            for mode in ("jepa_gdn_ortho_norm", "jepa_gdn_ortho_sym_norm"):
                out = compose_recurrent_tensors(identical, mode=mode, s_warm=s_warm)
                assert out is not None
                assert torch.isfinite(out["rec_0"]).all()
                assert torch.allclose(out["rec_0"], s_warm["rec_0"], atol=1e-6)
            rep = measure_gdn_interference(identical, s_warm=s_warm)
            assert rep["mean_c_ij"] == 0.0
            assert rep["interference_regime"] == "orthogonal"

        def test_backward_compatibility_existing_modes_and_adapter_compose_bricks(self) -> None:
            """Existing decay_blend, naive_last, naive_zero produce exact bit-for-bit legacy outputs,
            and KVArchAdapter.compose_bricks seamlessly accepts both legacy and JEPA-GDN-Ortho modes."""
            torch.manual_seed(707)
            s0 = {"rec_0": torch.randn(1, 4, 16, 16)}
            s1 = {"rec_0": torch.randn(1, 4, 16, 16)}
            s2 = {"rec_0": torch.randn(1, 4, 16, 16)}

            # naive_zero
            z = compose_recurrent_tensors([s0, s1, s2], mode="naive_zero")
            assert z is not None and torch.equal(z["rec_0"], torch.zeros_like(s2["rec_0"]))

            # naive_last
            last = compose_recurrent_tensors([s0, s1, s2], mode="naive_last")
            assert last is not None and torch.equal(last["rec_0"], s2["rec_0"])

            # decay_blend exact formula: g*(g*s0 + (1-g)*s1) + (1-g)*s2
            g = 0.65
            expected_decay = g * (g * s0["rec_0"] + (1.0 - g) * s1["rec_0"]) + (1.0 - g) * s2["rec_0"]
            dec = compose_recurrent_tensors([s0, s1, s2], mode="decay_blend", gamma=g)
            assert dec is not None
            assert torch.allclose(dec["rec_0"], expected_decay, atol=1e-6)

            # Adapter compose_bricks integration (Olmicro & Qwen4 defaults preserved)
            assert Qwen4GDNMRoPEAdapter().capabilities().default_compose_mode == "decay_blend"
            olm = OlmicroNoPEGDNAdapter()
            assert olm.capabilities().default_compose_mode == "decay_blend"

            bricks = [
                BrickKVPayload(
                    brick_id=f"b{i}",
                    token_ids=[1, 2, 3, 4],
                    orig_pos_offset=0,
                    kv_layers=[(torch.randn(1, 2, 4, 16), torch.randn(1, 2, 4, 16))],
                    recurrent_state=st,
                )
                for i, st in enumerate([s0, s1, s2])
            ]
            _, rec_ortho, _, telem = olm.compose_bricks(
                bricks,
                compose_mode="jepa_gdn_ortho_sym_norm",
                s_warm={"rec_0": torch.zeros_like(s0["rec_0"])},
            )
            assert rec_ortho is not None
            assert telem["compose_mode"] == "jepa_gdn_ortho_sym_norm"
            assert rec_ortho["rec_0"].shape == s0["rec_0"].shape
            assert torch.isfinite(rec_ortho["rec_0"]).all()
else:

    @unittest.skip("pytest and PyTorch required for parametrized GDN tensor math tests")
    class TestJepaGdnOrthoMath(unittest.TestCase):
        def test_requires_pytest_and_torch(self) -> None:
            pass
