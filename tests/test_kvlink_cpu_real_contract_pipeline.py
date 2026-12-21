# SPDX-License-Identifier: Apache-2.0
"""Real-contract zero-GPU CPU pipeline tests for KVLink (Dylan Standing Rule · 2026-12-20)."""
from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kvlink.prokv_e8p import ProKvE8pConfig, ProKvMeanState, score_a3_folded_reference, score_a3_folded_triton

_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
if str(_FIXTURES_DIR) not in sys.path:
    sys.path.insert(0, str(_FIXTURES_DIR))

from kvlink_real_contract_fixtures import (
    FakeCudaTensor,
    make_igor_nope_torch_fixture,
    make_oversized_platoear_payloads,
    make_qwen4_gapped_paged_kv_fixture,
    make_qwen4_partial_rope_torch_fixture,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OVERLAY_DIR = REPO_ROOT / "backends" / "sglang_igor_overlay"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_igor_nope_torch_resident_cache_cpu_fallback_parity() -> None:
    torch = pytest.importorskip("torch")
    fx = make_igor_nope_torch_fixture()
    assert isinstance(fx.cache.q_e8, torch.Tensor)
    assert isinstance(fx.cache.scales_f16, torch.Tensor)

    out, meta = score_a3_folded_triton(
        fx.q_post,
        fx.cache,
        fx.mu_k,
        fx.positions,
        fx.config,
        tf=fx.tf,
        fallback_to_reference=True,
        include_nope_const_bias=True,
        return_telemetry=True,
    )
    assert isinstance(out, torch.Tensor)
    assert meta["backend"] == "reference_cpu"
    assert meta["mode"] == "nope"
    max_abs = float(np.max(np.abs(out.detach().cpu().numpy() - fx.ref_logits_np)))
    assert max_abs < 5e-6, f"Igor NoPE torch-cache parity drift {max_abs:.3e} >= 5e-6"

    # Softmax shift invariance with NoPE constant bias omitted
    out_nobias = score_a3_folded_triton(
        fx.q_post,
        fx.cache,
        fx.mu_k,
        fx.positions,
        fx.config,
        tf=fx.tf,
        fallback_to_reference=True,
        include_nope_const_bias=False,
    )
    p_with = torch.softmax(out, dim=-1)
    p_without = torch.softmax(out_nobias, dim=-1)
    assert float((p_with - p_without).abs().max().item()) < 1e-6


def test_qwen4_partial_rope_torch_resident_cache_pos_262143_parity() -> None:
    torch = pytest.importorskip("torch")
    fx = make_qwen4_partial_rope_torch_fixture()
    assert isinstance(fx.cache.q_e8, torch.Tensor)
    assert isinstance(fx.cache.scales_f16, torch.Tensor)

    out, meta = score_a3_folded_triton(
        fx.q_post,
        fx.cache,
        fx.mu_k,
        fx.positions,
        fx.config,
        tf=fx.tf,
        fallback_to_reference=True,
        include_nope_const_bias=True,
        return_telemetry=True,
    )
    assert isinstance(out, torch.Tensor)
    assert meta["backend"] == "reference_cpu"
    assert meta["mode"] == "partial_rope"
    max_abs = float(np.max(np.abs(out.detach().cpu().numpy() - fx.ref_logits_np)))
    assert max_abs < 5e-6, f"Qwen4 Partial-RoPE pos=262,143 parity drift {max_abs:.3e} >= 5e-6"


def test_gapped_paged_positions_exactness_and_triton_contiguity_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    import kvlink.prokv_e8p as prokv_mod
    import kvlink.prokv_e8p_triton as triton_mod

    gapped = [0, 7, 99, 4096]
    fx = make_qwen4_gapped_paged_kv_fixture(positions=gapped)

    # Contiguous positions accepted; gapped positions rejected fail-closed across list / ndarray / torch.Tensor
    assert triton_mod._resolve_pos_offset([100, 101, 102, 103]) == 100
    assert triton_mod._resolve_pos_offset(torch.tensor([100, 101, 102, 103], dtype=torch.int64)) == 100
    for pos_obj in (gapped, np.asarray(gapped, dtype=np.int64), torch.tensor(gapped, dtype=torch.int64)):
        with pytest.raises(ValueError, match="non_contiguous_positions_require_reference_or_gather"):
            triton_mod._resolve_pos_offset(pos_obj)

        out, meta = score_a3_folded_triton(
            fx.q_post,
            fx.cache,
            fx.mu_k,
            pos_obj,
            fx.config,
            tf=fx.tf,
            fallback_to_reference=True,
            include_nope_const_bias=True,
            return_telemetry=True,
        )
        assert isinstance(out, torch.Tensor)
        assert meta["backend"] == "reference_cpu"
        max_abs = float(np.max(np.abs(out.detach().cpu().numpy() - fx.ref_logits_np)))
        assert max_abs < 5e-6, f"Gapped paged KV parity drift {max_abs:.3e} >= 5e-6"

    # Simulate SM120 CUDA dispatch raising non_contiguous_positions_require_reference_or_gather
    monkeypatch.setattr(prokv_mod, "_is_cuda_tensor", lambda _x: True)
    monkeypatch.setattr(prokv_mod, "triton_sm120_available", lambda: True)
    monkeypatch.setattr(
        triton_mod,
        "get_keyed2r_ut_cuda",
        lambda tf_obj, _dev: torch.from_numpy(tf_obj.U_T).to(torch.float32),
    )

    def _raise_gapped(*_args, **_kwargs):
        raise ValueError("non_contiguous_positions_require_reference_or_gather")

    monkeypatch.setattr(triton_mod, "launch_a3_folded_triton_scores", _raise_gapped)

    out_fb, meta_fb = prokv_mod.score_a3_folded_triton(
        fx.q_post,
        fx.cache,
        fx.mu_k,
        gapped,
        fx.config,
        tf=fx.tf,
        fallback_to_reference=True,
        include_nope_const_bias=True,
        return_telemetry=True,
    )
    assert meta_fb["backend"] == "reference_cpu"
    assert meta_fb["reason"] == "non_contiguous_positions_require_reference_or_gather"
    assert float(np.max(np.abs(out_fb.detach().cpu().numpy() - fx.ref_logits_np))) < 5e-6

    with pytest.raises(ValueError, match="non_contiguous_positions_require_reference_or_gather"):
        prokv_mod.score_a3_folded_triton(
            fx.q_post,
            fx.cache,
            fx.mu_k,
            gapped,
            fx.config,
            tf=fx.tf,
            fallback_to_reference=False,
        )


def test_launch_a3_folded_triton_multi_device_and_bad_lut_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    import kvlink.prokv_e8p_triton as triton_mod

    orig_is_tensor = torch.is_tensor
    monkeypatch.setattr(torch, "is_tensor", lambda x: isinstance(x, FakeCudaTensor) or orig_is_tensor(x))

    cfg = ProKvE8pConfig.igor_nope(head_dim=128)
    row_bytes = (cfg.head_dim // 8 // 4) * 9  # 36 bytes for D=128

    q_f = FakeCudaTensor((2, 4, 128), torch.float32, device="cuda:0")
    q_r = FakeCudaTensor((2, 4, 128), torch.float32, device="cuda:0")
    mu = FakeCudaTensor((2, 128), torch.float32, device="cuda:0")
    e8_packed = FakeCudaTensor((2, 16, row_bytes), torch.uint8, device="cuda:0")
    scales = FakeCudaTensor((2, 16), torch.float16, device="cuda:0")

    # Multi-GPU device mismatch on any input tensor must fail closed
    mu_gpu1 = FakeCudaTensor((2, 128), torch.float32, device="cuda:1")
    with pytest.raises(ValueError, match="device mismatch"):
        triton_mod.launch_a3_folded_triton_scores(q_f, q_r, mu_gpu1, e8_packed, scales, 0, cfg)

    scales_gpu1 = FakeCudaTensor((2, 16), torch.float16, device="cuda:1")
    with pytest.raises(ValueError, match="device mismatch"):
        triton_mod.launch_a3_folded_triton_scores(q_f, q_r, mu, e8_packed, scales_gpu1, 0, cfg)

    # Caller-supplied abs_2c_packed validation: CPU / wrong device / wrong dtype / truncated numel
    bad_luts = [
        FakeCudaTensor((1024,), torch.int32, device="cpu", is_cuda=False),
        FakeCudaTensor((1024,), torch.int32, device="cuda:1", is_cuda=True),
        FakeCudaTensor((1024,), torch.int64, device="cuda:0", is_cuda=True),
        FakeCudaTensor((512,), torch.int32, device="cuda:0", is_cuda=True),
    ]
    for bad_lut in bad_luts:
        with pytest.raises(ValueError, match="abs_2c_packed"):
            triton_mod.launch_a3_folded_triton_scores(
                q_f, q_r, mu, e8_packed, scales, 0, cfg, abs_2c_packed=bad_lut
            )

    # AST-verify multi-GPU context guard `with torch.cuda.device(device):` is present in launcher
    triton_src = (REPO_ROOT / "kvlink" / "prokv_e8p_triton.py").read_text(encoding="utf-8")
    tree = ast.parse(triton_src)
    launch_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "launch_a3_folded_triton_scores"
    )
    has_cuda_device_ctx = any(
        isinstance(node, ast.With)
        and any("torch.cuda.device" in ast.unparse(item.context_expr) for item in node.items)
        for node in ast.walk(launch_fn)
    )
    assert has_cuda_device_ctx, "launch_a3_folded_triton_scores must wrap launch in `with torch.cuda.device(device):`"


def test_igor_prokv_arm_optin_ondevice_finiteness_and_platoear_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    arm_mod = _load_module("prokv_e8p_arm_rc", OVERLAY_DIR / "prokv_e8p_arm.py")
    overlay_mod = _load_module("sglang_igor_direct_audio_overlay_rc", OVERLAY_DIR / "sglang_igor_direct_audio_overlay.py")

    # Default OFF gate
    monkeypatch.delenv("KVDECK_PROKV_E8P", raising=False)
    assert not arm_mod.is_prokv_e8p_enabled()
    assert arm_mod.install_prokv_e8p_arm_if_opted_in() is None

    # Opt-in ON with real torch-resident cache + verify _validate_inputs never calls .cpu() / .numpy() on Tensor
    monkeypatch.setenv("KVDECK_PROKV_E8P", "1")
    fx = make_igor_nope_torch_fixture()
    arm = arm_mod.IgorProKvE8pArm.for_igor_nope(enabled=True)

    arm_src = (OVERLAY_DIR / "prokv_e8p_arm.py").read_text(encoding="utf-8")
    assert ".cpu()" not in arm_src and ".numpy()" not in arm_src, (
        "_validate_inputs must check tensor finiteness on-device via torch.isfinite(...).all().item()"
    )

    assert arm._validate_inputs(fx.q_post, fx.mu_k, fx.cache) is None
    q_bad = fx.q_post.clone()
    q_bad[0, 0, 0] = float("inf")
    assert arm._validate_inputs(q_bad, fx.mu_k, fx.cache) == "non_finite_query"

    out = arm.score_logits(fx.q_post, fx.cache, fx.mu_k, pos_offset=fx.positions)
    assert isinstance(out, torch.Tensor)
    assert torch.isfinite(out).all()
    assert arm.telemetry.calls_prokv == 1

    # PlatoEar oversized payload bounds enforced BEFORE base64.b64decode
    def _boom(*_a, **_kw):
        raise AssertionError("base64.b64decode must not run on oversized payload")

    monkeypatch.setattr(overlay_mod.base64, "b64decode", _boom)
    too_many_tokens, too_many_bytes = make_oversized_platoear_payloads()
    with pytest.raises(ValueError, match="num_tokens"):
        overlay_mod.decode_precomputed_embeddings_payload(too_many_tokens, max_num_tokens=32)

    monkeypatch.setenv("IGOR_PLATOEAR_MAX_TOKENS", "32")
    monkeypatch.setenv("IGOR_PLATOEAR_MAX_B64_BYTES", "32")
    with pytest.raises(ValueError, match="exceeds maximum allowed"):
        overlay_mod.decode_precomputed_embeddings_payload(too_many_bytes)


def test_zero_eager_import_hygiene_and_no_private_paths() -> None:
    code = (
        "import sys, kvlink\n"
        "for m in ('torch', 'triton', 'numpy'):\n"
        "    assert m not in sys.modules, f'eager {m} on import kvlink'\n"
        "import kvlink.prokv_e8p_triton\n"
        "for m in ('torch', 'triton', 'numpy'):\n"
        "    assert m not in sys.modules, f'eager {m} on import kvlink.prokv_e8p_triton'\n"
        "import kvlink.prokv_e8p\n"
        "for m in ('torch', 'triton'):\n"
        "    assert m not in sys.modules, f'eager {m} on import kvlink.prokv_e8p'\n"
        "print('ZERO_EAGER_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_EAGER_OK" in proc.stdout

    # Public test & fixture hygiene: zero hardcoded private weight mounts
    private_prefix = "/" + "mnt" + "/" + "weights"
    for p in (
        Path(__file__),
        REPO_ROOT / "tests" / "fixtures" / "kvlink_real_contract_fixtures.py",
    ):
        assert private_prefix not in p.read_text(encoding="utf-8"), f"Hardcoded private path in {p}"


def test_t241c_pos_offset_uint8_int8_wrap_around_rejected() -> None:
    torch = pytest.importorskip("torch")
    import kvlink.prokv_e8p_triton as triton_mod

    # Wrapping uint8 / int8 tensors MUST NOT silently pass contiguity via modulo arithmetic
    for bad_pos in (
        torch.tensor([254, 255, 0, 1], dtype=torch.uint8),
        torch.tensor([126, 127, -128, -127], dtype=torch.int8),
        np.asarray([254, 255, 0, 1], dtype=np.uint8),
        np.asarray([126, 127, -128, -127], dtype=np.int8),
    ):
        with pytest.raises(ValueError, match="non_contiguous_positions_require_reference_or_gather"):
            triton_mod._resolve_pos_offset(bad_pos)

    # Valid non-wrapping narrow integer tensors still resolve cleanly
    assert triton_mod._resolve_pos_offset(torch.tensor([252, 253, 254, 255], dtype=torch.uint8)) == 252
    assert triton_mod._resolve_pos_offset(torch.tensor([124, 125, 126, 127], dtype=torch.int8)) == 124


def test_t241c_launch_shape_validation_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    import kvlink.prokv_e8p_triton as triton_mod

    orig_is_tensor = torch.is_tensor
    monkeypatch.setattr(torch, "is_tensor", lambda x: isinstance(x, FakeCudaTensor) or orig_is_tensor(x))

    cfg = ProKvE8pConfig.qwen4_partial_rope(head_dim=256, d_rope=64)
    row_bytes = (cfg.head_dim // 8 // 4) * 9  # 72 bytes for D=256

    q_f = FakeCudaTensor((2, 8, 256), torch.float32, device="cuda:0")
    q_r = FakeCudaTensor((2, 8, 256), torch.float32, device="cuda:0")
    mu = FakeCudaTensor((2, 256), torch.float32, device="cuda:0")
    e8_packed = FakeCudaTensor((2, 16, row_bytes), torch.uint8, device="cuda:0")
    scales = FakeCudaTensor((2, 16), torch.float16, device="cuda:0")

    # Mismatched q_raw / mu_k shapes must fail closed before RoPE alpha/beta construction
    for bad_q_raw in (
        FakeCudaTensor((2, 4, 256), torch.float32, device="cuda:0"),
        FakeCudaTensor((3, 8, 256), torch.float32, device="cuda:0"),
        FakeCudaTensor((2, 8, 128), torch.float32, device="cuda:0"),
    ):
        with pytest.raises(ValueError, match="q_raw shape"):
            triton_mod.launch_a3_folded_triton_scores(q_f, bad_q_raw, mu, e8_packed, scales, 0, cfg)

    for bad_mu in (
        FakeCudaTensor((4, 256), torch.float32, device="cuda:0"),
        FakeCudaTensor((2, 128), torch.float32, device="cuda:0"),
        FakeCudaTensor((2, 1, 256), torch.float32, device="cuda:0"),
    ):
        with pytest.raises(ValueError, match="mu_k shape"):
            triton_mod.launch_a3_folded_triton_scores(q_f, q_r, bad_mu, e8_packed, scales, 0, cfg)

    # Mismatched scales leading extents must fail closed
    for bad_scales in (
        FakeCudaTensor((3, 16), torch.float16, device="cuda:0"),
        FakeCudaTensor((33,), torch.float16, device="cuda:0"),
        FakeCudaTensor((1, 2, 16), torch.float16, device="cuda:0"),
    ):
        with pytest.raises(ValueError, match="scales"):
            triton_mod.launch_a3_folded_triton_scores(q_f, q_r, mu, e8_packed, bad_scales, 0, cfg)

    # Mismatched e8_codes_or_packed leading extents (vs H_kv, T) must fail closed
    for bad_e8 in (
        FakeCudaTensor((2, 15, row_bytes), torch.uint8, device="cuda:0"),
        FakeCudaTensor((3, 16, row_bytes), torch.uint8, device="cuda:0"),
        FakeCudaTensor((30, row_bytes), torch.uint8, device="cuda:0"),
        FakeCudaTensor((1, 2, 16, row_bytes), torch.uint8, device="cuda:0"),
    ):
        with pytest.raises(ValueError, match="e8_codes_or_packed leading shape"):
            triton_mod.launch_a3_folded_triton_scores(q_f, q_r, mu, bad_e8, scales, 0, cfg)


def test_t241c_262k_memory_budget_prokv_mean_and_packed_e8p_meta() -> None:
    torch = pytest.importorskip("torch")

    # ProKvMeanState footprint <= 64 KiB across 28L x 8 KV heads x D=128 FP16 (56 KiB)
    cfg_igor = ProKvE8pConfig.igor_nope(head_dim=128)
    mean_28l = ProKvMeanState(mu_k=np.zeros((28, 8, 128), dtype=np.float16), config=cfg_igor)
    assert mean_28l.byte_size == 56 * 1024
    assert mean_28l.byte_size <= 64 * 1024

    # Qwen4-35B 10 Global layers x 2 KV heads x D=256 FP16 (10 KiB <= 64 KiB)
    cfg_qwen4 = ProKvE8pConfig.qwen4_partial_rope(head_dim=256, d_rope=64)
    mean_qwen4 = ProKvMeanState(mu_k=np.zeros((10, 2, 256), dtype=np.float16), config=cfg_qwen4)
    assert mean_qwen4.byte_size == 10 * 1024
    assert mean_qwen4.byte_size <= 64 * 1024

    # Zero-RAM meta-device assertion: packed E8P-18b + FP16 scales <= 40 MiB per layer at T=262,144
    t_262k = 262_144
    for h_kv, head_dim in ((2, 256), (4, 128)):
        row_bytes = (head_dim // 8 // 4) * 9
        packed_meta = torch.empty((h_kv, t_262k, row_bytes), dtype=torch.uint8, device="meta")
        scales_meta = torch.empty((h_kv, t_262k), dtype=torch.float16, device="meta")
        total_bytes = packed_meta.numel() * packed_meta.element_size() + scales_meta.numel() * scales_meta.element_size()
        assert total_bytes <= 40 * 1024 * 1024, (
            f"Packed E8P-18b + scales at T={t_262k} (H_kv={h_kv}, D={head_dim}) = {total_bytes / (1024**2):.2f} MiB > 40 MiB"
        )
