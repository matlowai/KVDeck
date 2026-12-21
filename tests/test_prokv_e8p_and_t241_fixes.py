# SPDX-License-Identifier: Apache-2.0
"""Targeted regression tests for Table 241 (8 KVLink P1 fixes) & Table 232 (PRO-KV + E8P-18b / Keyed-2R)."""
from __future__ import annotations

import base64
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kvlink.prokv_e8p import (
    E8P_18B_CALIBRATED_ALPHA,
    KVB_FLAG_PROKV_MEAN,
    Keyed2RTransform,
    ProKvE8pConfig,
    ProKvMeanState,
    apply_rope_partial,
    compute_rope_cos_sin_exact,
    encode_prokv_e8p_residual,
    make_inv_freq_f64,
    score_a3_folded_reference,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OVERLAY_DIR = REPO_ROOT / "backends" / "sglang_igor_overlay"
FLARE_PKG_ROOT = REPO_ROOT / "backends" / "flare"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_node(script: str) -> dict:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


# =============================================================================
# Part 1: Table 241 — All 8 Verified KVLink P1 Fixes
# =============================================================================

def test_t241_p01_1_missing_num_tokens_raises_value_error() -> None:
    pytest.importorskip("torch")
    mod = _load_module("sglang_igor_direct_audio_overlay", OVERLAY_DIR / "sglang_igor_direct_audio_overlay.py")
    bad_url = f"{mod.PLATOEAR_DATA_URL_PREFIX}hidden_size=6656;base64,AAAA"
    with pytest.raises(ValueError, match="num_tokens"):
        mod.parse_platoear_data_url(bad_url)
    with pytest.raises(ValueError, match="num_tokens"):
        mod.decode_precomputed_embeddings_payload({"precomputed_embeddings_b64": "AAAA"})


def test_t241_p01_2_platoear_upper_bounds_enforced_before_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    mod = _load_module("sglang_igor_direct_audio_overlay", OVERLAY_DIR / "sglang_igor_direct_audio_overlay.py")

    def _boom(*_a, **_kw):
        raise AssertionError("base64.b64decode must not run on oversized payload")

    monkeypatch.setattr(mod.base64, "b64decode", _boom)
    with pytest.raises(ValueError, match="num_tokens"):
        mod.decode_precomputed_embeddings_payload(
            {"num_tokens": 999_999, "hidden_size": 6656, "precomputed_embeddings_b64": "AA=="},
            max_num_tokens=16,
        )

    monkeypatch.setenv("IGOR_PLATOEAR_MAX_TOKENS", "32")
    monkeypatch.setenv("IGOR_PLATOEAR_MAX_B64_BYTES", "16")
    with pytest.raises(ValueError, match="exceeds maximum allowed"):
        mod.decode_precomputed_embeddings_payload(
            {"num_tokens": 1, "hidden_size": 6656, "precomputed_embeddings_b64": "A" * 64},
        )


def test_t241_p04_1_and_p04_2_localonly_active_swipe_does_not_fall_through() -> None:
    res = _run_node(
        """
        import { resolveForkTurnCount, resolveStoredTurnId } from './studio_v2/modules/message_actions.js';
        const serverTurns = [{ id: 'turn_1' }, { id: 'turn_2' }];
        const rows = [
          { role: 'user', content: 'hi', serverTurnId: 'turn_1' },
          {
            role: 'assistant',
            serverTurnId: 'turn_2',
            activeSwipe: 1,
            swipes: [
              { content: 'v1', serverTurnId: 'turn_2', localOnly: false },
              { content: 'v2 local', localOnly: true },
            ],
          },
        ];
        const forkLocal = resolveForkTurnCount(rows, 1, serverTurns);
        const idLocal = resolveStoredTurnId(rows, 1, serverTurns);
        rows[1].activeSwipe = 0;
        const forkServer = resolveForkTurnCount(rows, 1, serverTurns);
        const idServer = resolveStoredTurnId(rows, 1, serverTurns);
        console.log(JSON.stringify({ forkLocal, idLocal, forkServer, idServer }));
        """
    )
    assert res["forkLocal"] is None
    assert res["idLocal"] == ""
    assert res["forkServer"] == 2
    assert res["idServer"] == "turn_2"


def test_t241_p05_1_voice_stage_optional_chaining() -> None:
    app_js = (REPO_ROOT / "studio_v2" / "app.js").read_text(encoding="utf-8")
    assert "voiceStage.exitVoiceMode(" not in app_js
    assert app_js.count("voiceStage?.exitVoiceMode?.()") >= 2
    subprocess.run(["node", "--check", str(REPO_ROOT / "studio_v2" / "app.js")], check=True)


def test_t241_p05_2_sdk_serializers_guard_non_finite_max_tokens() -> None:
    res = _run_node(
        """
        import {
          serializeAbRun,
          serializeArenaStreamTurn,
          serializeArenaStreamRace,
        } from './studio_v2/modules/sdk_serializers.js';
        const abBad = serializeAbRun({ prompt: 'p', max_tokens: 'not-a-number' });
        const abInf = serializeAbRun({ prompt: 'p', max_tokens: Infinity });
        const abLow = serializeAbRun({ prompt: 'p', max_tokens: '1024' });
        const turnBad = serializeArenaStreamTurn({ message: 'm', max_tokens: 'NaN' });
        const raceBad = serializeArenaStreamRace({ max_tokens: 'oops' });
        console.log(JSON.stringify({
          abBadJson: JSON.stringify(abBad),
          abBad: abBad.max_tokens,
          abInf: abInf.max_tokens,
          abLow: abLow.max_tokens,
          turnBad: turnBad.max_tokens,
          raceBad: raceBad.max_tokens,
        }));
        """
    )
    assert '"max_tokens":null' not in res["abBadJson"]
    assert res["abBad"] == 262144
    assert res["abInf"] == 262144
    assert res["abLow"] == 65536
    assert res["turnBad"] == 262144
    assert res["raceBad"] == 262144


def test_t241_p06_1_and_p06_2_spatial_lens_seq_guard_and_standalone_clear() -> None:
    lens_js = (REPO_ROOT / "tools" / "spatial_lens" / "app.js").read_text(encoding="utf-8")
    subprocess.run(["node", "--check", str(REPO_ROOT / "tools" / "spatial_lens" / "app.js")], check=True)

    # Verify P06#1: expectedSeq !== this._healthSeq check appears BEFORE mutating this.bricks / workspaceBound
    h_start = lens_js.index("async hydrateFromStudioStateReadOnly(")
    h_end = lens_js.index("async checkHeliosHealth()", h_start)
    hydrate_body = lens_js[h_start:h_end]
    seq_pos = hydrate_body.index("expectedSeq !== this._healthSeq")
    bricks_pos = hydrate_body.index("this.bricks = nextBricks")
    bound_pos = hydrate_body.index("this.workspaceBound = true")
    assert seq_pos < bricks_pos < bound_pos
    assert "this.hydrateFromStudioStateReadOnly(seq)" in lens_js

    # Verify P06#2: standalone losing backend health clears stale bricks (no `!this.standalone` guard)
    c_start = lens_js.index("async checkHeliosHealth()")
    c_end = lens_js.index("async fetchGpuVramMap()", c_start)
    check_body = lens_js[c_start:c_end]
    assert "if (!this.workspaceBound && !this.standalone)" not in check_body
    assert "if (!this.workspaceBound) {" in check_body


# =============================================================================
# Part 2: Table 232 — PRO-KV + E8P-18b / Keyed-2R A3_folded & Integrations
# =============================================================================

@pytest.mark.parametrize(
    "cfg,h_kv,g_gqa",
    [
        (ProKvE8pConfig.igor_nope(head_dim=128), 2, 8),
        (ProKvE8pConfig.qwen4_partial_rope(head_dim=256, d_rope=64), 2, 8),
        (ProKvE8pConfig.full_rope(head_dim=128), 4, 2),
    ],
)
def test_t232_a3_folded_exact_bit_equivalence_at_pos_262143(
    cfg: ProKvE8pConfig, h_kv: int, g_gqa: int
) -> None:
    rng = np.random.default_rng(232 + cfg.head_dim + cfg.d_rope)
    t_len = 64
    pos_offset = 262144 - t_len  # Covers positions 262,080..262,143!
    d = cfg.head_dim

    mu_true = rng.standard_normal((h_kv, 1, d)).astype(np.float32) * 1.5
    k_pre = mu_true + rng.standard_normal((h_kv, t_len, d)).astype(np.float32) * 0.8
    q_post = rng.standard_normal((h_kv, g_gqa, d)).astype(np.float32)
    mu_k = np.mean(k_pre[:, :32, :], axis=1).astype(np.float16).astype(np.float32)

    tf = Keyed2RTransform(d, cfg.key)
    cache = encode_prokv_e8p_residual(k_pre, mu_k, pos_offset, cfg, tf=tf)
    r_hat_post = cache.decode_residuals(tf=tf)

    # Explicit ground-truth reference: <q, r_hat_post + R_partial(pos) mu_k> / sqrt(D)
    if cfg.d_rope > 0:
        inv_f = make_inv_freq_f64(cfg.d_rope, cfg.rope_theta)
        pos = np.arange(pos_offset, pos_offset + t_len, dtype=np.int64)
        cos_t, sin_t = compute_rope_cos_sin_exact(pos, inv_f)
        off_true = apply_rope_partial(
            np.broadcast_to(mu_k[:, None, :], (h_kv, t_len, d)),
            cos_t[None, :, :],
            sin_t[None, :, :],
            cfg.d_rope,
        )
    else:
        off_true = np.broadcast_to(mu_k[:, None, :], (h_kv, t_len, d))

    ref_logits = np.einsum("hgd,htd->hgt", q_post, r_hat_post + off_true) * np.float32(1.0 / math.sqrt(float(d)))
    a3f_logits = score_a3_folded_reference(
        q_post, cache, mu_k, pos_offset, cfg, tf=tf, include_nope_const_bias=True
    )

    max_abs = float(np.max(np.abs(a3f_logits - ref_logits)))
    assert max_abs < 5e-6, f"mode={cfg.mode} max_abs={max_abs:.3e} >= 5e-6 at pos=262,143"


def test_t232_nope_softmax_shift_invariance_zero_trig() -> None:
    cfg = ProKvE8pConfig.igor_nope(head_dim=128)
    rng = np.random.default_rng(777)
    h_kv, g_gqa, t_len, d = 2, 8, 48, 128
    mu_true = rng.standard_normal((h_kv, 1, d)).astype(np.float32) * 2.0
    k_pre = mu_true + rng.standard_normal((h_kv, t_len, d)).astype(np.float32) * 0.7
    q_post = rng.standard_normal((h_kv, g_gqa, d)).astype(np.float32)
    mu_k = np.mean(k_pre, axis=1).astype(np.float16).astype(np.float32)

    cache = encode_prokv_e8p_residual(k_pre, mu_k, pos_offset=200000, config=cfg)
    logits_with_bias = score_a3_folded_reference(
        q_post, cache, mu_k, pos_offset=200000, config=cfg, include_nope_const_bias=True
    )
    logits_no_bias = score_a3_folded_reference(
        q_post, cache, mu_k, pos_offset=200000, config=cfg, include_nope_const_bias=False
    )

    def _softmax(x: np.ndarray) -> np.ndarray:
        z = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=-1, keepdims=True)

    p_with = _softmax(logits_with_bias)
    p_without = _softmax(logits_no_bias)
    assert float(np.max(np.abs(p_with - p_without))) < 1e-6


def test_t232_prokv_mean_state_serialization_and_56kib_footprint() -> None:
    cfg = ProKvE8pConfig.full_rope(head_dim=128)
    rng = np.random.default_rng(19)
    mu_28l = rng.standard_normal((28, 8, 128)).astype(np.float16)
    state = ProKvMeanState(mu_k=mu_28l, config=cfg)
    assert state.byte_size == 28 * 8 * 128 * 2 == 57344  # Exact 56.0 KiB!

    rt_dict = ProKvMeanState.from_dict(state.to_dict())
    assert np.array_equal(rt_dict.mu_k, state.mu_k)
    assert rt_dict.config.alpha == pytest.approx(E8P_18B_CALIBRATED_ALPHA)

    rt_bytes = ProKvMeanState.from_bytes(state.to_bytes())
    assert np.array_equal(rt_bytes.mu_k, state.mu_k)

    rt_st = ProKvMeanState.from_safetensors_metadata(state.to_safetensors_metadata())
    assert np.array_equal(rt_st.mu_k, state.mu_k)

    # Tamper detection
    bad_blob = bytearray(state.to_bytes())
    bad_blob[20] ^= 0xFF
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ProKvMeanState.from_bytes(bytes(bad_blob))


def test_t232_sglang_igor_prokv_arm_neutral_and_optin_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    arm_mod = _load_module("prokv_e8p_arm", OVERLAY_DIR / "prokv_e8p_arm.py")
    monkeypatch.delenv("KVDECK_PROKV_E8P", raising=False)
    assert not arm_mod.is_prokv_e8p_enabled()
    assert arm_mod.install_prokv_e8p_arm_if_opted_in() is None

    rng = np.random.default_rng(42)
    h_kv, g_gqa, t_len, d = 2, 8, 16, 128
    k_pre = rng.standard_normal((h_kv, t_len, d)).astype(np.float32)
    mu_k = np.mean(k_pre, axis=1).astype(np.float16).astype(np.float32)
    q_post = rng.standard_normal((h_kv, g_gqa, d)).astype(np.float32)

    stock_calls = []

    def _stock_fallback(q, cache, mu, pos_offset=0):
        stock_calls.append(pos_offset)
        return np.zeros((h_kv, g_gqa, t_len), dtype=np.float32)

    # Default OFF -> falls back to stock without touching PRO-KV
    arm_off = arm_mod.IgorProKvE8pArm.for_igor_nope()
    cache = arm_off.encode_keys(k_pre, mu_k, pos_offset=0)
    out_off = arm_off.score_logits(q_post, cache, mu_k, pos_offset=0, stock_attn_fn=_stock_fallback)
    assert out_off.shape == (h_kv, g_gqa, t_len)
    assert len(stock_calls) == 1
    assert arm_off.telemetry.calls_prokv == 0
    assert arm_off.telemetry.fallback_reasons["disabled"] == 1

    # Opt-in ON -> executes A3_folded cleanly, and falls back on bad shape / NaN
    monkeypatch.setenv("KVDECK_PROKV_E8P", "1")
    assert arm_mod.is_prokv_e8p_enabled()
    arm_on = arm_mod.IgorProKvE8pArm.for_igor_nope()
    out_on = arm_on.score_logits(q_post, cache, mu_k, pos_offset=0, stock_attn_fn=_stock_fallback)
    assert out_on.shape == (h_kv, g_gqa, t_len)
    assert np.isfinite(out_on).all()
    assert arm_on.telemetry.calls_prokv == 1

    q_nan = q_post.copy()
    q_nan[0, 0, 0] = np.nan
    arm_on.score_logits(q_nan, cache, mu_k, pos_offset=0, stock_attn_fn=_stock_fallback)
    assert arm_on.telemetry.fallback_reasons["non_finite_query"] == 1


def test_t232_flare_bridge_metadata_roundtrip_and_dekker_terms() -> None:
    if str(FLARE_PKG_ROOT) not in sys.path:
        sys.path.insert(0, str(FLARE_PKG_ROOT))
    from kvlink_flare_adapter.prokv_e8p_bridge import (
        attach_prokv_mean_header,
        dekker_fma_rope_phase_terms,
        extract_prokv_mean_header,
        fold_query_for_keyed2r,
    )

    cfg = ProKvE8pConfig.qwen4_partial_rope(head_dim=256, d_rope=64)
    rng = np.random.default_rng(101)
    mu_qwen4 = rng.standard_normal((10, 2, 256)).astype(np.float16)  # 10 KiB for 10 QSA layers
    meta, flags = attach_prokv_mean_header({"existing": "ok"}, mu_qwen4, cfg, existing_flags=0x01)
    assert (flags & KVB_FLAG_PROKV_MEAN) == KVB_FLAG_PROKV_MEAN
    assert (flags & 0x01) == 0x01
    assert meta["existing"] == "ok"

    recovered = extract_prokv_mean_header(meta, flags=flags)
    assert recovered is not None
    assert recovered.byte_size == 10 * 2 * 256 * 2 == 10240
    assert np.array_equal(recovered.mu_k, mu_qwen4)
    assert extract_prokv_mean_header(meta, flags=0) is None

    # Orthogonal query fold preserves L2 norm
    q = rng.standard_normal((2, 8, 256)).astype(np.float32)
    q_rot = fold_query_for_keyed2r(q, head_dim=256)
    assert q_rot.shape == q.shape
    assert np.allclose(np.linalg.norm(q_rot, axis=-1), np.linalg.norm(q, axis=-1), rtol=1e-5, atol=1e-5)

    # Dekker FMA phase terms at pos=262,143 match FP64 reference to < 1e-6
    terms = dekker_fma_rope_phase_terms(262143, block_r=16, d_rope=64, rope_theta=1_000_000.0)
    inv_f = make_inv_freq_f64(64, 1_000_000.0)
    ref_cos, ref_sin = compute_rope_cos_sin_exact(np.array([262143], dtype=np.int64), inv_f)
    assert float(np.max(np.abs(terms.cos_base - ref_cos[0]))) < 1e-6
    assert float(np.max(np.abs(terms.sin_base - ref_sin[0]))) < 1e-6
    assert terms.step_table_bytes == 16 * 32 * 4 * 2 == 4096


# =============================================================================
# Part 3: Table 232b — Real SM120 Triton Kernel AST, Lazy-Import & CPU Contracts
# =============================================================================

def test_t232b_prokv_e8p_triton_ast_kernels_and_loc_budgets() -> None:
    import ast
    import inspect

    triton_path = REPO_ROOT / "kvlink" / "prokv_e8p_triton.py"
    prokv_path = REPO_ROOT / "kvlink" / "prokv_e8p.py"
    triton_src = triton_path.read_text(encoding="utf-8")
    prokv_src = prokv_path.read_text(encoding="utf-8")
    assert len(triton_src.splitlines()) <= 380, f"prokv_e8p_triton.py exceeded 380 LOC: {len(triton_src.splitlines())}"
    assert len(prokv_src.splitlines()) <= 480, f"prokv_e8p.py exceeded 480 LOC: {len(prokv_src.splitlines())}"

    tree = ast.parse(triton_src, filename=str(triton_path))

    # Zero top-level eager torch / triton / numpy imports
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in {"torch", "triton", "numpy"}
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in {"torch", "triton", "numpy"}

    # Both real @triton.jit kernels must exist at module top level
    jit_fns = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Attribute)
                    and isinstance(dec.value, ast.Name)
                    and dec.value.id == "triton"
                    and dec.attr == "jit"
                ):
                    jit_fns[node.name] = node
    assert "_a3_folded_nope_qk_kernel" in jit_fns
    assert "_a3_folded_partrope_qk_kernel" in jit_fns

    # Exact public launcher API signature
    import kvlink.prokv_e8p_triton as triton_mod

    sig = inspect.signature(triton_mod.launch_a3_folded_triton_scores)
    params = list(sig.parameters.keys())
    expected_prefix = [
        "q_folded",
        "q_raw",
        "mu_k",
        "e8_codes_or_packed",
        "scales",
        "positions",
        "config",
        "inv_freq",
        "include_nope_const_bias",
    ]
    assert params[: len(expected_prefix)] == expected_prefix
    assert sig.parameters["inv_freq"].default is None
    assert sig.parameters["include_nope_const_bias"].default is False


def test_t232b_zero_eager_torch_triton_numpy_import_hygiene() -> None:
    code = (
        "import sys, kvlink\n"
        "for m in ('torch', 'triton', 'numpy'):\n"
        "    assert m not in sys.modules, f'eager {m} on import kvlink!'\n"
        "import kvlink.prokv_e8p_triton\n"
        "for m in ('torch', 'triton', 'numpy'):\n"
        "    assert m not in sys.modules, f'eager {m} on import kvlink.prokv_e8p_triton!'\n"
        "import kvlink.prokv_e8p\n"
        "for m in ('torch', 'triton'):\n"
        "    assert m not in sys.modules, f'eager {m} on import kvlink.prokv_e8p!'\n"
        "print('HYGIENE_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HYGIENE_OK" in proc.stdout


def test_t232b_triton_cpu_fallback_telemetry_and_strict_error() -> None:
    from kvlink.prokv_e8p import score_a3_folded_triton
    import kvlink.prokv_e8p_triton as triton_mod

    rng = np.random.default_rng(2320)
    for cfg in (
        ProKvE8pConfig.igor_nope(head_dim=128),
        ProKvE8pConfig.qwen4_partial_rope(head_dim=256, d_rope=64),
        ProKvE8pConfig.full_rope(head_dim=128),
    ):
        h_kv, g_gqa, t_len, d = 2, 4, 32, cfg.head_dim
        k_pre = rng.standard_normal((h_kv, t_len, d)).astype(np.float32)
        mu_k = np.mean(k_pre, axis=1).astype(np.float16).astype(np.float32)
        q_post = rng.standard_normal((h_kv, g_gqa, d)).astype(np.float32)
        cache = encode_prokv_e8p_residual(k_pre, mu_k, pos_offset=1024, config=cfg)

        ref = score_a3_folded_reference(q_post, cache, mu_k, 1024, cfg, include_nope_const_bias=True)
        out, meta = score_a3_folded_triton(
            q_post, cache, mu_k, 1024, cfg,
            fallback_to_reference=True,
            include_nope_const_bias=True,
            return_telemetry=True,
        )
        assert meta["backend"] == "reference_cpu"
        assert meta["mode"] == cfg.mode
        assert np.array_equal(out, ref)

        with pytest.raises(RuntimeError, match="unavailable"):
            score_a3_folded_triton(q_post, cache, mu_k, 1024, cfg, fallback_to_reference=False)

    # Non-CUDA inputs rejected cleanly by direct Triton launcher
    torch = pytest.importorskip("torch")
    cfg = ProKvE8pConfig.igor_nope(head_dim=128)
    z = torch.zeros((2, 4, 128), dtype=torch.float32)
    with pytest.raises(ValueError, match="CUDA"):
        triton_mod.launch_a3_folded_triton_scores(
            z, z, torch.zeros((2, 128)), torch.zeros((2, 16, 128)), torch.ones((2, 16)), 0, cfg
        )

    # Verify deferred @triton.jit binding produces real Triton JITFunctions when triton is installed
    triton = pytest.importorskip("triton")
    triton_mod._ensure_triton_compiled()
    assert isinstance(triton_mod._a3_folded_nope_qk_kernel, triton.runtime.jit.JITFunction)
    assert isinstance(triton_mod._a3_folded_partrope_qk_kernel, triton.runtime.jit.JITFunction)
    assert "IS_PACKED" in triton_mod._a3_folded_nope_qk_kernel.arg_names
    assert "HALF_ROPE" in triton_mod._a3_folded_partrope_qk_kernel.arg_names
