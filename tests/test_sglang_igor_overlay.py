# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for the stock-SGLang Igor Direct Neural Audio overlay."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


OVERLAY_DIR = Path(__file__).resolve().parent.parent / "backends" / "sglang_igor_overlay"
OVERLAY_PY = OVERLAY_DIR / "sglang_igor_direct_audio_overlay.py"
SITECUSTOMIZE_PY = OVERLAY_DIR / "sitecustomize.py"


def _load_overlay_module():
    torch = pytest.importorskip("torch")
    assert torch is not None
    spec = importlib.util.spec_from_file_location("sglang_igor_direct_audio_overlay", OVERLAY_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_overlay_files_exist_and_compile() -> None:
    assert OVERLAY_PY.is_file()
    assert SITECUSTOMIZE_PY.is_file()
    for p in (OVERLAY_PY, SITECUSTOMIZE_PY):
        compile(p.read_text(encoding="utf-8"), str(p), "exec")


def test_audio_digest_collision_resistance_and_roundtrip() -> None:
    torch = pytest.importorskip("torch")
    mod = _load_overlay_module()

    emb_a = torch.ones((12, mod.MUSE_GLIMMER_HIDDEN_SIZE), dtype=torch.bfloat16) * 0.25
    emb_b = torch.ones((12, mod.MUSE_GLIMMER_HIDDEN_SIZE), dtype=torch.bfloat16) * 0.50

    id_a1, hex_a1, h_a1 = mod.compute_precomputed_audio_digest(emb_a)
    id_a2, hex_a2, h_a2 = mod.compute_precomputed_audio_digest(emb_a.clone())
    id_b, hex_b, h_b = mod.compute_precomputed_audio_digest(emb_b)

    assert id_a1 == id_a2 and hex_a1 == hex_a2 and h_a1 == h_a2
    assert id_a1 != id_b and hex_a1 != hex_b and h_a1 != h_b
    assert h_a1 > 0 and h_b > 0

    payload = mod.encode_platoear_embeddings_b64(emb_a, enforce_unit_rms=False)
    uri = mod.encode_platoear_data_url(payload)
    assert mod.is_precomputed_audio_payload(payload)
    assert mod.is_precomputed_audio_payload(uri)
    assert not mod.is_precomputed_audio_payload("https://example.com/image.png")

    decoded = mod.decode_precomputed_embeddings_payload(uri)
    assert decoded.shape == emb_a.shape
    assert decoded.dtype == torch.bfloat16
    assert torch.equal(decoded, emb_a)
