"""Unit tests for `Mistral5NoPeGDPAdapter` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`).

Verifies:
  - Zero eager `torch` import on module load.
  - Registry & auto-resolution for `"mistral5"`, `"nemochonk"`, `"ncnano"`, and HF model IDs.
  - Exact NoPE + Sparse MQA + DSA (`topk=2048`) + 32-layer GDP (`24 x 64 x 128`) capabilities.
  - Zero-rotation identity `relocate_key_tensor` and `configure_from_hf` pattern parsing.
  - Optional PyTorch verification of order-invariant `jepa_gdn_ortho_sym_norm` over `(24, 64, 128)` GDP states.
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from kvlink.arch import (
    MISTRAL5_DSA_TOPK,
    MISTRAL5_GDP_HEAD_ELEMS,
    MISTRAL5_GDP_HEADS,
    MISTRAL5_HEAD_DIM,
    MISTRAL5_MTP_KV_BYTES_PER_PAGE,
    MISTRAL5_NUM_GLOBAL_LAYERS,
    MISTRAL5_NUM_RECURRENT_LAYERS,
    MISTRAL5_PAGE_TOKENS,
    MISTRAL5_PLAIN_KV_BYTES_PER_PAGE,
    Mistral5NoPeGDPAdapter,
    PositionalStrategy,
    StateStrategy,
    compose_recurrent_tensors,
    get_arch_adapter,
    list_arch_adapters,
    resolve_arch_adapter,
)
from kvlink.arch.mistral5_nope_gdp import MISTRAL5_HYBRID_LAYER_PATTERN

try:
    import torch

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


class TestMistral5NoPeGDPAdapterStdlib(unittest.TestCase):
    """Pure stdlib tests: zero torch/transformers dependency required."""

    def test_zero_eager_torch_import(self) -> None:
        repo_root = str(Path(__file__).resolve().parents[1])
        code = (
            "import sys; "
            "import kvlink.arch.mistral5_nope_gdp as m; "
            "from kvlink.arch.registry import resolve_arch_adapter; "
            "a = resolve_arch_adapter(model_id='mistralai/NemoChonk-Nano-95B-A7B-Preview'); "
            "assert isinstance(a, m.Mistral5NoPeGDPAdapter); "
            "assert 'torch' not in sys.modules, 'torch must not be eagerly imported'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")

    def test_registered_and_resolved_aliases(self) -> None:
        all_caps = list_arch_adapters()
        self.assertIn("mistral5_nope_gdp", all_caps)

        for alias in ("mistral5_nope_gdp", "mistral5", "nemochonk", "ncnano"):
            adapter = get_arch_adapter(alias)
            self.assertIsInstance(adapter, Mistral5NoPeGDPAdapter)

        for model_id in (
            "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "nemochonk-nano",
            "mistral5",
            "ncnano95a7b",
        ):
            adapter = resolve_arch_adapter(model_id=model_id)
            self.assertIsInstance(adapter, Mistral5NoPeGDPAdapter)

        cfg_resolved = resolve_arch_adapter(
            config={
                "model_type": "mistral5",
                "architectures": ["Mistral5ForConditionalGeneration"],
            }
        )
        self.assertIsInstance(cfg_resolved, Mistral5NoPeGDPAdapter)

    def test_capabilities_exact_geometry_and_defaults(self) -> None:
        adapter = Mistral5NoPeGDPAdapter()
        caps = adapter.capabilities()

        self.assertEqual(caps.arch_id, "mistral5_nope_gdp")
        self.assertEqual(caps.family, "mistral5")
        self.assertEqual(caps.positional_strategy, PositionalStrategy.NOPE)
        self.assertFalse(caps.needs_key_rotation)
        self.assertEqual(caps.rotary_dim, 0)
        self.assertEqual(caps.rope_theta, 0.0)
        self.assertEqual(caps.state_strategy, StateStrategy.GDN_RECURRENT)
        self.assertEqual(caps.page_tokens, MISTRAL5_PAGE_TOKENS)
        self.assertEqual(caps.head_dim, MISTRAL5_HEAD_DIM)
        self.assertEqual(caps.num_global_layers, MISTRAL5_NUM_GLOBAL_LAYERS)
        self.assertEqual(caps.num_local_layers, 0)
        self.assertEqual(caps.num_recurrent_layers, MISTRAL5_NUM_RECURRENT_LAYERS)
        self.assertEqual(caps.logical_layer_visits, 40)
        self.assertEqual(caps.kv_bytes_per_page, MISTRAL5_MTP_KV_BYTES_PER_PAGE)
        self.assertEqual(caps.chat_format, "mistral_tekken_v15")
        self.assertEqual(caps.thinking_open, "[THINK]")
        self.assertEqual(caps.thinking_close, "[/THINK]")
        self.assertEqual(caps.default_compose_mode, "jepa_gdn_ortho_sym_norm")
        self.assertEqual(
            caps.sampling_defaults,
            {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.005},
        )
        self.assertEqual(caps.supported_backends, ("helios",))
        self.assertEqual(MISTRAL5_DSA_TOPK, 2048)

        # GDP head geometry and TP sharding math.
        self.assertEqual(adapter.gdp_head_elems, MISTRAL5_GDP_HEAD_ELEMS)
        self.assertEqual(adapter.gdp_head_elems, 8_192)
        self.assertEqual(adapter.gdp_state_shape(1), (MISTRAL5_GDP_HEADS, 64, 128))
        self.assertEqual(adapter.gdp_state_shape(2), (12, 64, 128))
        self.assertEqual(adapter.gdp_state_shape(4), (6, 64, 128))
        self.assertEqual(adapter.gdp_recurrent_layer_bytes(1), 786_432)
        self.assertEqual(adapter.gdp_recurrent_layer_bytes(2), 393_216)
        self.assertEqual(adapter.gdp_recurrent_layer_bytes(4), 196_608)
        with self.assertRaises(ValueError):
            adapter.gdp_state_shape(5)

    def test_configure_from_hf_hybrid_pattern_and_plain_mode(self) -> None:
        cfg = {
            "head_dim": 256,
            "hybrid_layer_pattern": MISTRAL5_HYBRID_LAYER_PATTERN,
            "gdp": {"n_v_heads": 24, "v_head_dim": 64, "qk_head_dim": 128},
            "mtp": None,
        }
        adapter = Mistral5NoPeGDPAdapter().configure_from_hf(cfg)
        caps = adapter.capabilities()
        self.assertEqual(caps.num_recurrent_layers, 32)
        self.assertEqual(caps.num_global_layers, 8)
        self.assertFalse(adapter.has_mtp)
        self.assertEqual(caps.kv_bytes_per_page, MISTRAL5_PLAIN_KV_BYTES_PER_PAGE)

    def test_relocate_key_tensor_is_zero_rotation_identity(self) -> None:
        adapter = Mistral5NoPeGDPAdapter()
        sentinel = object()
        self.assertIs(adapter.relocate_key_tensor(sentinel, delta_pos=4096, layer_idx=3), sentinel)
        self.assertIs(adapter.relocate_key_tensor(sentinel, delta_pos=-1024, layer_idx=7), sentinel)


@unittest.skipUnless(HAS_TORCH, "torch not installed in this Python env")
class TestMistral5GDPOrthoComposition(unittest.TestCase):
    """Verify `jepa_gdn_ortho_sym_norm` permutation invariance on `(24, 64, 128)` GDP tensors."""

    def test_gdp_64x128_lowdin_composition_permutation_invariant(self) -> None:
        gen = torch.Generator().manual_seed(20261218)
        warm = torch.randn((24, 64, 128), generator=gen, dtype=torch.float32) * 0.1
        b0 = warm + torch.randn((24, 64, 128), generator=gen, dtype=torch.float32) * 0.2
        b1 = warm + torch.randn((24, 64, 128), generator=gen, dtype=torch.float32) * 0.2
        b2 = warm + torch.randn((24, 64, 128), generator=gen, dtype=torch.float32) * 0.2

        out_abc = compose_recurrent_tensors(
            [{"block0.recurrent": b0}, {"block0.recurrent": b1}, {"block0.recurrent": b2}],
            mode="jepa_gdn_ortho_sym_norm",
            s_warm={"block0.recurrent": warm},
        )
        out_cba = compose_recurrent_tensors(
            [{"block0.recurrent": b2}, {"block0.recurrent": b1}, {"block0.recurrent": b0}],
            mode="jepa_gdn_ortho_sym_norm",
            s_warm={"block0.recurrent": warm},
        )
        assert out_abc is not None and out_cba is not None
        t_abc = out_abc["block0.recurrent"]
        t_cba = out_cba["block0.recurrent"]
        self.assertEqual(tuple(t_abc.shape), (24, 64, 128))
        max_diff = float((t_abc - t_cba).abs().max().item())
        self.assertLess(max_diff, 1e-5)


if __name__ == "__main__":
    unittest.main()
