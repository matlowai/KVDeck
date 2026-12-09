"""Zero-GPU regression tests for Gemma 4 heterogeneous config handling & custom arch_adapter injection."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from kvlink.arch import Gemma4HybridAdapter, StandardRoPEAdapter
from kvlink.arch.base import config_get
from kvlink.backends.hf_transformers import TransformersKVAdapter


class _HeterogeneousGemma4TextConfig:
    """Mimics transformers 5.26+ Gemma4TextConfig raising on global per-layer attr access."""

    def __init__(self) -> None:
        self.__dict__["num_hidden_layers"] = 42
        self.__dict__["sliding_window"] = 512
        self.__dict__["layer_types"] = ["sliding_attention"] * 5 + ["full_attention"]
        self.__dict__["rope_parameters"] = {
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"},
        }
        self.__dict__["per_layer_config"] = {
            "sliding_attention": SimpleNamespace(head_dim=256),
            "full_attention": SimpleNamespace(head_dim=512),
        }

    def __getattribute__(self, name: str):
        if name in ("head_dim", "global_head_dim", "num_key_value_heads"):
            raise ValueError(f"AmbiguousGlobalPerLayerAttributeError: {name!r} varies across layers")
        return super().__getattribute__(name)


class TestGemma4HybridConfigAndAdapterInjection(unittest.TestCase):
    def test_config_get_handles_heterogeneous_gemma4_config(self) -> None:
        cfg = SimpleNamespace(text_config=_HeterogeneousGemma4TextConfig())
        self.assertEqual(config_get(cfg, "sliding_window"), 512)
        self.assertEqual(config_get(cfg, "head_dim", default=256), 256)
        adapter = Gemma4HybridAdapter().configure_from_hf(cfg)
        caps = adapter.capabilities()
        self.assertEqual(caps.head_dim, 512)
        self.assertEqual(caps.rotary_dim, 128)
        self.assertEqual(caps.local_window_tokens, 512)
        self.assertEqual(caps.logical_layer_visits, 42)

    def test_transformers_adapter_preserves_injected_custom_arch_adapter(self) -> None:
        class _CustomAdapter(Gemma4HybridAdapter):
            pass

        class _FakeModel:
            config = SimpleNamespace(model_type="gemma4", text_config=_HeterogeneousGemma4TextConfig())

            def parameters(self):
                return [SimpleNamespace(device="cpu", dtype="float32")]

            def eval(self):
                return self

        custom = _CustomAdapter()
        backend = TransformersKVAdapter(
            model_name_or_path="google/gemma-4-E4B-it",
            model=_FakeModel(),
            tokenizer=object(),
            arch_adapter=custom,
            device="cpu",
            dtype="fp32",
        )
        self.assertIs(backend.arch_adapter, custom)
        self.assertTrue(backend.is_thinking_model)


if __name__ == "__main__":
    unittest.main()
