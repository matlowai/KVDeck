"""Unit & PyTorch exact-math tests for `kvlink.arch` and `TransformersKVAdapter`.

Runs cleanly under BOTH stdlib Python (skipping PyTorch tests gracefully) AND PyTorch +
`transformers` environments (running full Gold-vs-Linked-vs-Ugly-Twin exact K-rotation,
Inkling 2 `mod 1152` ring remapping, and live Studio `--adapter transformers` E2E tests).
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from kvlink.arch import (
    INKLING2_PAGE_TOKENS,
    INKLING2_RING_TOKENS,
    INKLING2_WINDOW_TOKENS,
    BrickKVPayload,
    Gemma4HybridAdapter,
    Inkling2RelPosLocalAdapter,
    KVArchAdapter,
    OlmicroNoPEGDNAdapter,
    PositionalStrategy,
    Qwen35GDNIMRoPEAdapter,
    Qwen4GDNMRoPEAdapter,
    StandardRoPEAdapter,
    StateStrategy,
    apply_proportional_rope_delta,
    build_proportional_inv_freq,
    expand_inkling2_logical_visits,
    get_arch_adapter,
    list_arch_adapters,
    register_arch_adapter,
    remap_sliding_window_ring,
    resolve_arch_adapter,
)
from kvlink.studio.adapters import KVBackendAdapter

try:
    import torch
    import transformers
    from transformers import LlamaConfig, LlamaForCausalLM

    HAS_TORCH_HF = True
except Exception:
    HAS_TORCH_HF = False


class _WordTokenizer:
    """Minimal deterministic byte/word tokenizer for fast offline PyTorch causal LM tests."""

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 2
        self.bos_token_id = 1
        self._tok2id: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
        self._id2tok: dict[int, str] = {0: "<pad>", 1: "<bos>", 2: "<eos>"}

    def _intern(self, tok: str) -> int:
        if tok not in self._tok2id:
            idx = 3 + (abs(hash(tok)) % (self.vocab_size - 4))
            while idx in self._id2tok and self._id2tok[idx] != tok:
                idx = 3 + ((idx + 1) % (self.vocab_size - 4))
            self._tok2id[tok] = idx
            self._id2tok[idx] = tok
        return self._tok2id[tok]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        ids = [self.bos_token_id] if add_special_tokens else []
        for piece in text.split():
            ids.append(self._intern(piece))
        if not ids:
            ids.append(self._intern("empty"))
        return {"input_ids": ids}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for i in ids:
            if skip_special_tokens and i in (0, 1, 2):
                continue
            out.append(self._id2tok.get(int(i), f"t{i}"))
        return " ".join(out)


class TestArchRegistryStdlib(unittest.TestCase):
    """Pure stdlib tests: zero torch/transformers dependency required."""

    def test_builtin_adapters_registered_and_auto_resolved(self) -> None:
        all_caps = list_arch_adapters()
        for aid in (
            "qwen4_gdn_mrope",
            "qwen35_gdn_imrope",
            "inkling2_local_relpos",
            "gemma4_hybrid_prop_rope",
            "olmicro_nope_gdn",
            "rope_standard",
        ):
            self.assertIn(aid, all_caps)

        g4 = resolve_arch_adapter(model_id="google/gemma-4-E4B-it")
        self.assertIsInstance(g4, Gemma4HybridAdapter)
        self.assertTrue(g4.capabilities().needs_key_rotation)
        self.assertEqual(g4.capabilities().positional_strategy, PositionalStrategy.ROPE_PROPORTIONAL)
        self.assertEqual(g4.capabilities().state_strategy, StateStrategy.NONE)
        self.assertEqual(g4.capabilities().num_recurrent_layers, 0)
        self.assertEqual(g4.capabilities().page_tokens, 128)

        ink = resolve_arch_adapter(model_id="thinkingmachines/Inkling-2-Mini")
        self.assertIsInstance(ink, Inkling2RelPosLocalAdapter)
        self.assertFalse(ink.capabilities().needs_key_rotation)
        self.assertEqual(ink.capabilities().positional_strategy, PositionalStrategy.RELATIVE_BIAS)
        self.assertEqual(ink.capabilities().state_strategy, StateStrategy.SLIDING_RING_SCONV)
        self.assertEqual(ink.capabilities().page_tokens, 128)
        self.assertEqual(ink.capabilities().num_local_layers, 40)
        self.assertEqual(ink.capabilities().num_global_layers, 8)
        self.assertEqual(ink.capabilities().logical_layer_visits, 48)
        self.assertEqual(ink.capabilities().chat_format, "tml_v0")

        olm = resolve_arch_adapter(model_id="allenai/olmicro-2.7b-base")
        self.assertIsInstance(olm, OlmicroNoPEGDNAdapter)
        self.assertFalse(olm.capabilities().needs_key_rotation)
        self.assertEqual(olm.capabilities().positional_strategy, PositionalStrategy.NOPE)
        self.assertEqual(olm.capabilities().state_strategy, StateStrategy.GDN_RECURRENT)

        q4 = resolve_arch_adapter(model_id="WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202")
        self.assertIsInstance(q4, Qwen4GDNMRoPEAdapter)
        self.assertTrue(q4.capabilities().needs_key_rotation)
        self.assertEqual(q4.capabilities().kv_bytes_per_page, 696320)

        q38 = resolve_arch_adapter(model_id="Qwen3.8-27B-Q8_0")
        self.assertIsInstance(q38, Qwen35GDNIMRoPEAdapter)
        self.assertEqual(q38.capabilities().positional_strategy, PositionalStrategy.IMROPE)

        ll = resolve_arch_adapter(model_id="meta-llama/Meta-Llama-3-8B-Instruct")
        self.assertIsInstance(ll, StandardRoPEAdapter)
        self.assertTrue(ll.capabilities().needs_key_rotation)

    def test_inkling2_logical_visit_expansion_matches_hyperflare_recipe(self) -> None:
        visits, local_v, global_v = expand_inkling2_logical_visits()
        self.assertEqual(len(visits), 48)
        self.assertEqual(len(local_v), 40)
        self.assertEqual(len(global_v), 8)
        self.assertTrue(local_v.isdisjoint(global_v))
        # Physical global layers are 5, 11, 17, 23:
        # 5 once (prelude) + 11,17 three times each (loop) + 23 once (postlude) = 8 global visits!
        global_phys = sorted(visits[v][0] for v in global_v)
        self.assertEqual(global_phys, [5, 11, 11, 11, 17, 17, 17, 23])

        ink = Inkling2RelPosLocalAdapter()
        self.assertTrue(ink.strip_nonfinal_state_allowed(1024))
        self.assertFalse(ink.strip_nonfinal_state_allowed(512))

    def test_custom_adapter_registration_and_hf_space_host_guardrail(self) -> None:
        class _DummyAdapter(OlmicroNoPEGDNAdapter):
            pass

        register_arch_adapter("test_custom_nope", _DummyAdapter, overwrite=True)
        self.assertIsInstance(get_arch_adapter("test_custom_nope"), _DummyAdapter)

        from kvlink.studio.guardrails import GuardrailsEngine

        with tempfile.TemporaryDirectory() as td:
            g_local = GuardrailsEngine(td)
            ok_bad, _ = g_local.verify_host_header({"Host": "kvlink-demo.hf.space"})
            self.assertFalse(ok_bad)

            g_space = GuardrailsEngine(td, extra_allowed_hosts=(".hf.space",))
            ok_good, _ = g_space.verify_host_header({"Host": "kvlink-demo.hf.space"})
            self.assertTrue(ok_good)
            ok_evil, _ = g_space.verify_host_header({"Host": "evil.example.com"})
            self.assertFalse(ok_evil)


@unittest.skipUnless(HAS_TORCH_HF, "torch + transformers not installed in this Python env")
class TestTransformersBackendAndExactMath(unittest.TestCase):
    """Real PyTorch + Hugging Face Transformers exact-math and Studio parity tests."""

    def setUp(self) -> None:
        torch.manual_seed(42)
        cfg = LlamaConfig(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            rope_theta=10000.0,
        )
        self.model = LlamaForCausalLM(cfg).eval()
        self.tok = _WordTokenizer(vocab_size=512)

    def test_neox_rope_shift_exact_match_and_ugly_twin_divergence(self) -> None:
        """Gold: shifted K matches contiguous K (<1e-5). Ugly Twin: unshifted RoPE diverges (>0.1)."""
        from kvlink.backends.hf_transformers import _extract_kv_pairs_from_cache

        adapter = StandardRoPEAdapter().configure_from_hf(self.model.config, self.model)
        self.assertEqual(adapter.capabilities().head_dim, 16)
        self.assertEqual(adapter.capabilities().rotary_dim, 16)

        seq = torch.tensor([[1, 10, 20, 30, 40, 50, 60, 70]], dtype=torch.long)
        pos_0 = torch.arange(0, 8, dtype=torch.long).unsqueeze(0)
        delta = 19
        pos_shifted = torch.arange(delta, delta + 8, dtype=torch.long).unsqueeze(0)

        with torch.no_grad():
            # Layer 0 K depends strictly on token embeddings + RoPE position (no prior attention).
            out_0 = self.model(input_ids=seq, position_ids=pos_0, use_cache=True)
            out_s = self.model(input_ids=seq, position_ids=pos_shifted, use_cache=True)

        k0 = _extract_kv_pairs_from_cache(out_0.past_key_values)[0][0]
        k_gold = _extract_kv_pairs_from_cache(out_s.past_key_values)[0][0]

        k_relocated = adapter.relocate_key_tensor(k0, delta_pos=delta, layer_idx=0, apply_relocation=True)
        k_ugly_twin = adapter.relocate_key_tensor(k0, delta_pos=delta, layer_idx=0, apply_relocation=False)

        err_gold = float((k_relocated - k_gold).abs().max().item())
        err_ugly = float((k_ugly_twin - k_gold).abs().max().item())
        self.assertLess(err_gold, 1e-5, f"Relocated RoPE K diverged from exact gold: {err_gold}")
        self.assertGreater(err_ugly, 0.1, f"Ugly-Twin unshifted K should diverge sharply, got {err_ugly}")

        # Verify NoPE and RelativeBias perform zero rotation (identity tensor)
        nope = OlmicroNoPEGDNAdapter()
        rel = Inkling2RelPosLocalAdapter()
        self.assertTrue(torch.equal(nope.relocate_key_tensor(k0, delta_pos=delta), k0))
        self.assertTrue(torch.equal(rel.relocate_key_tensor(k0, delta_pos=delta), k0))

    def test_inkling2_sliding_window_ring_mod_1152_remap(self) -> None:
        """Verify cyclic ring remapping puts every window token `p_orig` at `(p_orig + delta) mod 1152`."""
        ring = torch.full((INKLING2_RING_TOKENS, 2, 4), -1.0)
        orig_end = 1500
        new_end = 4237
        delta = new_end - orig_end
        # Fill window [orig_end - 1024, orig_end) with its original position ID
        for p in range(orig_end - INKLING2_WINDOW_TOKENS, orig_end):
            ring[p % INKLING2_RING_TOKENS] = float(p)

        remapped = remap_sliding_window_ring(
            ring,
            orig_end_pos=orig_end,
            new_end_pos=new_end,
            window=INKLING2_WINDOW_TOKENS,
            ring_size=INKLING2_RING_TOKENS,
            seq_dim=0,
        )
        for p_orig in range(orig_end - INKLING2_WINDOW_TOKENS, orig_end):
            p_new = p_orig + delta
            got = float(remapped[p_new % INKLING2_RING_TOKENS, 0, 0].item())
            self.assertEqual(got, float(p_orig))

    def test_transformers_adapter_protocol_lifecycle_and_studio_server(self) -> None:
        """Full 13-method KVBackendAdapter E2E: extract -> mount -> patch -> offload -> reload -> evict -> stream."""
        from kvlink.backends.hf_transformers import TransformersKVAdapter
        from kvlink.studio.server import create_server

        adapter = TransformersKVAdapter(
            model_name_or_path="tiny-llama-test",
            model=self.model,
            tokenizer=self.tok,
            is_thinking_model=False,
        )
        self.assertIsInstance(adapter, KVBackendAdapter)
        self.assertTrue(adapter.health()["live"])
        self.assertTrue(adapter.capabilities()["native_kv_bricks"])
        self.assertTrue(adapter.capabilities()["ram_warm_supported"])

        # Act 1: Extract [T0 | alpha | config_mid | omega] with immutable T0 primer (Law #10)
        t0_text = "REPO ANCHOR files alpha config omega"
        b_t0 = adapter.extract_brick("t0", t0_text)
        b_alpha = adapter.extract_brick("alpha", "PORT = 2350", primer_text=t0_text)
        b_mid = adapter.extract_brick("config", "BUDGET = 32768", primer_text=t0_text)
        b_omega = adapter.extract_brick("omega", "PAGE = 4096", primer_text=t0_text)

        self.assertEqual(b_t0["orig_pos_offset"], 0)
        self.assertGreater(b_mid["orig_pos_offset"], 0)
        self.assertEqual(adapter.list_engine_bricks()["count"], 4)

        m1 = adapter.mount_bus([b_t0["helios_brick_id"], b_alpha["helios_brick_id"], b_mid["helios_brick_id"], b_omega["helios_brick_id"]])
        self.assertGreater(m1["total_tokens"], 0)
        self.assertGreaterEqual(m1["rotated_bricks"], 2)

        # Logits with exact RoPE vs Ugly-Twin unshifted RoPE differ measurably
        lg_good = adapter.get_tail_logits("Query BUDGET", checkpoint_id=m1["checkpoint_id"], apply_positional_relocation=True)
        lg_ugly = adapter.get_tail_logits("Query BUDGET", checkpoint_id=m1["checkpoint_id"], apply_positional_relocation=False)
        self.assertGreater(float((lg_good["logits"] - lg_ugly["logits"]).abs().max().item()), 1e-4)

        # Act 2: Mid-Bus Edit (ONLY config re-extracted; alpha & omega untouched!)
        b_mid_v2 = adapter.patch_brick("config", "BUDGET = 98304", primer_text=t0_text)
        self.assertNotEqual(b_mid_v2["helios_brick_id"], b_mid["helios_brick_id"])
        lg_v2 = adapter.get_tail_logits(
            "Query BUDGET",
            brick_ids=[b_t0["helios_brick_id"], b_alpha["helios_brick_id"], b_mid_v2["helios_brick_id"], b_omega["helios_brick_id"]],
        )
        self.assertGreater(float((lg_v2["logits"] - lg_good["logits"]).abs().max().item()), 1e-5)

        # Act 3: Mid-Bus YOINK (offload config_mid to CPU RAM -> mount without it!)
        off = adapter.offload_bricks([b_mid_v2["helios_brick_id"]], target="ram")
        self.assertTrue(off["ok"])
        self.assertEqual(off["count"], 1)
        with self.assertRaises(RuntimeError):
            adapter.mount_bus([b_t0["helios_brick_id"], b_mid_v2["helios_brick_id"]])

        m_yoink = adapter.mount_bus([b_t0["helios_brick_id"], b_alpha["helios_brick_id"], b_omega["helios_brick_id"]])
        self.assertEqual(m_yoink["total_tokens"], b_t0["tokens"] + b_alpha["tokens"] + b_omega["tokens"])

        # Act 4: RAM Warm Reload (0 prefill -> mounts right back!)
        rel = adapter.reload_bricks([b_mid_v2["helios_brick_id"]])
        self.assertTrue(rel["ok"])
        self.assertEqual(rel["count"], 1)
        m_back = adapter.mount_bus([b_t0["helios_brick_id"], b_alpha["helios_brick_id"], b_mid_v2["helios_brick_id"], b_omega["helios_brick_id"]])
        self.assertGreater(m_back["total_tokens"], m_yoink["total_tokens"])

        # Streaming completion works cleanly
        gen = adapter.generate_text(
            "Answer:",
            brick_ids=[b_t0["helios_brick_id"], b_alpha["helios_brick_id"], b_mid_v2["helios_brick_id"], b_omega["helios_brick_id"]],
            max_new_tokens=6,
            temperature=0.0,
        )
        self.assertEqual(gen["linked_tokens"], m_back["total_tokens"])
        self.assertGreaterEqual(gen["completion_tokens"], 0)
        self.assertIn("ttft_ms", gen)

        # Studio HTTP Server boots cleanly with adapter_override / transformers adapter
        with tempfile.TemporaryDirectory() as td:
            srv = create_server(
                host="127.0.0.1",
                port=0,
                workspace=td,
                adapter_type="transformers",
                adapter_override=adapter,
                state_dir=Path(td) / "state",
                catalog_path=Path(td) / "catalog.db",
                vault_path=Path(td) / "vault.db",
            )
            try:
                self.assertEqual(srv.kernel.adapter.name, "transformers_pytorch")
                self.assertIn("kv_arena_mib", srv.kernel.adapter.vram_map())
            finally:
                srv.server_close()

    def test_olmicro_dynamic_cache_has_previous_state_guard_and_modes(self) -> None:
        """Verify OlmicroDynamicCache preserves has_previous_state()==True even when conv_states are stripped."""
        from types import SimpleNamespace
        from kvlink.backends.hf_transformers import _build_dynamic_cache

        class _FakeOlmicroDynamicCache:
            def __init__(self, config) -> None:
                n = config.num_hidden_layers
                self.key_cache = [None] * n
                self.value_cache = [None] * n
                self.recurrent_states = [None] * n
                self.conv_states_q = [None] * n
                self.conv_states_k = [None] * n
                self.conv_states_v = [None] * n
                self.last_linear_layer = 2

            def has_previous_state(self) -> bool:
                return self.conv_states_q[self.last_linear_layer] is not None

        cfg = SimpleNamespace(
            num_hidden_layers=4,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            linear_num_key_heads=2,
            linear_key_head_dim=4,
            linear_num_value_heads=2,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
        )
        kv_layers = [None, None, None, (torch.zeros(1, 2, 5, 4), torch.zeros(1, 2, 5, 4))]
        rec = {
            "rec_0": torch.ones(1, 2, 4, 8),
            "rec_1": torch.ones(1, 2, 4, 8),
            "rec_2": torch.ones(1, 2, 4, 8),
        }

        # Case 1: local_state is None (e.g. strip_state=True) — guard must synthesize zero conv buffers!
        c_stripped = _build_dynamic_cache(
            kv_layers,
            recurrent_state=rec,
            local_state=None,
            cache_cls=_FakeOlmicroDynamicCache,
            model_config=cfg,
            compose_mode="naive_last",
        )
        self.assertTrue(c_stripped.has_previous_state())
        self.assertEqual(tuple(c_stripped.conv_states_q[2].shape), (1, 8, 3))
        self.assertEqual(tuple(c_stripped.conv_states_v[2].shape), (1, 16, 3))
        self.assertEqual(float(c_stripped.conv_states_q[2].abs().sum().item()), 0.0)
        self.assertEqual(float(c_stripped.recurrent_states[2].sum().item()), 64.0)

        # Case 2: naive_zero mode zeroes explicit conv_states while keeping has_previous_state()==True
        loc = {
            "conv_q_2": torch.full((1, 8, 3), 5.0),
            "conv_k_2": torch.full((1, 8, 3), 5.0),
            "conv_v_2": torch.full((1, 16, 3), 5.0),
        }
        c_zero = _build_dynamic_cache(
            kv_layers,
            recurrent_state={k: torch.zeros_like(v) for k, v in rec.items()},
            local_state=loc,
            cache_cls=_FakeOlmicroDynamicCache,
            model_config=cfg,
            compose_mode="naive_zero",
        )
        self.assertTrue(c_zero.has_previous_state())
        self.assertEqual(float(c_zero.conv_states_q[2].abs().sum().item()), 0.0)
        self.assertEqual(float(c_zero.conv_states_v[2].abs().sum().item()), 0.0)

    def test_gemma4_proportional_rope_d2_stride_exact_and_diverges_from_neox(self) -> None:
        """Verify Gemma 4 D/2-stride proportional RoPE group law, zero passive drift, & naive-NeoX divergence."""
        torch.manual_seed(7)
        g4 = Gemma4HybridAdapter(
            head_dim=16,
            global_head_dim=32,
            num_layers=6,
            global_theta=1_000_000.0,
            global_partial_rotary_factor=0.25,  # rotary_dim=8 -> active pairs [0..4) <-> [16..20)
        )
        # Layer 5 is global (`(5+1)%6 == 0`), D = 32
        k = torch.randn(1, 2, 10, 32, dtype=torch.float32)
        k_a = g4.relocate_key_tensor(k, delta_pos=37, layer_idx=5, apply_relocation=True)
        k_ab = g4.relocate_key_tensor(k_a, delta_pos=83, layer_idx=5, apply_relocation=True)
        k_direct = g4.relocate_key_tensor(k, delta_pos=120, layer_idx=5, apply_relocation=True)
        self.assertLess(float((k_ab - k_direct).abs().max().item()), 1e-5)

        # Exact invertibility R(-d)(R(+d)(k)) == k
        k_inv = g4.relocate_key_tensor(k_direct, delta_pos=-120, layer_idx=5, apply_relocation=True)
        self.assertLess(float((k_inv - k).abs().max().item()), 1e-5)

        # Unrotated passive dims [4:16] and [20:32] must remain BIT-IDENTICAL (`0.0`)
        self.assertEqual(float((k_direct[..., 4:16] - k[..., 4:16]).abs().max().item()), 0.0)
        self.assertEqual(float((k_direct[..., 20:32] - k[..., 20:32]).abs().max().item()), 0.0)
        # Active paired dims [0:4] and [16:20] MUST rotate
        self.assertGreater(float((k_direct[..., 0:4] - k[..., 0:4]).abs().max().item()), 0.1)
        self.assertGreater(float((k_direct[..., 16:20] - k[..., 16:20]).abs().max().item()), 0.1)

        # Ugly-Twin control: naive StandardRoPEAdapter splits at rotary_dim//2=4 instead of D//2=16
        naive = StandardRoPEAdapter(head_dim=32, rotary_dim=8, rope_theta=1_000_000.0)
        k_naive = naive.relocate_key_tensor(k, delta_pos=120, layer_idx=5, apply_relocation=True)
        self.assertGreater(float((k_naive - k_direct).abs().max().item()), 0.1)

        # Direct helper sanity check
        inv = build_proportional_inv_freq(32, rope_theta=1_000_000.0, partial_rotary_factor=0.25)
        self.assertEqual(tuple(inv.shape), (16,))
        self.assertTrue(torch.all(inv[4:] == 0))
        self.assertTrue(torch.allclose(apply_proportional_rope_delta(k, 120, inv_freq=inv), k_direct, atol=1e-6))

    def test_qwen4_qsa_compressed_indexer_compose_and_relocation(self) -> None:
        """Verify Qwen4GDNMRoPEAdapter concatenates & MRoPE-shifts both 3D & 4D QSA indexer tensors."""
        torch.manual_seed(11)
        q4 = Qwen4GDNMRoPEAdapter()
        k1 = torch.randn(1, 2, 16, 256)
        v1 = torch.randn(1, 2, 16, 256)
        k2 = torch.randn(1, 2, 16, 256)
        v2 = torch.randn(1, 2, 16, 256)
        idx3_1 = torch.randn(1, 4, 128)
        idx3_2 = torch.randn(1, 4, 128)
        idx4_1 = torch.randn(1, 1, 4, 128)
        idx4_2 = torch.randn(1, 1, 4, 128)
        conv_tail = torch.randn(1, 64, 3)

        b1 = BrickKVPayload(
            brick_id="t0",
            token_ids=list(range(16)),
            orig_pos_offset=0,
            kv_layers=[None, None, None, (k1, v1)],
            local_state={"comp_3_indexer": idx3_1, "comp_7_indexer": idx4_1, "lin_conv_0_0": torch.zeros(1, 64, 3)},
        )
        # b2 extracted at orig_pos_offset=4, mounted at pos=16 => delta_pos = +12!
        b2 = BrickKVPayload(
            brick_id="body",
            token_ids=list(range(16, 32)),
            orig_pos_offset=4,
            kv_layers=[None, None, None, (k2, v2)],
            local_state={"comp_3_indexer": idx3_2, "comp_7_indexer": idx4_2, "lin_conv_0_0": conv_tail},
        )
        kv_good, _, loc_good, tel_good = q4.compose_bricks([b1, b2], apply_positional_relocation=True)
        _, _, loc_ugly, _ = q4.compose_bricks([b1, b2], apply_positional_relocation=False)

        self.assertEqual(tel_good["total_tokens"], 32)
        self.assertEqual(tel_good["rotated_bricks"], 1)
        self.assertEqual(tuple(kv_good[3][0].shape), (1, 2, 32, 256))
        self.assertEqual(tuple(loc_good["comp_3_indexer"].shape), (1, 8, 128))
        self.assertEqual(tuple(loc_good["comp_7_indexer"].shape), (1, 1, 8, 128))
        self.assertTrue(torch.equal(loc_good["lin_conv_0_0"], conv_tail))

        # b1 had delta=0 (unchanged); b2 had delta=+12 -> rotary dims [0:64] shifted, NoPE dims [64:128] identical!
        self.assertTrue(torch.equal(loc_good["comp_3_indexer"][:, :4, :], idx3_1))
        self.assertEqual(float((loc_good["comp_3_indexer"][:, 4:, 64:] - idx3_2[:, :, 64:]).abs().max().item()), 0.0)
        self.assertGreater(float((loc_good["comp_3_indexer"][:, 4:, :64] - idx3_2[:, :, :64]).abs().max().item()), 0.1)
        self.assertGreater(float((loc_good["comp_7_indexer"][:, :, 4:, :64] - loc_ugly["comp_7_indexer"][:, :, 4:, :64]).abs().max().item()), 0.1)
        self.assertEqual(float((loc_ugly["comp_3_indexer"][:, 4:, :] - idx3_2).abs().max().item()), 0.0)

    def test_multi_arch_dev_hygiene_regressions(self) -> None:
        """Verify Gemma4 None rope_parameters, Inkling2 apply_relocation=False,
        Qwen3.5 auto-detection, and Transformers 5.x StandardRoPE rope_parameters."""
        # 1. Gemma4 with None fields in rope_parameters must not crash float(None)
        class _Gemma4NoneCfg:
            model_type = "gemma4_text"
            num_hidden_layers = 4
            head_dim = 16
            global_head_dim = 32
            sliding_window = 512
            layer_types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
            rope_parameters = {
                "sliding_attention": {"rope_theta": None, "partial_rotary_factor": None},
                "full_attention": {"rope_theta": 1_000_000.0, "partial_rotary_factor": None},
            }

        g4 = Gemma4HybridAdapter().configure_from_hf(_Gemma4NoneCfg())
        self.assertAlmostEqual(g4._swa_theta, 10_000.0)
        self.assertAlmostEqual(g4._global_theta, 1_000_000.0)
        self.assertAlmostEqual(g4._global_partial, 0.25)

        # 2. Inkling 2 apply_relocation=False must NOT roll the sliding-window ring buffer
        ink = Inkling2RelPosLocalAdapter(window=8, page_tokens=4)  # ring_size = 12
        ring_k = torch.arange(12 * 2 * 4, dtype=torch.float32).reshape(12, 2, 4)
        b_ink = BrickKVPayload(
            brick_id="ink_tail",
            token_ids=list(range(6)),
            orig_pos_offset=0,
            kv_layers=[],
            local_state={"layer0.key": ring_k},
        )
        loc_unshifted = ink.compose_local_state([b_ink], total_tokens=11, apply_relocation=False)
        loc_shifted = ink.compose_local_state([b_ink], total_tokens=11, apply_relocation=True)
        assert loc_unshifted is not None and loc_shifted is not None
        self.assertTrue(torch.equal(loc_unshifted["layer0.key"], ring_k))
        self.assertFalse(torch.equal(loc_shifted["layer0.key"], ring_k))

        # 3. Registry auto-detects qwen3_5 & qwen3.5
        class _Q35Cfg:
            model_type = "qwen3_5"
            rope_theta = 10_000_000.0

        ad_q35 = resolve_arch_adapter(config=_Q35Cfg())
        self.assertEqual(ad_q35.capabilities().arch_id, "qwen35_gdn_imrope")

        # 4. StandardRoPEAdapter reads Transformers 5.x config.rope_parameters fallback
        class _V5RoPECfg:
            model_type = "llama"
            head_dim = 64
            rope_parameters = {"rope_theta": 500_000.0, "partial_rotary_factor": 0.5}

        std = StandardRoPEAdapter().configure_from_hf(_V5RoPECfg())
        self.assertAlmostEqual(std._rope_theta, 500_000.0)
        self.assertEqual(std._rotary_dim, 32)


if __name__ == "__main__":
    unittest.main()
