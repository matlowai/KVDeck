"""End-to-end structural & live execution test for `examples/kvlink_midbus_yoink_playground.ipynb`."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

try:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    HAS_TORCH_HF = True
except Exception:
    HAS_TORCH_HF = False

NB_PATH = Path(__file__).resolve().parents[1] / "examples" / "kvlink_midbus_yoink_playground.ipynb"
REMIX_NB_PATH = Path(__file__).resolve().parents[1] / "examples" / "kvlink_parallel_rule_classifier_remix.ipynb"
LLAMA_FAIL_NB_PATH = Path(__file__).resolve().parents[1] / "examples" / "why_naive_kv_breaks_llama_vs_kvlink.ipynb"
OLMICRO_NB_PATH = Path(__file__).resolve().parents[1] / "examples" / "kvlink_olmicro_nope_zero_rotation.ipynb"
INKLING_NB_PATH = Path(__file__).resolve().parents[1] / "examples" / "kvlink_inkling2_relpos_local_rings.ipynb"
QWEN4_KVOS_NB_PATH = Path(__file__).resolve().parents[1] / "examples" / "kvlink_qwen4_qsa_and_kvos_watcher.ipynb"
BLAST_RADIUS_NB_PATH = Path(__file__).resolve().parents[1] / "examples" / "kvlink_multi_agent_blast_radius.ipynb"
HOTSWAP_3REGIME_NB_PATH = Path(__file__).resolve().parents[1] / "examples" / "kvlink_live_hotswap_and_3regime_router.ipynb"
KVOS3_CODING_AB_NB_PATH = Path(__file__).resolve().parents[1] / "examples" / "kvlink_kvos_v3_coding_agent_ab.ipynb"

ALL_NOTEBOOKS = (
    (NB_PATH, 6),
    (REMIX_NB_PATH, 4),
    (LLAMA_FAIL_NB_PATH, 7),
    (OLMICRO_NB_PATH, 6),
    (INKLING_NB_PATH, 6),
    (QWEN4_KVOS_NB_PATH, 6),
    (BLAST_RADIUS_NB_PATH, 6),
    (HOTSWAP_3REGIME_NB_PATH, 6),
    (KVOS3_CODING_AB_NB_PATH, 6),
)
ALL_SIX_NOTEBOOKS = ALL_NOTEBOOKS


class _TinyTok:
    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 2
        self._m: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
        self._r: dict[int, str] = {0: "<pad>", 1: "<bos>", 2: "<eos>"}

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        ids = [1] if add_special_tokens else []
        for w in text.split():
            if w not in self._m:
                idx = 3 + (abs(hash(w)) % (self.vocab_size - 4))
                while idx in self._r and self._r[idx] != w:
                    idx = 3 + ((idx + 1) % (self.vocab_size - 4))
                self._m[w] = idx
                self._r[idx] = w
            ids.append(self._m[w])
        return {"input_ids": ids or [3]}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(self._r.get(int(i), f"t{i}") for i in ids if not (skip_special_tokens and i in (0, 1, 2)))


class TestMidBusYoinkNotebook(unittest.TestCase):
    def test_notebook_json_schema_and_zero_host_path_leaks(self) -> None:
        raw = NB_PATH.read_text(encoding="utf-8")
        self.assertNotIn("/mnt/", raw)
        self.assertNotIn("/home/", raw)
        nb = json.loads(raw)
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 6)
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            compile(src, f"kvlink_midbus_yoink_playground.ipynb#cell_{idx+1}", "exec")

    @unittest.skipUnless(HAS_TORCH_HF, "torch + transformers not installed")
    def test_execute_all_notebook_cells_end_to_end(self) -> None:
        from kvlink.backends.hf_transformers import TransformersKVAdapter

        torch.manual_seed(7)
        cfg = LlamaConfig(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
            rope_theta=10000.0,
        )
        model = LlamaForCausalLM(cfg).eval()
        adapter = TransformersKVAdapter(
            model_name_or_path="tiny-notebook-ci",
            model=model,
            tokenizer=_TinyTok(512),
            is_thinking_model=False,
        )

        nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
        ns: dict = {"PRELOADED_ADAPTER": adapter}
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell["source"])
            # Keep CI generation snappy while executing every real cell verbatim
            src_fast = src.replace("max_new_tokens=96", "max_new_tokens=4")
            exec(compile(src_fast, f"cell_{idx}", "exec"), ns, ns)

        self.assertEqual(ns["act1"]["mounted_order"], ["t0", "join_table.py", "config.py", "kvb_format.py"])
        self.assertEqual(ns["act2"]["mounted_order"], ["t0", "join_table.py", "config.py", "kvb_format.py"])
        self.assertGreater(ns["edit_res"]["untouched_tokens_reused"], 0)
        self.assertEqual(ns["act3"]["mounted_order"], ["t0", "join_table.py", "kvb_format.py"])
        self.assertEqual(ns["act3"]["ram_warm"], ["config.py"])
        self.assertEqual(ns["reload_res"]["prefill_tokens_recomputed"], 0)
        self.assertEqual(ns["act4"]["mounted_order"], ["t0", "join_table.py", "config.py", "kvb_format.py"])
        self.assertEqual(ns["pg"]._order, ["t0", "kvb_format.py", "config.py", "join_table.py"])
        self.assertGreater(ns["ut"]["max_logit_abs_diff"], 1e-4)

    def test_all_six_notebooks_schema_badges_outputs_and_zero_host_path_leaks(self) -> None:
        for nb_file, min_cells in ALL_SIX_NOTEBOOKS:
            self.assertTrue(nb_file.exists(), f"Missing notebook: {nb_file}")
            raw = nb_file.read_text(encoding="utf-8")
            self.assertNotIn("/mnt/", raw, f"Host /mnt/ path leaked in {nb_file.name}")
            self.assertNotIn("/home/", raw, f"Host /home/ path leaked in {nb_file.name}")
            self.assertIn(
                f"https://colab.research.google.com/github/matlowai/KVLink/blob/main/examples/{nb_file.name}",
                raw,
                f"Missing clickable Colab badge in {nb_file.name}",
            )
            self.assertIn("Hardware", raw, f"Missing hardware-tier badge in {nb_file.name}")
            nb = json.loads(raw)
            self.assertEqual(nb["nbformat"], 4)
            code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
            self.assertGreaterEqual(len(code_cells), min_cells)
            # Ensure free-Colab-default notebooks never default to gated Meta-Llama
            first_code = "".join(code_cells[0]["source"])
            self.assertNotIn(
                ', "meta-llama/Meta-Llama-3-8B-Instruct")',
                first_code,
                f"Gated Meta-Llama default left in {nb_file.name}",
            )
            non_empty_outputs = 0
            for idx, cell in enumerate(code_cells):
                compile("".join(cell["source"]), f"{nb_file.name}#cell_{idx+1}", "exec")
                if cell.get("outputs"):
                    non_empty_outputs += 1
            self.assertGreaterEqual(
                non_empty_outputs,
                min_cells,
                f"Expected embedded outputs on all code cells in {nb_file.name}, got {non_empty_outputs}/{min_cells}",
            )

    @unittest.skipUnless(HAS_TORCH_HF, "torch + transformers not installed")
    def test_execute_olmicro_and_inkling_notebooks_in_ci(self) -> None:
        from kvlink.backends.hf_transformers import TransformersKVAdapter

        torch.manual_seed(17)
        cfg = LlamaConfig(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=1024,
            rope_theta=10000.0,
        )
        model = LlamaForCausalLM(cfg).eval()
        adapter = TransformersKVAdapter(
            model_name_or_path="tiny-olmicro-ci",
            model=model,
            tokenizer=_TinyTok(512),
            arch_id="olmicro_nope_gdn",
            is_thinking_model=False,
        )
        nb_olm = json.loads(OLMICRO_NB_PATH.read_text(encoding="utf-8"))
        ns_olm: dict = {"PRELOADED_ADAPTER": adapter}
        for idx, cell in enumerate(nb_olm["cells"]):
            if cell.get("cell_type") != "code":
                continue
            exec(compile("".join(cell["source"]), f"olmicro_cell_{idx}", "exec"), ns_olm, ns_olm)
        self.assertEqual(ns_olm["ut_nope"]["kl_good_vs_unshifted_nats"], 0.0)
        self.assertEqual(ns_olm["ut_nope"]["max_logit_abs_diff"], 0.0)
        self.assertEqual(ns_olm["reload_res"]["prefill_tokens_recomputed"], 0)

        # Inkling 2 Mini notebook runs cleanly in portable mode (unreachable Helios port -> graceful fallback)
        import os

        old_url = os.environ.get("KVLINK_HELIOS_URL")
        os.environ["KVLINK_HELIOS_URL"] = "http://127.0.0.1:1"
        try:
            nb_ink = json.loads(INKLING_NB_PATH.read_text(encoding="utf-8"))
            ns_ink: dict = {}
            for idx, cell in enumerate(nb_ink["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                exec(compile("".join(cell["source"]), f"inkling_cell_{idx}", "exec"), ns_ink, ns_ink)
            self.assertTrue(ns_ink["all_exact"])
            self.assertLess(ns_ink["prop_rt_err"], 1e-5)
            self.assertEqual(ns_ink["passive_err"], 0.0)
        finally:
            if old_url is None:
                os.environ.pop("KVLINK_HELIOS_URL", None)
            else:
                os.environ["KVLINK_HELIOS_URL"] = old_url

    @unittest.skipUnless(HAS_TORCH_HF, "torch + transformers not installed")
    def test_execute_qwen4_kvos_notebook_in_ci(self) -> None:
        from unittest import mock

        from kvlink.backends.hf_transformers import TransformersKVAdapter
        from kvlink.os_core import backend_bridge

        torch.manual_seed(23)
        cfg = LlamaConfig(
            vocab_size=4096,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=2048,
            rope_theta=10000.0,
        )
        model = LlamaForCausalLM(cfg).eval()
        adapter = TransformersKVAdapter(
            model_name_or_path="tiny-qwen4-ci",
            model=model,
            tokenizer=_TinyTok(4096),
            is_thinking_model=False,
        )
        nb_q4 = json.loads(QWEN4_KVOS_NB_PATH.read_text(encoding="utf-8"))
        ns_q4: dict = {"PRELOADED_ADAPTER": adapter}
        with mock.patch.object(backend_bridge, "DEFAULT_CLASSIFIER_MAX_TOKENS", 6):
            for idx, cell in enumerate(nb_q4["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                exec(compile("".join(cell["source"]), f"qwen4_cell_{idx}", "exec"), ns_q4, ns_q4)
        self.assertGreater(ns_q4["edit_res"]["untouched_tokens_reused"], 0)
        self.assertEqual(ns_q4["reload_res"]["prefill_tokens_recomputed"], 0)
        self.assertTrue(ns_q4["cow_isolated"])
        self.assertGreaterEqual(len(ns_q4["gen_counts"]), 8)

    @unittest.skipUnless(HAS_TORCH_HF, "torch + transformers not installed")
    def test_execute_parallel_rule_remix_notebook_end_to_end(self) -> None:
        from kvlink.backends.hf_transformers import TransformersKVAdapter

        torch.manual_seed(11)
        cfg = LlamaConfig(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=2048,
            rope_theta=10000.0,
        )
        model = LlamaForCausalLM(cfg).eval()
        adapter = TransformersKVAdapter(
            model_name_or_path="tiny-remix-ci",
            model=model,
            tokenizer=_TinyTok(512),
            is_thinking_model=False,
        )
        nb = json.loads(REMIX_NB_PATH.read_text(encoding="utf-8"))
        ns: dict = {"PRELOADED_ADAPTER": adapter}
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell["source"]).replace("max_new_tokens=36", "max_new_tokens=3")
            exec(compile(src, f"remix_cell_{idx}", "exec"), ns, ns)
        self.assertEqual(len(ns["remix_results"]), 6)
        self.assertEqual(len(ns["normal_results"]), 6)
        self.assertGreater(sum(r["linked_tok"] for r in ns["remix_results"]), 0)

    def test_execute_three_new_concept_notebooks_on_cpu(self) -> None:
        """All 3 new KV-OS v3 / Multi-Agent concept notebooks execute end-to-end on pure CPU with zero torch required."""
        import os

        old_url = os.environ.get("KVLINK_HELIOS_URL")
        os.environ["KVLINK_HELIOS_URL"] = "http://127.0.0.1:1"
        try:
            for nb_file in (BLAST_RADIUS_NB_PATH, HOTSWAP_3REGIME_NB_PATH, KVOS3_CODING_AB_NB_PATH):
                nb = json.loads(nb_file.read_text(encoding="utf-8"))
                ns: dict = {}
                for idx, cell in enumerate(nb["cells"]):
                    if cell.get("cell_type") != "code":
                        continue
                    exec(compile("".join(cell["source"]), f"{nb_file.name}#cell_{idx+1}", "exec"), ns, ns)
                if nb_file == BLAST_RADIUS_NB_PATH:
                    self.assertGreater(ns["reduction_x"], 10.0)
                    self.assertEqual(ns["summary"]["hard_output_floor"], 65536)
                elif nb_file == HOTSWAP_3REGIME_NB_PATH:
                    self.assertEqual(ns["act_read"], "A3_new_notice_sig")
                    self.assertEqual(ns["act_unread"], "SILENT_SWAP")
                elif nb_file == KVOS3_CODING_AB_NB_PATH:
                    self.assertFalse(ns["worktrees_created"])
                    self.assertTrue(ns["r_switch"].cached)
        finally:
            if old_url is None:
                os.environ.pop("KVLINK_HELIOS_URL", None)
            else:
                os.environ["KVLINK_HELIOS_URL"] = old_url


if __name__ == "__main__":
    unittest.main()
