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


if __name__ == "__main__":
    unittest.main()
