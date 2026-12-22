"""Unit & integration tests for `kvlink.os_core.ast_mount` (`ASTSymbolIndex` & `ASTQuickLinker`)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kvlink.join_table import WARM_MANIFOLD_MIN_TOKENS, estimate_tokens
from kvlink.os_core import ASTQuickLinker, ASTSymbolIndex, KVOSRuntime

try:
    from tests.test_os_core import _MockKVAdapter
except ImportError:
    from test_os_core import _MockKVAdapter


def _build_large_python_module() -> str:
    """Create a > 1500-token Python module with multiple classes and both tiny & large methods."""
    lines = [
        "from __future__ import annotations",
        "import math",
        "",
        "SCALE_FACTOR = 1.25",
        "",
        "class AlphaEngine:",
        '    """Primary numerical engine with a compact helper and substantial sibling methods."""',
        "",
        "    def tiny_target_method(self, value: float) -> float:",
        '        """Compute normalized delta score."""',
        "        return value * SCALE_FACTOR",
        "",
    ]
    # Add substantial body to AlphaEngine so enclosing class comfortably exceeds 256 tokens
    for i in range(18):
        lines.extend([
            f"    def compute_stage_{i}(self, payload: dict[str, float], weight: float = {i + 1}.0) -> float:",
            f'        """Stage {i} weighted projection across normalized feature buckets."""',
            f"        acc = payload.get('bucket_{i}', 0.0) * weight + math.sin({i + 1}.0)",
            f"        norm = max(1.0, abs(acc) + SCALE_FACTOR * {i + 1}.0)",
            "        return round(acc / norm, 6)",
            "",
        ])
    # Add two unrelated large classes so total file easily exceeds 1500 tokens
    for cls_idx in range(3):
        lines.append(f"class AuxiliaryPipeline{cls_idx}:")
        lines.append(f'    """Independent auxiliary processing pipeline #{cls_idx}."""')
        lines.append("")
        for m_idx in range(18):
            lines.extend([
                f"    def transform_{cls_idx}_{m_idx}(self, items: list[int], offset: int = {m_idx}) -> list[int]:",
                f'        """Apply deterministic affine transform {cls_idx}:{m_idx} over integer vectors."""',
                f"        return [(x * {m_idx + 2} + offset + {cls_idx}) % 997 for x in items]",
                "",
            ])
    return "\n".join(lines) + "\n"


class TestOSASTMount(unittest.TestCase):
    def test_ast_symbol_index_python_fallback_incremental_cache_and_1hop_ppr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "router.py").write_text(
                "from pricing import calculate_discount\n"
                "\n"
                "class CheckoutRouter:\n"
                '    """Handles cart routing."""\n'
                "    def handle_checkout(self, subtotal: float) -> float:\n"
                "        return calculate_discount(subtotal)\n",
                encoding="utf-8",
            )
            # Zero direct lexical overlap with 'checkout' or 'router' — connected strictly via 1-hop import + call!
            (root / "pricing.py").write_text(
                "def calculate_discount(amount: float) -> float:\n"
                '    """Apply tiered loyalty rebate."""\n'
                "    return amount * 0.85 if amount > 100 else amount\n",
                encoding="utf-8",
            )
            (root / "kernel.rs").write_text(
                "pub struct ArenaPage { pub id: usize }\n"
                "pub fn relocate_rope_slot(pos: usize) -> usize { pos + 64 }\n",
                encoding="utf-8",
            )
            (root / "README.md").write_text(
                "# Architecture Notes\n"
                "## Paged KV Memory\n"
                "Describes paged attention layout.\n",
                encoding="utf-8",
            )
            # Secret file must NEVER enter AST index or search
            (root / ".env").write_text("TOP_SECRET_TOKEN=never_index_me\n", encoding="utf-8")

            idx = ASTSymbolIndex(root, db_path=":memory:")
            self.addCleanup(idx.close)

            s1 = idx.sync()
            self.assertTrue(s1["ok"])
            self.assertEqual(s1["total_files"], 4)
            self.assertEqual(s1["reparsed"], 4)
            self.assertNotIn(".env", idx.files)

            # Verify exact qualnames extracted via Python ast.parse
            router_quals = {sym.qualname for sym in idx.files["router.py"].symbols}
            self.assertIn("router.py::CheckoutRouter", router_quals)
            self.assertIn("router.py::CheckoutRouter.handle_checkout", router_quals)
            self.assertIn("pricing.py", idx.file_imports["router.py"])
            self.assertIn("pricing.py", idx.file_callees["router.py"])

            # Verify fallback extraction on Rust + Markdown
            rs_names = {sym.name for sym in idx.files["kernel.rs"].symbols}
            self.assertIn("ArenaPage", rs_names)
            self.assertIn("relocate_rope_slot", rs_names)
            md_names = {sym.name for sym in idx.files["README.md"].symbols}
            self.assertIn("Paged KV Memory", md_names)

            # Incremental cache: second sync without disk edits reparses 0 files
            s2 = idx.sync()
            self.assertEqual(s2["reparsed"], 0)
            self.assertEqual(s2["cached"], 4)

            # Modifying 1 file reparses strictly that 1 file
            (root / "pricing.py").write_text(
                "def calculate_discount(amount: float) -> float:\n"
                "    return amount * 0.80\n",
                encoding="utf-8",
            )
            s3 = idx.sync()
            self.assertEqual(s3["reparsed"], 1)

            # BM25 + 1-hop PPR surfaces `pricing.py` via 1-hop edge from `router.py`
            res = idx.search("handle_checkout CheckoutRouter", top_k=5, hops=1)
            hit_paths = [h["path"] for h in res["hits"]]
            self.assertIn("router.py", hit_paths)
            self.assertIn("pricing.py", hit_paths)

            # Secret query returns zero hits
            sec = idx.search("TOP_SECRET_TOKEN", top_k=5)
            self.assertEqual(sec["hits"], [])

    def test_surgical_slice_and_law5_cohesion_expansion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            big_src = _build_large_python_module()
            self.assertGreater(estimate_tokens(big_src), 1500)
            (root / "big_engine.py").write_text(big_src, encoding="utf-8")

            idx = ASTSymbolIndex(root, db_path=":memory:")
            self.addCleanup(idx.close)
            idx.sync()

            # Matching a tiny 3-line method (< 256t) triggers Law #5 expansion to enclosing class `AlphaEngine`!
            sl = idx.extract_surgical_slice("big_engine.py", big_src, "tiny_target_method")
            self.assertEqual(sl["mode"], "surgical_slice")
            self.assertEqual(sl["expanded_reason"], "law5_enclosing_class")
            self.assertGreaterEqual(sl["est_tokens"], 256)
            self.assertLess(sl["est_tokens"], estimate_tokens(big_src))
            self.assertIn("class AlphaEngine", sl["text"])
            self.assertIn("def tiny_target_method", sl["text"])
            self.assertNotIn("class AuxiliaryPipeline2", sl["text"])

    def test_quick_linker_sync_working_set_ram_reload_yoink_law8_warm_t0_and_law3_join_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "entry.py").write_text(
                "from worker import execute_pipeline\n"
                "\n"
                "def dispatch_job(job_id: str) -> dict:\n"
                '    """Dispatch job into worker pipeline."""\n'
                "    return execute_pipeline(job_id)\n",
                encoding="utf-8",
            )
            (root / "worker.py").write_text(
                "def execute_pipeline(job_id: str) -> dict:\n"
                '    """Run pipeline stages deterministically."""\n'
                "    return {'job_id': job_id, 'status': 'done'}\n",
                encoding="utf-8",
            )
            (root / "unrelated_cold.py").write_text(
                "def format_banner(title: str) -> str:\n"
                "    return f'=== {title} ==='\n",
                encoding="utf-8",
            )

            adapter = _MockKVAdapter()
            rt = KVOSRuntime(root, adapter)
            self.addCleanup(rt.close)

            # Mount cold file + worker.py, then yoink worker.py into RAM_WARM so sync_working_set can 0-prefill reload it!
            rt.tools.read("unrelated_cold.py")
            rt.tools.read("worker.py")
            rt.yoink_brick("worker.py", keep_in_ram=True)
            self.assertIn("worker.py", rt.kv_manifest()["ram_warm_bricks"])

            adapter.events.clear()
            res = rt.ast_linker.sync_working_set(
                "dispatch_job in entry.py",
                budget_tokens=8192,
                open_tabs=["entry.py"],
                top_k=2,
                rebuild_t0=True,
            )
            self.assertTrue(res["ok"])
            # Top hit + 1-hop callee mounted; worker.py DMA-reloaded from RAM_WARM (0 prefill!); cold brick auto-yoinked!
            self.assertIn("entry.py", res["mounted"])
            self.assertIn("worker.py", res["mounted"])
            self.assertIn("worker.py", res["reloaded_from_ram"])
            self.assertNotIn(("extract", "worker.py"), adapter.events)
            self.assertIn("unrelated_cold.py", res["yoinked_to_ram"])

            # Law #8 Open-Tab Last: entry.py MUST land LAST in mounted order
            self.assertEqual(res["mounted"][-1], "entry.py")

            # Law #1 / #9 Warm T0: >= 512 tokens strictly in-domain
            self.assertGreaterEqual(res["t0_tokens"], WARM_MANIFOLD_MIN_TOKENS)

            # Law #3 Rich Join-Table emitted and injected into live memory tail
            self.assertIn("LIVE AST LINKAGE JOIN-TABLE", res["join_table"])
            self.assertIn("dispatch_job", res["join_table"])
            self.assertIn("execute_pipeline", res["join_table"])
            tail = rt.build_live_memory_tail("Explain dispatch_job")
            self.assertIn("LIVE AST LINKAGE JOIN-TABLE", tail)

            # /ast-mount slash command works end-to-end
            cmd_res = rt.handle_slash_command("/ast-mount dispatch_job --budget 4096")
            self.assertTrue(cmd_res["ok"])
            self.assertEqual(cmd_res["budget_tokens"], 4096)

    def test_module_loads_on_its_own(self):
        # Another test loading kvlink.studio first would hide an import loop, so use a new process.
        done = subprocess.run([sys.executable, "-c", "import kvlink.os_core.ast_mount"], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr[-600:])


if __name__ == "__main__":
    unittest.main()
