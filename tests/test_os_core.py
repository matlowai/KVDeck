"""Unit & integration tests for Pi-inspired `kvlink.os_core` (SessionTree DAG, KV tools, /reload extensions)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Iterator, Optional

from kvlink.os_core import KVOSRuntime, SessionTree, WorkspaceSecurityError
from kvlink.studio.adapters import KVBackendAdapter, MIN_THINKING_MAX_TOKENS


class _MockKVAdapter:
    """In-memory mock implementing the full 13-method KVBackendAdapter Protocol for zero-GPU OS testing."""

    name = "mock_kv"
    default_model = "mock-model"

    def __init__(self) -> None:
        self.bricks: dict[str, dict[str, Any]] = {}
        self.offloaded: set[str] = set()
        self.events: list[tuple[str, Any]] = []
        self._seq = 0

    def capabilities(self) -> dict[str, Any]:
        return {"adapter": self.name, "native_kv_bricks": True, "ram_warm_supported": True}

    def health(self) -> dict[str, Any]:
        return {"live": True, "adapter": self.name, "model_id": self.default_model}

    def vram_map(self) -> dict[str, Any]:
        return {"adapter": self.name}

    def list_engine_bricks(self) -> dict[str, Any]:
        return {"supported": True, "bricks": list(self.bricks.values())}

    def offload_bricks(self, brick_ids: list[str], target: str = "ram", immutable: bool = True, strip_state: bool = False) -> dict[str, Any]:
        del immutable, strip_state
        for bid in brick_ids:
            self.offloaded.add(bid)
        self.events.append(("offload", list(brick_ids)))
        return {"ok": True, "target": target, "offloaded": list(brick_ids), "elapsed_ms": 0.4}

    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]:
        for bid in brick_ids:
            self.offloaded.discard(bid)
        self.events.append(("reload", list(brick_ids)))
        return {"ok": True, "reloaded": list(brick_ids), "elapsed_ms": 0.3}

    def register_kvb3(self, brick_id: str, kvb3_path: str, *, primer_hash_hex: str = "", state_stripped: bool = True) -> dict[str, Any]:
        del brick_id, kvb3_path, primer_hash_hex, state_stripped
        return {"ok": False, "status": 501}

    def set_dpo_scale(self, scale: float) -> dict[str, Any]:
        return {"dpo_scale": scale}

    def extract_brick(self, brick_id: str, body_text: str, system_prompt: str, primer_text: Optional[str] = None, model_id: str = "") -> dict[str, Any]:
        del system_prompt, model_id
        self._seq += 1
        hid = f"h_{brick_id}_{self._seq}"
        self.bricks[hid] = {"helios_brick_id": hid, "body": body_text, "primer": primer_text, "tokens": max(1, len(body_text.split()))}
        self.offloaded.discard(hid)
        self.events.append(("extract", brick_id))
        return {"helios_brick_id": hid, "tokens": self.bricks[hid]["tokens"], "extract_ms": 1.0}

    def patch_brick(self, brick_id: str, body_text: str, system_prompt: str, primer_text: Optional[str] = None, model_id: str = "") -> dict[str, Any]:
        self.events.append(("patch", brick_id))
        return self.extract_brick(brick_id, body_text, system_prompt, primer_text=primer_text, model_id=model_id)

    def mount_bus(self, brick_ids: list[str], compose_mode: str = "naive_last", gamma: float = 0.65) -> dict[str, Any]:
        del compose_mode, gamma
        for bid in brick_ids:
            if bid in self.offloaded:
                raise RuntimeError(f"Attempted to mount offloaded brick {bid}")
        self.events.append(("mount", list(brick_ids)))
        return {"checkpoint_id": f"cp_{len(brick_ids)}", "compose_ms": 0.2, "total_tokens": sum(self.bricks[b]["tokens"] for b in brick_ids if b in self.bricks)}

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        self.events.append(("evict", brick_id))
        return {"ok": True, "evicted": 1}

    def stream_completion(
        self,
        model_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
        brick_ids: Optional[list[str]] = None,
        compose_mode: str = "naive_last",
    ) -> Iterator[dict[str, Any]]:
        del model_id, checkpoint_id, tail_only, max_tokens, compose_mode
        self.events.append(("stream", list(brick_ids or [])))
        yield {"type": "ttft", "ttft_ms": 1.2}
        yield {"type": "content", "delta": f"Seen {len(brick_ids or [])} bricks for: {(messages or [{}])[-1].get('content', '')[:32]}"}
        yield {"type": "done", "ttft_ms": 1.2, "completion_tokens": 8, "finish_reason": "stop", "cutoff": False}


class TestKVOSCore(unittest.TestCase):
    def test_minimalist_tools_kv_hot_patch_and_secret_guardrail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.py").write_text("TOKEN_BUDGET = 32768\n", encoding="utf-8")
            (root / "alpha.py").write_text("PORT = 2350\n", encoding="utf-8")
            (root / ".env").write_text("SECRET=nope\n", encoding="utf-8")

            adapter = _MockKVAdapter()
            self.assertIsInstance(adapter, KVBackendAdapter)
            rt = KVOSRuntime(root, adapter)

            # Secret & traversal guardrails fail closed
            with self.assertRaises(WorkspaceSecurityError):
                rt.tools.read(".env")
            with self.assertRaises(WorkspaceSecurityError):
                rt.tools.read("../outside.txt")

            # read() mounts KV brick directly behind immutable T0
            r1 = rt.tools.read("alpha.py")
            r2 = rt.tools.read("config.py", start_line=1, end_line=1)
            self.assertTrue(r1["mounted_to_kv"])
            self.assertIn("1: TOKEN_BUDGET = 32768", r2["snippet"])
            self.assertEqual(rt.kv_manifest()["mounted_bricks"], ["alpha.py", "config.py"])

            # edit() patches disk AND hot-patches ONLY config.py (0 cascade on alpha.py or T0!)
            adapter.events.clear()
            ed = rt.tools.edit("config.py", "32768", "98304")
            self.assertTrue(ed["kv_patched"])
            self.assertIn("98304", (root / "config.py").read_text(encoding="utf-8"))
            patched_ids = [ev[1] for ev in adapter.events if ev[0] == "patch"]
            self.assertEqual(patched_ids, ["config.py"])
            self.assertNotIn(("extract", "alpha.py"), adapter.events)

            # bash() runs cleanly inside workspace
            b_res = rt.tools.bash("printf 'kv-os-ok'")
            self.assertTrue(b_res["ok"])
            self.assertEqual(b_res["stdout"], "kv-os-ok")

    def test_session_tree_fork_switch_reconciles_live_kv_memory_and_persists_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.py").write_text("A = 1\n", encoding="utf-8")
            (root / "b.py").write_text("B = 2\n", encoding="utf-8")
            (root / "c.py").write_text("C = 3\n", encoding="utf-8")

            adapter = _MockKVAdapter()
            sess_file = root / ".kv_os" / "session.jsonl"
            rt = KVOSRuntime(root, adapter, session_path=sess_file)

            # Branch 1: mount a.py + b.py, run turn
            rt.tools.read("a.py")
            rt.tools.read("b.py")
            evs_1 = list(rt.run_turn("Inspect a and b"))
            n_branch1 = evs_1[-1]["node_id"]

            # Fork from Branch 1 -> Branch 2: yoink b.py to RAM, mount c.py, run turn
            fork_node = rt.fork_session(n_branch1, label="try-c-instead")
            rt.yoink_brick("b.py", keep_in_ram=True)
            rt.tools.read("c.py")
            evs_2 = list(rt.run_turn("Inspect a and c"))
            n_branch2 = evs_2[-1]["node_id"]
            self.assertEqual(rt.kv_manifest()["mounted_bricks"], ["a.py", "c.py"])
            self.assertEqual(rt.kv_manifest()["ram_warm_bricks"], ["b.py"])

            # Switch back to Branch 1 -> c.py offloads to RAM, b.py DMA-reloads from RAM (0 re-extract!)
            adapter.events.clear()
            sw = rt.switch_session(n_branch1)
            self.assertTrue(sw["ok"])
            self.assertEqual(sw["mounted_bricks"], ["a.py", "b.py"])
            self.assertEqual(sw["offloaded_count"], 1)
            self.assertEqual(sw["reloaded_count"], 1)
            self.assertEqual(sw["re_extracted"], [])

            # Tree rendering & JSONL reload persistence
            tree_txt = rt.handle_slash_command("/tree")["output"]
            self.assertIn(fork_node.node_id, tree_txt)
            self.assertIn(n_branch2, tree_txt)
            self.assertIn("[*]", tree_txt)

            reloaded_tree = SessionTree(sess_file)
            self.assertEqual(reloaded_tree.head_id, n_branch1)
            self.assertIn(n_branch2, reloaded_tree.nodes)

    def test_hot_reload_extensions_hooks_tools_and_slash_commands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "file1.py").write_text("X = 42\n", encoding="utf-8")
            ext_dir = root / ".kv_os" / "extensions"
            ext_dir.mkdir(parents=True, exist_ok=True)
            ext_file = ext_dir / "audit_hook.py"
            ext_file.write_text(
                "MOUNTED = []\n"
                "def register(api):\n"
                "    api.on('on_brick_mount', lambda ev: MOUNTED.append(ev['path']))\n"
                "    api.register_command('ping', 'Ping v1', lambda arg: f'pong-v1:{arg}')\n"
                "    api.register_tool('custom_count', 'Count mounts', lambda: len(MOUNTED))\n",
                encoding="utf-8",
            )

            rt = KVOSRuntime(root, _MockKVAdapter())
            self.assertIn("ping", rt.extensions.commands)
            self.assertEqual(rt.handle_slash_command("/ping hi")["output"], "pong-v1:hi")

            rt.tools.read("file1.py")
            self.assertEqual(rt.extensions.tools["custom_count"].handler(), 1)

            # Live self-modification + /reload (Pi workflow!)
            ext_file.write_text(
                "def register(api):\n"
                "    api.register_command('ping', 'Ping v2', lambda arg: f'pong-v2:{arg}')\n",
                encoding="utf-8",
            )
            rel = rt.handle_slash_command("/reload")
            self.assertTrue(rel["ok"])
            self.assertEqual(rt.handle_slash_command("/ping hi")["output"], "pong-v2:hi")


if __name__ == "__main__":
    unittest.main()
